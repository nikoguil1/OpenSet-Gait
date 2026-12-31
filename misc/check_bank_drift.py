#!/usr/bin/env python3
"""Drift check of an OpenRatioLoss memory-bank run, from its OpenGait training log (stdlib only).

Reads the 'Iteration N, Cost ..., key=value, ...' lines, takes as reference the last --ref-iters iterations before the
bank became active (open_set_bank_active=0) and compares a rolling window of the last --window iterations with it:

  check                      WARN        CRIT        reference values (GaitBase-B32x4 Gait3D pilots)
  non-finite loss values     -           any         uncentred Bank: fp16 overflow at test
  bank_drift_rel             > 1.0       > 2.0       BankC/BankCS 0.44-0.50; uncentred Bank 4-6
  raw_mean_norm / ref        > 3         > 5         uncentred Bank: |mean| 5 -> 36 (global translation)
  raw_rms / ref              <1/3 or >3  <1/5 or >5  (global scale of the raw, evaluator space)
  triplet_mean_dist / ref    < 0.5       < 0.3       BankC 1.77 -> 0.47 (0.27, space shrinking); BankCS 0.86
  nm_from_bank (bank on)     < 0.5       -           BankC/BankCS ~1.0; uncentred Bank 0.13-0.15
  softmax_loss / ref         > 1.5       > 2.5

bank_age (iterations since each revisited template was last updated) is reported, not checked: expected
~T/2 + T*m/(1-m), T = training identities / identities per batch (Gait3D 32x4: ~70; GREW 32x4: ~470).
raw_* and bank_age need the drift monitors of OpenRatioLoss (2026-12-31); older logs just skip those checks.

Usage:
  check_bank_drift.py LOG [--prefix open_set] [--every 5000]        one report, exit code 0 OK / 1 WARN / 2 CRIT
  check_bank_drift.py --follow --log-glob 'output/*/*/NAME/logs/*.txt' --status FILE [--interval 1800]
      keeps checking the newest matching log and appends a line to FILE at every check (for a background
      process inside the job script); --abort-on-crit cancels $SLURM_JOB_ID after --crit-confirm consecutive CRIT.
"""
import argparse
import glob
import math
import os
import re
import subprocess
import sys
import time

LINE = re.compile(r'\[(?P<ts>[^\]]+)\] \[INFO\]: Iteration (?P<it>\d+), Cost (?P<cost>[\d.]+)s, (?P<kv>.*)')
KV = re.compile(r'([\w@.%/-]+)=([-+\w.]+)')
LEVELS = {0: 'OK', 1: 'WARN', 2: 'CRIT'}


def parse(path):
    rows = []
    with open(path, errors='replace') as f:
        for line in f:
            m = LINE.search(line)
            if not m:
                continue
            row = {'iteration': int(m.group('it')), 'cost': float(m.group('cost')), 'ts': m.group('ts')}
            for k, v in KV.findall(m.group('kv')):
                try:
                    row[k] = float(v)
                except ValueError:
                    pass
            rows.append(row)
    # after a resume the same iterations can appear twice: keep the last occurrence
    by_it = {}
    for r in rows:
        by_it[r['iteration']] = r
    return [by_it[i] for i in sorted(by_it)]


def mean(rows, key):
    vals = [r[key] for r in rows if key in r and math.isfinite(r[key])]
    return sum(vals) / len(vals) if vals else float('nan')


def analyse(rows, prefix='open_set', window=1000, ref_iters=2000):
    P = prefix + '_'
    out = {'level': 0, 'reasons': [], 'last_iter': rows[-1]['iteration'] if rows else 0}
    if not rows:
        out['reasons'].append('no Iteration lines yet')
        return out

    def flag(level, msg):
        out['level'] = max(out['level'], level)
        out['reasons'].append(f'{LEVELS[level]}: {msg}')

    loss_keys = [k for k in rows[-1] if k.endswith('loss') or k.endswith('_loss')]
    bad = [k for k in loss_keys if not math.isfinite(rows[-1][k])]
    if bad:
        flag(2, f'non-finite values at iteration {rows[-1]["iteration"]}: {", ".join(bad)}')

    active = [r for r in rows if r.get(P + 'bank_active', 0) > 0.5]
    before = [r for r in rows if r.get(P + 'bank_active', 0) <= 0.5]
    last = rows[-1]['iteration']
    win = [r for r in rows if r['iteration'] > last - window]
    out['bank_on_from'] = active[0]['iteration'] if active else None
    if before:
        b_last = before[-1]['iteration']
        ref = [r for r in before if r['iteration'] > b_last - ref_iters]
    else:
        ref = rows[:max(1, len(rows) // 10)]
    out['ref_range'] = (ref[0]['iteration'], ref[-1]['iteration'])
    cur = {k: mean(win, k) for k in ('triplet_mean_dist', 'softmax_loss', P + 'bank_drift_rel', P + 'nm_from_bank',
                                      P + 'raw_mean_norm', P + 'raw_rms', P + 'raw_mu_rel', P + 'bank_age',
                                      P + 'misranked_frac', P + 'bank_filled')}
    refv = {k: mean(ref, k) for k in cur}
    out['cur'], out['ref'] = cur, refv

    def ratio(k):
        return cur[k] / refv[k] if refv[k] and math.isfinite(refv[k]) and refv[k] != 0 else float('nan')

    # drift is measured from the first revisit (the bank fills from iteration 0): early warning before activation
    # (uncentred Bank pilot: 4.1 already at 10k-20k)
    d = cur[P + 'bank_drift_rel']
    when = '' if active else ' (bank not active yet)'
    if math.isfinite(d):
        if d > 2.0:
            flag(2, f'bank_drift_rel {d:.2f} > 2.0{when} (healthy ~0.45; uncentred Bank 4-6)')
        elif d > 1.0:
            flag(1, f'bank_drift_rel {d:.2f} > 1.0{when} (healthy ~0.45)')
    if active:
        nm = cur[P + 'nm_from_bank']
        if math.isfinite(nm) and nm < 0.5:
            flag(1, f'nm_from_bank {nm:.2f} < 0.5 (bank barely used; healthy ~1.0)')
    for k, w, c, what in ((P + 'raw_mean_norm', 3, 5, 'global translation of the raw space'),):
        r = ratio(k)
        if math.isfinite(r):
            if r > c:
                flag(2, f'{k} x{r:.1f} vs reference ({refv[k]:.2f} -> {cur[k]:.2f}): {what}')
            elif r > w:
                flag(1, f'{k} x{r:.1f} vs reference ({refv[k]:.2f} -> {cur[k]:.2f}): {what}')
    r = ratio(P + 'raw_rms')
    if math.isfinite(r):
        if r > 5 or r < 0.2:
            flag(2, f'raw_rms x{r:.2f} vs reference: global rescaling of the raw space')
        elif r > 3 or r < 1 / 3:
            flag(1, f'raw_rms x{r:.2f} vs reference: global rescaling of the raw space')
    r = ratio('triplet_mean_dist')
    if math.isfinite(r):
        if r < 0.3:
            flag(2, f'triplet_mean_dist x{r:.2f} vs reference ({refv["triplet_mean_dist"]:.2f} -> '
                    f'{cur["triplet_mean_dist"]:.2f}): space shrinking')
        elif r < 0.5:
            flag(1, f'triplet_mean_dist x{r:.2f} vs reference: space shrinking')
    r = ratio('softmax_loss')
    if math.isfinite(r):
        if r > 2.5:
            flag(2, f'softmax_loss x{r:.2f} vs reference')
        elif r > 1.5:
            flag(1, f'softmax_loss x{r:.2f} vs reference')
    if not out['reasons']:
        out['reasons'].append('OK')
    return out


def table(rows, prefix='open_set', every=5000):
    P = prefix + '_'
    cols = [('triplet_mean_dist', 'trip_dist'), ('softmax_loss', 'softmax'), (P + 'bank_active', 'active'),
            (P + 'bank_drift_rel', 'drift_rel'), (P + 'nm_from_bank', 'nm_bank'), (P + 'misranked_frac', 'misrank'),
            (P + 'bank_age', 'age'), (P + 'raw_mean_norm', '|mu|raw'), (P + 'raw_rms', 'rms_raw'),
            (P + 'raw_mu_rel', 'mu/rms'), ('cost', 's/100it')]
    lines = [f'{"iter":>7s} ' + ' '.join(f'{n:>9s}' for _, n in cols)]
    if not rows:
        return '\n'.join(lines)
    last = rows[-1]['iteration']
    marks = sorted(set(list(range(every, last + 1, every)) + [last]))
    for m in marks:
        blk = [r for r in rows if m - min(every, 1000) < r['iteration'] <= m]
        if blk:
            lines.append(f'{m:7d} ' + ' '.join(f'{mean(blk, k):9.3f}' for k, _ in cols))
    return '\n'.join(lines)


def report(path, args):
    rows = parse(path)
    res = analyse(rows, args.prefix, args.window, args.ref_iters)
    return rows, res


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('log', nargs='?')
    ap.add_argument('--prefix', default='open_set')
    ap.add_argument('--every', type=int, default=5000)
    ap.add_argument('--window', type=int, default=1000)
    ap.add_argument('--ref-iters', type=int, default=2000)
    ap.add_argument('--follow', action='store_true')
    ap.add_argument('--log-glob')
    ap.add_argument('--status')
    ap.add_argument('--interval', type=int, default=1800)
    ap.add_argument('--abort-on-crit', action='store_true')
    ap.add_argument('--crit-confirm', type=int, default=2)
    args = ap.parse_args()

    if not args.follow:
        if not args.log:
            ap.error('LOG is required without --follow')
        rows, res = report(args.log, args)
        print(table(rows, args.prefix, args.every))
        print(f'\nreference iterations {res.get("ref_range")}, bank active from {res.get("bank_on_from")}, '
              f'last iteration {res["last_iter"]}')
        print(f'STATUS {LEVELS[res["level"]]}: ' + ' | '.join(res['reasons']))
        sys.exit(res['level'])

    if not (args.log_glob and args.status):
        ap.error('--follow needs --log-glob and --status')
    n_crit = 0
    while True:
        logs = sorted(glob.glob(args.log_glob), key=os.path.getmtime)
        stamp = time.strftime('%Y-%m-%d %H:%M:%S')
        if logs:
            rows, res = report(logs[-1], args)
            c = res.get('cur', {})
            P = args.prefix + '_'
            vals = ' '.join(f'{n}={c.get(k, float("nan")):.3f}' for k, n in
                            (('triplet_mean_dist', 'trip_dist'), (P + 'bank_drift_rel', 'drift_rel'),
                             (P + 'nm_from_bank', 'nm_bank'), (P + 'bank_age', 'age'),
                             (P + 'raw_mean_norm', 'mu_raw'), (P + 'raw_rms', 'rms_raw')))
            line = (f'{stamp} iter {res["last_iter"]} {LEVELS[res["level"]]} {vals} :: '
                    + ' | '.join(res['reasons']))
            n_crit = n_crit + 1 if res['level'] == 2 else 0
        else:
            line = f'{stamp} no log yet ({args.log_glob})'
        with open(args.status, 'a') as f:
            f.write(line + '\n')
        if args.abort_on_crit and n_crit >= args.crit_confirm and os.environ.get('SLURM_JOB_ID'):
            with open(args.status, 'a') as f:
                f.write(f'{stamp} ABORT: {n_crit} consecutive CRIT checks, scancel {os.environ["SLURM_JOB_ID"]}\n')
            subprocess.call(['scancel', os.environ['SLURM_JOB_ID']])
            return
        time.sleep(args.interval)


if __name__ == '__main__':
    main()
