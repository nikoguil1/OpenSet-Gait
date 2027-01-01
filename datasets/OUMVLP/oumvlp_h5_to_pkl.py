"""Stream the OU-MVLP TEST h5 files of oumvlp.tar.gz into the OpenGait pkl layout (no extraction to disk).

The tar (/home/GAIT_local/SSD_grande/oumvlp.tar.gz, OU-MVLP_tf_pre/) stores one h5 per sequence with the full
sequence as 'data' (N, 64, 64, 1) uint8, identical to OpenGait's pretreatment of the original PNGs (checked against
datasets/pretreatment.py: equal up to 1 grey level of cubic-resize rounding). Folders N05154_ft = gallery seq 01,
N05154_test_00_<view> = probe seq 00; the N05153_train folders are skipped.
Output: <dst>/<id>/<seq>/<view>/<view>.pkl (uint8 array N x 64 x 64). Re-runnable: existing pkls are skipped.

Usage: python datasets/OUMVLP/oumvlp_h5_to_pkl.py <oumvlp.tar.gz> <dst> [extra sys.path holding h5py]
(h5py is not in the project venv: pip install --target <dir> h5py and pass <dir>.)
"""
import sys, os, io, tarfile, pickle, time
if len(sys.argv) > 3:
    sys.path.insert(0, sys.argv[3])
import h5py, numpy as np
tar_path, dst = sys.argv[1], sys.argv[2]
n = skipped = 0; nbytes = 0; t0 = time.time()
with tarfile.open(tar_path, 'r|gz') as tf:
    for m in tf:
        p = m.name.split('/')
        if not (m.isfile() and len(p) == 3 and p[2].endswith('.h5') and 'N05154_' in p[1]):
            continue
        sid, seq, view = p[2][:-3].split('-')
        out_dir = os.path.join(dst, sid, seq, view)
        out = os.path.join(out_dir, f'{view}.pkl')
        if os.path.exists(out):
            skipped += 1; continue
        with h5py.File(io.BytesIO(tf.extractfile(m).read()), 'r') as f:
            a = f['data'][()]
            assert int(f.attrs['label']) == int(sid), (m.name, f.attrs['label'])
        a = np.ascontiguousarray(a[..., 0], dtype=np.uint8)
        assert a.ndim == 3 and a.shape[1:] == (64, 64), (m.name, a.shape)
        os.makedirs(out_dir, exist_ok=True)
        with open(out + '.tmp', 'wb') as fo:
            pickle.dump(a, fo)
        os.replace(out + '.tmp', out)
        n += 1; nbytes += a.nbytes
        if n % 5000 == 0:
            print(f'{n} written, {skipped} skipped, {nbytes/1e9:.1f} GB, {time.time()-t0:.0f}s', flush=True)
print(f'DONE {n} written, {skipped} skipped, {nbytes/1e9:.1f} GB, {time.time()-t0:.0f}s', flush=True)
