"""CPU tests for the HiPo-Gait (DeepGaitV2) port (opengait/modeling/models/hipogait.py).

- the released SUSTech1K checkpoint loads strictly (same parameter names as the public repo);
- forward on [n, s, 4, 64, 44] limb heatmaps gives the DeepGaitV2 embedding shapes;
- the open-set hook feeds embed_1 to OpenRatioLoss and the total loss backpropagates with finite gradients.

Run: python tests/test_hipogait.py   (or pytest tests/)
"""
import os
import sys

import torch
import yaml

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'opengait'))
from modeling import losses  # noqa: E402
from modeling.models.hipogait import HiPoGaitDeepGaitV2  # noqa: E402

CFG_DIR = os.path.join(os.path.dirname(__file__), '..', 'configs', 'hipogait')
RELEASE_CFG = os.path.join(CFG_DIR, 'HiPoGaitDeepGaitV2_sustech1k_release_picasso.yaml')
OR_CFG = os.path.join(CFG_DIR, 'HiPoGaitDeepGaitV2_sustech1k_OpenRatio_B16x8_picasso.yaml')
CKPT = os.environ.get('HIPO_CKPT', '/exports/nas-gait/GAIT/ncubero/modelos_liberados/HiPo-Gait/ViTPose/'
                      'SUSTech1K/HiPoGaitDeepGaitV2-SUSTech1K.pt')


def load_cfg(path):
    with open(path) as f:
        return yaml.safe_load(f)


def build_model(cfg):
    """build_network without BaseModel.__init__ (no data loaders or DDP)."""
    model = HiPoGaitDeepGaitV2.__new__(HiPoGaitDeepGaitV2)
    torch.nn.Module.__init__(model)
    model.cfgs = cfg
    model.build_network(cfg['model_cfg'])
    model.init_parameters()
    return model


def test_release_checkpoint_loads_strictly():
    if not os.path.isfile(CKPT):
        print('skip: no checkpoint at', CKPT)
        return
    model = build_model(load_cfg(RELEASE_CFG))
    sd = torch.load(CKPT, map_location='cpu', weights_only=False)['model']
    model.load_state_dict(sd, strict=True)
    model.eval()
    with torch.no_grad():
        out = model(([torch.rand(2, 20, 4, 64, 44)], torch.tensor([0, 1]), None, None, None))
    assert out['inference_feat']['embeddings'].shape == (2, 256, 16)
    assert 'open_set' not in out['training_feat']


def test_open_ratio_hook_backward():
    cfg = load_cfg(OR_CFG)
    loss_fns = {}
    for c in cfg['loss_cfg']:
        c = dict(c)
        prefix = c.pop('log_prefix')
        c.pop('log_accuracy', None)
        loss_fns[prefix] = getattr(losses, c.pop('type'))(**c)
    assert set(loss_fns) == {'triplet', 'softmax', 'open_set'}
    torch.manual_seed(0)
    model = build_model(cfg).train()
    labs = torch.arange(8).repeat_interleave(4)  # P=8, K=4
    feat = model(([torch.rand(len(labs), 10, 4, 64, 44)], labs, None, None, None))['training_feat']
    assert feat['open_set']['embeddings'] is feat['triplet']['embeddings']
    total = 0
    for prefix, fn in loss_fns.items():
        forward = type(fn).forward
        loss = getattr(forward, '__wrapped__', forward)(fn, **feat[prefix])[0]  # skip the DDP gather
        assert torch.isfinite(loss).all(), prefix
        total = total + loss.mean()
    total.backward()
    grads = [p.grad for p in model.parameters() if p.grad is not None]
    assert grads and all(torch.isfinite(g).all() for g in grads)


if __name__ == '__main__':
    test_release_checkpoint_loads_strictly()
    test_open_ratio_hook_backward()
    print('OK')
