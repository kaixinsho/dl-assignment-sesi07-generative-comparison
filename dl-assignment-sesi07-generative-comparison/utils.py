import json
import random

import numpy as np
import torch

import config as C


def set_seed(seed=C.SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def make_dirs():
    for d in (C.CKPT_DIR, C.HIST_DIR, C.METRIC_DIR, C.FIG_DIR, C.FIGDATA_DIR):
        d.mkdir(parents=True, exist_ok=True)


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize()


def _default(o):
    if hasattr(o, "item"):
        return o.item()
    return str(o)


def save_json(obj, path):
    with open(path, "w") as f:
        json.dump(obj, f, indent=2, default=_default)


def load_json(path):
    with open(path) as f:
        return json.load(f)


def count_params(*modules):
    return int(sum(p.numel() for m in modules for p in m.parameters()))


@torch.no_grad()
def batched(fn, X, device, bs=500):
    """Jalankan fn pada X per-batch (X di CPU), kembalikan hasil di CPU."""
    out = []
    for i in range(0, len(X), bs):
        out.append(fn(X[i:i + bs].to(device)).float().cpu())
    return torch.cat(out)
