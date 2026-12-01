import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy import linalg
import config as C

#rekonstruksi
def psnr_per_image(x, y, max_val=1.0):
    mse = ((x - y) ** 2).flatten(1).mean(1).clamp_min(1e-10)
    return 10.0 * torch.log10(max_val ** 2 / mse)

def _gauss_window(size=11, sigma=1.5, dtype=torch.float32):
    coords = torch.arange(size, dtype=dtype) - size // 2
    g = torch.exp(-(coords ** 2) / (2 * sigma ** 2))
    g = g / g.sum()
    return (g[:, None] * g[None, :])[None, None]

def ssim_per_image(x, y, data_range=1.0):
    w = _gauss_window(dtype=x.dtype).to(x.device)
    c1, c2 = (0.01 * data_range) ** 2, (0.03 * data_range) ** 2
    mu_x, mu_y = F.conv2d(x, w), F.conv2d(y, w)
    sxx = F.conv2d(x * x, w) - mu_x ** 2
    syy = F.conv2d(y * y, w) - mu_y ** 2
    sxy = F.conv2d(x * y, w) - mu_x * mu_y
    s = ((2 * mu_x * mu_y + c1) * (2 * sxy + c2)) / ((mu_x ** 2 + mu_y ** 2 + c1) * (sxx + syy + c2))
    return s.flatten(1).mean(1)

@torch.no_grad()
def recon_metrics(x, xhat, chunk=1000):
    mse, psnr, ssim = [], [], []
    for i in range(0, len(x), chunk):
        a, b = x[i:i + chunk].float(), xhat[i:i + chunk].float()
        mse.append(((a - b) ** 2).flatten(1).mean(1))
        psnr.append(psnr_per_image(a, b))
        ssim.append(ssim_per_image(a, b))
    return {"mse": torch.cat(mse).mean().item(),
            "psnr": torch.cat(psnr).mean().item(),
            "ssim": torch.cat(ssim).mean().item()}

#fid
class InceptionFeatures:

    def __init__(self, device):
        from torchvision.models import Inception_V3_Weights, inception_v3
        m = inception_v3(weights=Inception_V3_Weights.IMAGENET1K_V1)
        m.fc = nn.Identity()
        self.model = m.eval().to(device)
        self.device = device
        self.mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
        self.std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)

    @torch.no_grad()
    def __call__(self, x, bs=200):
        feats = []
        for i in range(0, len(x), bs):
            b = x[i:i + bs].to(self.device).float().repeat(1, 3, 1, 1)
            b = F.interpolate(b, size=(299, 299), mode="bilinear", align_corners=False)
            feats.append(self.model((b - self.mean) / self.std).float().cpu())
        return torch.cat(feats).numpy().astype(np.float64)

def frechet_distance(f1, f2, eps=1e-6):
    mu1, mu2 = f1.mean(0), f2.mean(0)
    s1 = np.cov(f1, rowvar=False) + eps * np.eye(f1.shape[1])
    s2 = np.cov(f2, rowvar=False) + eps * np.eye(f2.shape[1])
    covmean = linalg.sqrtm(s1.dot(s2))
    if np.iscomplexobj(covmean):
        covmean = covmean.real
    diff = mu1 - mu2
    return float(diff.dot(diff) + np.trace(s1) + np.trace(s2) - 2.0 * np.trace(covmean))

def get_real_features(X_test, extractor):
    path = C.METRIC_DIR / "real_feats.npy"
    if path.exists():
        return np.load(path)
    f = extractor(X_test)
    np.save(path, f)
    return f

def fid_score(x_gen, extractor, real_feats):
    return frechet_distance(extractor(x_gen), real_feats)

def mean_pairwise_distance(x, n_pairs=2000, seed=0):
    rng = np.random.RandomState(seed)
    flat = x.flatten(1).numpy()
    i = rng.randint(0, len(flat), n_pairs)
    j = rng.randint(0, len(flat), n_pairs)
    keep = i != j
    return float(np.linalg.norm(flat[i[keep]] - flat[j[keep]], axis=1).mean())