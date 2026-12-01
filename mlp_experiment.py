import copy
import os
import sys

if "--quick" in sys.argv:
    os.environ["GM_QUICK"] = "1"

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
import config as C
from data import get_splits, split_tensors
from metrics import InceptionFeatures, fid_score, get_real_features, recon_metrics
from models import LatentDecoder, MLPClassifier, ckpt_path, load_for_eval
from utils import batched, get_device, make_dirs, save_json, set_seed

@torch.no_grad()
def accuracy(model, X, Y, device):
    pred = batched(lambda x: model(x).argmax(1).float(), X, device)
    return (pred.long() == Y).float().mean().item()

def weight_stats(W):
    W = W.detach().cpu().double()
    m, n = W.shape
    s = torch.linalg.svdvals(W)
    I_m, I_n = torch.eye(m, dtype=W.dtype), torch.eye(n, dtype=W.dtype)
    return {"shape": [m, n], "rank": int((s > 1e-6 * s.max()).sum()),
            "sing_max": s.max().item(), "sing_min": s.min().item(), "cond": (s.max() / s.min()).item(),
            "rel_dev_WWt_vs_I": ((W @ W.T - I_m).norm() / I_m.norm()).item(),
            "rel_dev_WtW_vs_I": ((W.T @ W - I_n).norm() / I_n.norm()).item()}

def main():
    set_seed()
    make_dirs()
    device = get_device()
    tr, va, te = get_splits()
    Xtr, Ytr = split_tensors(tr)
    Xva, Yva = split_tensors(va)
    Xte, Yte = split_tensors(te)
    out = {}

    #latih MLP Classifier (784 -> 256 -> 64 -> 10)
    print("Tahap 1: Latih MLP Classifier")
    mlp = MLPClassifier().to(device)
    opt = torch.optim.Adam(mlp.parameters(), lr=C.LR["mlp"])
    g = torch.Generator().manual_seed(C.SEED)
    loader = DataLoader(tr, batch_size=C.BATCH_SIZE, shuffle=True, generator=g)
    best_val, best_state = 0.0, None
    for ep in range(C.EPOCHS["mlp"]):
        mlp.train()
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            loss = F.cross_entropy(mlp(x), y)
            opt.zero_grad()
            loss.backward()
            opt.step()
        mlp.eval()
        v = accuracy(mlp, Xva, Yva, device)
        print(f"   epoch {ep + 1}  val acc {v:.4f}", flush=True)
        if v > best_val:
            best_val, best_state = v, copy.deepcopy(mlp.state_dict())
        if v >= 0.90:
            break
    mlp.load_state_dict(best_state)
    mlp.eval()
    test_acc = accuracy(mlp, Xte, Yte, device)
    print(f"   Test accuracy = {test_acc:.4f} (target minimal 0.88)")
    out["stage1"] = {"best_val_acc": best_val, "test_acc": test_acc, "meets_88": test_acc >= 0.88}
    torch.save(mlp.state_dict(), C.CKPT_DIR / "mlp.pt")

    W1, W2, W3 = (mlp.fc1.weight.data, mlp.fc2.weight.data, mlp.fc3.weight.data)   # (256,784) (64,256) (10,64)
    out["weight_stats"] = {"W1": weight_stats(W1), "W2": weight_stats(W2), "W3": weight_stats(W3)}

    #proyeksi balik dari vektor kelas one-hot (transpose bobot)
    print("Tahap 2: Proyeksi Balik dari Vektor Kelas")
    Y = torch.eye(10, device=device)
    h2 = F.relu(Y @ W3)                       # W3^T y  (ReLU)
    h1 = F.relu(h2 @ W2)                      # W2^T h2 (ReLU)
    x_class = torch.sigmoid(h1 @ W1).view(10, 1, 28, 28).cpu()   # W1^T h1 (Sigmoid)
    means = np.stack([Xte[Yte == c].mean(0).flatten().numpy() for c in range(10)])
    xc = x_class.flatten(1).numpy()
    corr = np.corrcoef(np.vstack([xc, means]))[:10, 10:]
    out["stage2"] = {"corr_with_class_mean_diag": float(np.diag(corr).mean()),
                     "corr_with_class_mean_offdiag": float((corr.sum() - np.trace(corr)) / 90),
                     "nearest_template_acc": float((corr.argmax(1) == np.arange(10)).mean()),
                     "mean_pixel_std_within_image": float(xc.std(1).mean())}
    print("  ", out["stage2"])

    #proyeksi balik dari z_MLP citra uji (W^T)
    print("Tahap 3: Proyeksi Balik dari z_MLP")
    with torch.no_grad():
        Zte = batched(mlp.features, Xte, device)
        proj = torch.sigmoid(F.relu(Zte.to(device) @ W2) @ W1).view(-1, 1, 28, 28).cpu()
    out["stage3_transpose_projection"] = recon_metrics(Xte, proj)
    print("  ", out["stage3_transpose_projection"])

    #frozen latent decoding
    print("Tahap 4: Latih Decoder Terpisah pada Fitur Beking z_MLP")
    for p in mlp.parameters():
        p.requires_grad_(False)
    Ztr = batched(mlp.features, Xtr, device)
    dec = LatentDecoder().to(device)
    opt = torch.optim.Adam(dec.parameters(), lr=C.LR["mlp_decoder"])
    dl = DataLoader(TensorDataset(Ztr, Xtr), batch_size=C.BATCH_SIZE, shuffle=True,
                    generator=torch.Generator().manual_seed(C.SEED))
    for ep in range(C.EPOCHS["mlp_decoder"]):
        tot, n = 0.0, 0
        for z, x in dl:
            z, x = z.to(device), x.to(device)
            loss = F.mse_loss(dec(z), x)
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += loss.item() * len(x)
            n += len(x)
        print(f"   epoch {ep + 1}  MSE {tot / n:.5f}", flush=True)
    dec.eval()
    torch.save(dec.state_dict(), C.CKPT_DIR / "mlp_decoder.pt")
    frozen = batched(lambda z: dec(z), Zte, device)
    out["stage4_frozen_decoder"] = recon_metrics(Xte, frozen)

    ae_recon = None
    if ckpt_path("ae").exists():
        ae = load_for_eval("ae", device)
        ae_recon = batched(ae.reconstruct, Xte, device)
        out["stage4_vanilla_ae"] = recon_metrics(Xte, ae_recon)
    else:
        print("   (checkpoint Vanilla AE belum ada: latih 'ae' dulu untuk perbandingan)")
    print("  ", {k: out[k] for k in out if k.startswith("stage4")})

    #sampling generatif pada ruang laten MLP
    print("Tahap 5: Sampling z ~ N(mu, diag(sigma^2)) pada ruang laten MLP")
    mu, sd = Zte.mean(0), Zte.std(0)
    gen = torch.Generator().manual_seed(C.SEED)
    z_rand = mu + sd * torch.randn(C.FID_N, 64, generator=gen)
    samples = batched(lambda z: dec(z), z_rand, device)
    extractor = InceptionFeatures(device)
    real_feats = get_real_features(Xte, extractor)
    out["stage5_prior_sampling"] = {"fid": fid_score(samples, extractor, real_feats),
                                    "n_samples": C.FID_N,
                                    "frac_negative_z": float((z_rand < 0).float().mean()),
                                    "frac_zero_in_real_z": float((Zte == 0).float().mean())}
    print("  ", out["stage5_prior_sampling"])

    #data utk figur 3
    ids = [int((Yte == c).nonzero()[0]) for c in range(10)]
    np.savez(C.FIGDATA_DIR / "mlp_fig3.npz",
             original=Xte[ids].numpy(), class_proj=x_class.numpy(), z_proj=proj[ids].numpy(),
             frozen=frozen[ids].numpy(),
             ae=(ae_recon[ids].numpy() if ae_recon is not None else np.zeros((10, 1, 28, 28))),
             random16=samples[:16].numpy(), class_ids=np.arange(10))
    save_json(out, C.METRIC_DIR / "mlp_experiment.json")
    print("selesai: outputs/metrics/mlp_experiment.json")

if __name__ == "__main__":
    main()