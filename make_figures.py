import os
import sys

if "--quick" in sys.argv:
    os.environ["GM_QUICK"] = "1"

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import config as C
from data import get_splits, split_tensors
from models import GaussianDiffusion, ckpt_path, load_for_eval
from sampling import sample
from utils import get_device, load_json, make_dirs, save_json, set_seed

DPI = 200
plt.rcParams.update({"font.size": 10, "axes.titlesize": 11})

def montage(imgs, nrow, ncol, pad=1):
    imgs = np.asarray(imgs).reshape(-1, 28, 28)
    H, W = nrow * 28 + (nrow + 1) * pad, ncol * 28 + (ncol + 1) * pad
    canvas = np.full((H, W), 0.5)
    for i in range(min(len(imgs), nrow * ncol)):
        r, c = divmod(i, ncol)
        y, x = pad + r * (28 + pad), pad + c * (28 + pad)
        canvas[y:y + 28, x:x + 28] = imgs[i]
    return canvas

def show(ax, canvas):
    ax.imshow(canvas, cmap="gray", vmin=0, vmax=1, interpolation="nearest")

def row_ticks(ax, labels, nrow, pad=1):
    ax.set_yticks([pad + r * 29 + 14 for r in range(nrow)])
    ax.set_yticklabels(labels)
    ax.set_xticks([])
    ax.tick_params(length=0)

def one_per_class(Y, classes):
    return [int((Y == c).nonzero()[0]) for c in classes]

#figur 1
def figure1(device, X, Y):
    names = ["ae", "sparse_ae", "vae"]
    if not all(ckpt_path(n).exists() for n in names):
        print("[skip] Figur 1: Model AE/SAE/VAE belum lengkap")
        return
    ids = one_per_class(Y, range(8))
    x = X[ids]
    rows, labels = [x.numpy()], ["Citra asli\n(ground truth)"]
    res = load_json(C.METRIC_DIR / "results.json") if (C.METRIC_DIR / "results.json").exists() else {}
    for n in names:
        m = load_for_eval(n, device)
        with torch.no_grad():
            rows.append(m.reconstruct(x.to(device)).cpu().numpy())
        mse = res.get(n, {}).get("test_mse")
        labels.append(f"{C.DISPLAY[n]}" + (f"\nMSE={mse:.4f}" if mse is not None else ""))
    fig, ax = plt.subplots(figsize=(9, 5.2))
    show(ax, montage(np.concatenate(rows), 4, 8))
    row_ticks(ax, labels, 4)
    ax.set_xticks([1 + c * 29 + 14 for c in range(8)])
    ax.set_xticklabels([C.CLASSES[c] for c in range(8)], rotation=30, ha="right", fontsize=8)
    ax.set_title("Figur 1. Grid rekonstruksi side-by-side (Test Set, Fashion-MNIST)")
    fig.tight_layout()
    fig.savefig(C.FIG_DIR / "figure1_reconstruction_grid.png", dpi=DPI)
    plt.close(fig)

#figur 2
def figure2(device):
    names = ["vae", "gan", "dcgan", "ddpm"]
    avail = [n for n in names if ckpt_path(n).exists()]
    if not avail:
        print("[skip] Figur 2")
        return
    fig, axes = plt.subplots(2, 2, figsize=(9, 9.4))
    titles = {"vae": "Panel A: VAE, z ~ N(0, I)", "gan": "Panel B: Vanilla GAN, z ~ N(0, I)",
              "dcgan": "Panel C: DCGAN, z ~ N(0, I)", "ddpm": "Panel D: DDPM, x_T ~ N(0, I) -> x_0"}
    for ax, n in zip(axes.flat, names):
        ax.axis("off")
        if n not in avail:
            continue
        model = load_for_eval(n, device)
        imgs = sample(n, model, 16, device)
        ax.axis("on")
        show(ax, montage(imgs.numpy(), 4, 4))
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title(titles[n])
    fig.suptitle("Figur 2. Sampel generatif acak 4x4 dari prior", y=0.995)
    fig.tight_layout()
    fig.savefig(C.FIG_DIR / "figure2_random_samples.png", dpi=DPI)
    plt.close(fig)

#figur 3
def figure3():
    path = C.FIGDATA_DIR / "mlp_fig3.npz"
    if not path.exists():
        print("[skip] Figur 3: Jalankan mlp_experiment.py dulu")
        return
    d = np.load(path)
    rows = [d["original"], d["class_proj"], d["z_proj"], d["frozen"], d["ae"]]
    labels = ["(1) Citra asli", "(2a) Proyeksi balik\nW^T dari vektor kelas y_c",
              "(2b) Proyeksi balik\nW^T dari z_MLP", "(3a) Frozen latent decoder\n(z_MLP)",
              "(3b) Vanilla AE (z_AE)"]
    fig = plt.figure(figsize=(14, 5.2))
    gs = fig.add_gridspec(1, 2, width_ratios=[10, 4.2], wspace=0.35)
    ax = fig.add_subplot(gs[0])
    show(ax, montage(np.concatenate(rows), 5, 10))
    row_ticks(ax, labels, 5)
    ax.set_xticks([1 + c * 29 + 14 for c in range(10)])
    ax.set_xticklabels([C.CLASSES[c] for c in range(10)], rotation=35, ha="right", fontsize=8)
    ax.set_title("Panel 1-3: asli, proyeksi balik transpose bobot, rekonstruksi frozen decoder vs Vanilla AE")
    ax2 = fig.add_subplot(gs[1])
    show(ax2, montage(d["random16"], 4, 4))
    ax2.set_xticks([])
    ax2.set_yticks([])
    ax2.set_title("Panel 4: sampling acak\nz ~ N(mu_z, diag(sigma_z^2)) -> decoder")
    fig.suptitle("Figur 3. Bukti empiris batasan bobot dan latent features MLP Classifier", y=0.99)
    fig.savefig(C.FIG_DIR / "figure3_mlp_limits.png", dpi=DPI, bbox_inches="tight")
    plt.close(fig)

#figur 4
@torch.no_grad()
def figure4(device, X, Y):
    names = ["ae", "sparse_ae", "vae", "gan", "dcgan"]
    avail = [n for n in names if ckpt_path(n).exists()]
    if not avail:
        print("[skip] Figur 4")
        return
    ca, cb = 1, 9
    ia, ib = one_per_class(Y, [ca, cb])
    xa, xb = X[ia:ia + 1].to(device), X[ib:ib + 1].to(device)
    alphas = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]
    fine = np.linspace(0, 1, 11)
    g = torch.Generator(device=device).manual_seed(C.SEED)
    zA_gan = torch.randn(1, C.NOISE_DIM, device=device, generator=g)
    zB_gan = torch.randn(1, C.NOISE_DIM, device=device, generator=g)
    rows, labels, interp_metrics = [], [], {}
    for n in avail:
        m = load_for_eval(n, device)
        if n in ("ae", "sparse_ae"):
            zA, zB, dec = m.encode(xa), m.encode(xb), m.decode
        elif n == "vae":
            zA, zB, dec = m.encode(xa)[0], m.encode(xb)[0], m.decode
        else:
            zA, zB = zA_gan, zB_gan
            dec = (lambda z, m=m: (m(z) + 1) / 2)
        interp = lambda a: (1 - a) * zA + a * zB
        zs = torch.cat([interp(a) for a in alphas])
        imgs = dec(zs).clamp(0, 1).cpu()
        rows.append(imgs.numpy())
        labels.append(C.DISPLAY[n])
        zf = torch.cat([interp(a) for a in fine])
        frames = dec(zf).clamp(0, 1).cpu().flatten(1)
        steps = (frames[1:] - frames[:-1]).norm(dim=1)
        interp_metrics[n] = {"mean_step_dist": steps.mean().item(),
                             "cv_step_dist": (steps.std() / steps.mean()).item(),
                             "max_over_mean_step": (steps.max() / steps.mean()).item()}
    fig, ax = plt.subplots(figsize=(8, 1.35 * len(rows) + 1.3))
    show(ax, montage(np.concatenate(rows), len(rows), len(alphas)))
    row_ticks(ax, labels, len(rows))
    ax.set_xticks([1 + c * 29 + 14 for c in range(len(alphas))])
    ax.set_xticklabels([f"a={a:.1f}" for a in alphas])
    ax.set_title(f"Figur 4. Interpolasi linear z(a) = (1-a) z_A + a z_B\n"
                 f"AE/VAE: z_A={C.CLASSES[ca]}, z_B={C.CLASSES[cb]}; GAN: z_A, z_B acak (tanpa encoder)")
    fig.tight_layout()
    fig.savefig(C.FIG_DIR / "figure4_latent_interpolation.png", dpi=DPI)
    plt.close(fig)
    save_json(interp_metrics, C.METRIC_DIR / "interpolation_metrics.json")

#figur 5
def figure5(device):
    panels = [("ae", [("train_loss", "Train MSE"), ("val_loss", "Val MSE")]),
              ("sparse_ae", [("train_loss", "Train total (MSE+L1)"), ("train_recon_mse", "Train MSE saja"),
                             ("val_loss", "Val total")]),
              ("vae", [("train_loss", "Train (BCE+KL)"), ("val_loss", "Val (BCE+KL)")]),
              ("gan", [("g_loss", "Generator"), ("d_loss", "Discriminator")]),
              ("dcgan", [("g_loss", "Generator"), ("d_loss", "Discriminator")]),
              ("ddpm", [("train_loss", "Train (eps-MSE)"), ("val_loss", "Val (EMA)")])]
    fig = plt.figure(figsize=(15, 12.5))
    gs1 = fig.add_gridspec(2, 3, top=0.93, bottom=0.37, hspace=0.35, wspace=0.28)
    for k, (n, curves) in enumerate(panels):
        ax = fig.add_subplot(gs1[k // 3, k % 3])
        p = C.HIST_DIR / f"{n}.json"
        if not p.exists():
            ax.axis("off")
            continue
        h = load_json(p)
        for key, lab in curves:
            ax.plot(range(1, len(h[key]) + 1), h[key], label=lab)
        ax.set_title(C.DISPLAY[n])
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Loss")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    fig.text(0.5, 0.955, "Figur 5. Kurva training loss (atas) dan lintasan reverse diffusion DDPM (bawah)",
             ha="center", fontsize=13)
    if ckpt_path("ddpm").exists():
        model = load_for_eval("ddpm", device)
        diff = GaussianDiffusion(C.DDPM_T, device)
        rec = sorted(set(np.linspace(C.DDPM_T - 1, 0, 10).round().astype(int).tolist()), reverse=True)
        g = torch.Generator(device=device).manual_seed(C.SEED)
        _, frames = diff.sample(model, 3, device, generator=g, record=rec)
        ncol = len(frames)
        gs2 = fig.add_gridspec(3, ncol, top=0.28, bottom=0.03, hspace=0.04, wspace=0.04)
        for r in range(3):
            for c in range(ncol):
                ax = fig.add_subplot(gs2[r, c])
                ax.imshow((frames[c][r, 0].numpy() + 1) / 2, cmap="gray", vmin=0, vmax=1)
                ax.axis("off")
                if r == 0:
                    ax.set_title(f"t={rec[c]}" if c < ncol - 1 else "x_0", fontsize=9)
        fig.text(0.5, 0.30, "DDPM reverse diffusion: x_T (noise murni) -> x_0 (citra), 3 sampel", ha="center", fontsize=11)
    fig.savefig(C.FIG_DIR / "figure5_loss_curves_and_ddpm_trajectory.png", dpi=DPI, bbox_inches="tight")
    plt.close(fig)

def main():
    set_seed()
    make_dirs()
    device = get_device()
    _, _, te = get_splits()
    X, Y = split_tensors(te)
    figure1(device, X, Y)
    figure2(device)
    figure3()
    figure4(device, X, Y)
    figure5(device)
    print(f"Figur tersimpan di {C.FIG_DIR}")

if __name__ == "__main__":
    main()