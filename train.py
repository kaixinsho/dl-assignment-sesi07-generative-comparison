"""Latih satu model:  python train.py --model {ae,sparse_ae,vae,gan,dcgan,ddpm} [--quick]"""
import argparse
import copy
import os
import sys
import time

if "--quick" in sys.argv:
    os.environ["GM_QUICK"] = "1"

import torch
import torch.nn as nn
import torch.nn.functional as F

import config as C
from data import get_loaders
from models import GaussianDiffusion, build_model, ckpt_path
from utils import count_params, get_device, make_dirs, save_json, set_seed, sync


# ---------------- Autoencoder family ----------------
def ae_loss(name, model, x, lam):
    if name == "vae":
        recon, mu, logvar = model(x)
        bce = F.binary_cross_entropy(recon, x, reduction="sum") / x.size(0)
        kl = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp()) / x.size(0)
        return bce + kl, {"recon_mse": F.mse_loss(recon, x).item(), "bce": bce.item(), "kl": kl.item()}
    recon, z = model(x)
    mse = F.mse_loss(recon, x)
    if name == "sparse_ae":
        l1 = z.abs().sum(dim=1).mean()                    # ||h||_1 rata-rata per sampel
        return mse + lam * l1, {"recon_mse": mse.item(), "l1": l1.item()}
    return mse, {"recon_mse": mse.item()}


def run_epoch_ae(name, model, loader, device, lam, opt=None):
    train = opt is not None
    model.train(train)
    tot, n, agg = 0.0, 0, {}
    with torch.set_grad_enabled(train):
        for x, _ in loader:
            x = x.to(device)
            loss, parts = ae_loss(name, model, x, lam)
            if train:
                opt.zero_grad()
                loss.backward()
                opt.step()
            b = x.size(0)
            tot += loss.item() * b
            n += b
            for k, v in parts.items():
                agg[k] = agg.get(k, 0.0) + v * b
    return tot / n, {k: v / n for k, v in agg.items()}


def train_ae_like(name, device, epochs, lr, lam):
    model = build_model(name).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    train_loader, val_loader, _ = get_loaders()
    hist = {"train_loss": [], "val_loss": [], "train_recon_mse": [], "val_recon_mse": [], "epoch_time": []}
    extra = {}
    for ep in range(epochs):
        sync(device)
        t0 = time.time()
        tr_loss, tr_parts = run_epoch_ae(name, model, train_loader, device, lam, opt)
        sync(device)
        hist["epoch_time"].append(time.time() - t0)
        va_loss, va_parts = run_epoch_ae(name, model, val_loader, device, lam)
        hist["train_loss"].append(tr_loss)
        hist["val_loss"].append(va_loss)
        hist["train_recon_mse"].append(tr_parts["recon_mse"])
        hist["val_recon_mse"].append(va_parts["recon_mse"])
        for k in ("kl", "bce", "l1"):
            if k in tr_parts:
                extra.setdefault("train_" + k, []).append(tr_parts[k])
        print(f"[{name}] epoch {ep + 1}/{epochs}  train {tr_loss:.5f}  val {va_loss:.5f}  "
              f"val_mse {va_parts['recon_mse']:.5f}  ({hist['epoch_time'][-1]:.1f}s)", flush=True)
    hist.update(extra)
    return hist, {"model": model.state_dict()}, count_params(model)


# ---------------- GAN & DCGAN ----------------
def train_gan(name, device, epochs, lr):
    G, D = build_model(name)
    G, D = G.to(device), D.to(device)
    optG = torch.optim.Adam(G.parameters(), lr=lr, betas=(0.5, 0.999))
    optD = torch.optim.Adam(D.parameters(), lr=lr, betas=(0.5, 0.999))
    bce = nn.BCEWithLogitsLoss()
    train_loader, _, _ = get_loaders()
    hist = {"g_loss": [], "d_loss": [], "d_real_prob": [], "d_fake_prob": [], "epoch_time": []}
    for ep in range(epochs):
        G.train()
        D.train()
        sync(device)
        t0 = time.time()
        sg = sd = sr = sf = 0.0
        n = 0
        for x, _ in train_loader:
            x = x.to(device) * 2 - 1                     # [0,1] -> [-1,1]
            b = x.size(0)
            ones, zeros = torch.ones(b, device=device), torch.zeros(b, device=device)
            z = torch.randn(b, C.NOISE_DIM, device=device)
            fake = G(z)
            # --- update Discriminator ---
            d_real, d_fake = D(x), D(fake.detach())
            loss_d = bce(d_real, ones) + bce(d_fake, zeros)
            optD.zero_grad()
            loss_d.backward()
            optD.step()
            # --- update Generator (non-saturating loss) ---
            loss_g = bce(D(fake), ones)
            optG.zero_grad()
            loss_g.backward()
            optG.step()
            sg += loss_g.item() * b
            sd += loss_d.item() * b
            sr += torch.sigmoid(d_real).mean().item() * b
            sf += torch.sigmoid(d_fake).mean().item() * b
            n += b
        sync(device)
        hist["epoch_time"].append(time.time() - t0)
        hist["g_loss"].append(sg / n)
        hist["d_loss"].append(sd / n)
        hist["d_real_prob"].append(sr / n)
        hist["d_fake_prob"].append(sf / n)
        print(f"[{name}] epoch {ep + 1}/{epochs}  G {sg / n:.4f}  D {sd / n:.4f}  "
              f"D(x) {sr / n:.3f}  D(G(z)) {sf / n:.3f}  ({hist['epoch_time'][-1]:.1f}s)", flush=True)
    return hist, {"G": G.state_dict(), "D": D.state_dict()}, count_params(G, D)


# ---------------- DDPM ----------------
@torch.no_grad()
def ddpm_val_loss(model, diffusion, loader, device):
    model.eval()
    tot, n = 0.0, 0
    for x, _ in loader:
        x = x.to(device) * 2 - 1
        tot += diffusion.loss(model, x).item() * x.size(0)
        n += x.size(0)
    return tot / n


def train_ddpm(device, epochs, lr, ema_decay=0.999):
    model = build_model("ddpm").to(device)
    ema = copy.deepcopy(model).eval()
    diffusion = GaussianDiffusion(C.DDPM_T, device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    train_loader, val_loader, _ = get_loaders()
    hist = {"train_loss": [], "val_loss": [], "epoch_time": []}
    for ep in range(epochs):
        model.train()
        sync(device)
        t0 = time.time()
        tot, n = 0.0, 0
        for x, _ in train_loader:
            x = x.to(device) * 2 - 1
            loss = diffusion.loss(model, x)
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            with torch.no_grad():
                for pe, p in zip(ema.parameters(), model.parameters()):
                    pe.mul_(ema_decay).add_(p.detach(), alpha=1 - ema_decay)
            tot += loss.item() * x.size(0)
            n += x.size(0)
        sync(device)
        hist["epoch_time"].append(time.time() - t0)
        hist["train_loss"].append(tot / n)
        hist["val_loss"].append(ddpm_val_loss(ema, diffusion, val_loader, device))
        print(f"[ddpm] epoch {ep + 1}/{epochs}  train {tot / n:.5f}  val(EMA) {hist['val_loss'][-1]:.5f}  "
              f"({hist['epoch_time'][-1]:.1f}s)", flush=True)
    return hist, {"model": ema.state_dict()}, count_params(model)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True, choices=C.MODEL_NAMES)
    p.add_argument("--epochs", type=int, default=None)
    p.add_argument("--sparse_lambda", type=float, default=C.SPARSE_LAMBDA)
    p.add_argument("--quick", action="store_true")
    a = p.parse_args()

    set_seed()
    make_dirs()
    device = get_device()
    name = a.model
    epochs = a.epochs or C.EPOCHS[name]
    lr = C.LR[name]
    print(f"== Training {name} | device={device} | epochs={epochs} | lr={lr} | seed={C.SEED} | quick={C.QUICK}")

    if name in ("ae", "sparse_ae", "vae"):
        hist, ckpt, n_params = train_ae_like(name, device, epochs, lr, a.sparse_lambda)
    elif name in ("gan", "dcgan"):
        hist, ckpt, n_params = train_gan(name, device, epochs, lr)
    else:
        hist, ckpt, n_params = train_ddpm(device, epochs, lr)

    hist["config"] = {"model": name, "epochs": epochs, "lr": lr, "batch_size": C.BATCH_SIZE, "seed": C.SEED,
                      "n_params": n_params, "sparse_lambda": a.sparse_lambda if name == "sparse_ae" else None}
    torch.save(ckpt, ckpt_path(name))
    save_json(hist, C.HIST_DIR / f"{name}.json")
    print(f"== Selesai. Checkpoint: {ckpt_path(name)}")


if __name__ == "__main__":
    main()
