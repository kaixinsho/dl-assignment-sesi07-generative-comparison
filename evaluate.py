import csv
import os
import sys
import time

if "--quick" in sys.argv:
    os.environ["GM_QUICK"] = "1"

import numpy as np
import torch

import config as C
from data import get_splits, split_tensors
from metrics import (InceptionFeatures, fid_score, get_real_features, mean_pairwise_distance,
                     recon_metrics)
from models import GaussianDiffusion, ckpt_path, load_for_eval
from sampling import sample
from utils import batched, get_device, load_json, make_dirs, save_json, set_seed, sync

@torch.no_grad()
def measure_latency(fn, device, warmup=3, runs=20):
    for _ in range(warmup):
        fn()
    sync(device)
    t0 = time.time()
    for _ in range(runs):
        fn()
    sync(device)
    return (time.time() - t0) / runs * 1000.0

def stability_stats(name, h):
    last = 10
    if name in ("gan", "dcgan"):
        g, d = np.array(h["g_loss"][-last:]), np.array(h["d_loss"][-last:])
        return {"g_loss_mean_last10": g.mean(), "g_loss_std_last10": g.std(),
                "d_loss_mean_last10": d.mean(), "d_loss_std_last10": d.std(),
                "d_real_prob_final": h["d_real_prob"][-1], "d_fake_prob_final": h["d_fake_prob"][-1]}
    tl = np.array(h["train_loss"])
    tail = tl[-5:]
    return {"final_train_loss": tl[-1], "final_val_loss": h["val_loss"][-1],
            "rel_change_last5": float((tail[0] - tail[-1]) / abs(tail[0]) if tail[0] != 0 else 0.0),
            "min_val_epoch": int(np.argmin(h["val_loss"]) + 1), "n_epochs": len(tl)}

def main():
    set_seed()
    make_dirs()
    device = get_device()
    _, _, te = get_splits()
    X, _ = split_tensors(te)
    print(f"Test set: {len(X)} citra | FID_N = {C.FID_N} | device = {device}")

    extractor = InceptionFeatures(device)
    real_feats = get_real_features(X, extractor)
    real_div = mean_pairwise_distance(X)

    results = {}
    for name in C.MODEL_NAMES:
        if not ckpt_path(name).exists():
            print(f"[skip] {name}: checkpoint belum ada")
            continue
        print(f"-- Evaluasi {name}")
        set_seed()
        model = load_for_eval(name, device)
        h = load_json(C.HIST_DIR / f"{name}.json")
        x64 = X[:64].to(device)
        row = {"model": C.DISPLAY[name],
               "n_params": h["config"]["n_params"],
               "train_time_per_epoch_s": float(np.mean(h["epoch_time"])),
               "stability": stability_stats(name, h)}

        if name in ("ae", "sparse_ae", "vae"):
            row["latent_dim"] = C.LATENT_DIM
            xhat = batched(model.reconstruct, X, device)
            row.update({f"test_{k}": v for k, v in recon_metrics(X, xhat).items()})
            if name == "vae":
                z = torch.randn(64, C.LATENT_DIM, device=device)
                row["latency_ms_batch64"] = measure_latency(lambda: model.decode(z), device)
                row["latency_kind"] = "generate 64 sampel dari prior (decoder)"
            else:
                row["latency_ms_batch64"] = measure_latency(lambda: model.reconstruct(x64), device)
                row["latency_kind"] = "rekonstruksi 64 citra (encoder+decoder)"
                Z = batched(model.encode, X, device)
                row["latent_active_fraction"] = float((Z > 1e-3).float().mean())
                row["latent_mean_l1_per_sample"] = float(Z.abs().sum(1).mean())
        else:
            row["latent_dim"] = C.NOISE_DIM if name in ("gan", "dcgan") else "28x28"
            row["test_mse"] = row["test_psnr"] = row["test_ssim"] = None #tanpa encoder/model denoising
            if name in ("gan", "dcgan"):
                z = torch.randn(64, C.NOISE_DIM, device=device)
                row["latency_ms_batch64"] = measure_latency(lambda: model(z), device)
                row["latency_kind"] = "generate 64 sampel (1 langkah)"
            else:
                diff = GaussianDiffusion(C.DDPM_T, device)
                row["latency_ms_batch64"] = measure_latency(
                    lambda: diff.sample(model, 64, device), device, warmup=1, runs=2)
                row["latency_kind"] = f"generate 64 sampel ({C.DDPM_T} langkah denoising)"

        if name in ("vae", "gan", "dcgan", "ddpm"):
            Xg = sample(name, model, C.FID_N, device)
            row["fid"] = fid_score(Xg, extractor, real_feats)
            row["diversity_l2"] = mean_pairwise_distance(Xg)
            row["diversity_l2_real"] = real_div
        else:
            row["fid"] = None
        results[name] = row
        print({k: v for k, v in row.items() if k != "stability"})
        save_json(results, C.METRIC_DIR / "results.json")     # simpan bertahap

    #csv+tabel
    cols = ["model", "latent_dim", "train_time_per_epoch_s", "latency_ms_batch64",
            "test_mse", "test_psnr", "test_ssim", "fid"]
    with open(C.METRIC_DIR / "results.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(cols)
        for r in results.values():
            w.writerow([r.get(c) for c in cols])

    def fmt(v, nd=4):
        return "N/A" if v is None else (f"{v:.{nd}f}" if isinstance(v, float) else str(v))
    lines = ["| Arsitektur | Dim Laten | Train time/epoch (s) | Latency (ms/batch 64) | Test MSE | Test PSNR (dB) | Test SSIM | FID |",
             "|---|---|---|---|---|---|---|---|"]
    for r in results.values():
        lines.append(f"| {r['model']} | {r['latent_dim']} | {fmt(r['train_time_per_epoch_s'], 2)} | "
                     f"{fmt(r['latency_ms_batch64'], 2)} | {fmt(r['test_mse'], 5)} | {fmt(r['test_psnr'], 2)} | "
                     f"{fmt(r['test_ssim'], 4)} | {fmt(r['fid'], 2)} |")
    (C.METRIC_DIR / "results_table.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))

if __name__ == "__main__":
    main()