import argparse
import os
import subprocess
import sys
import time

p = argparse.ArgumentParser()
p.add_argument("--quick", action="store_true")
p.add_argument("--force", action="store_true")
p.add_argument("--models", nargs="*", default=None, help="subset model, mis. --models ae vae")
args = p.parse_args()
if args.quick:
    os.environ["GM_QUICK"] = "1"

import config as C #noqa: E402 (dibaca stlh env GM_QUICK diset)

def run(cmd):
    t0 = time.time()
    print(f"\n>>> {' '.join(cmd)}", flush=True)
    r = subprocess.run([sys.executable] + cmd)
    if r.returncode != 0:
        sys.exit(f"GAGAL: {' '.join(cmd)} (kode {r.returncode})")
    print(f"<<< selesai dalam {(time.time() - t0) / 60:.1f} menit", flush=True)

def main():
    C.CKPT_DIR.mkdir(parents=True, exist_ok=True)
    flag = ["--quick"] if args.quick else []
    for m in (args.models or C.MODEL_NAMES):
        if (C.CKPT_DIR / f"{m}.pt").exists() and not args.force:
            print(f"[skip] {m}: checkpoint sudah ada")
            continue
        run(["train.py", "--model", m] + flag)
    if args.force or not (C.METRIC_DIR / "mlp_experiment.json").exists():
        run(["mlp_experiment.py"] + flag)
    run(["evaluate.py"] + flag)
    run(["make_figures.py"] + flag)
    print(f"\nSEMUA SELESAI. Hasil di: {C.OUT_DIR}")

if __name__ == "__main__":
    main()