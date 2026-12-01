import os
from pathlib import Path

SEED = 42
ROOT = Path(__file__).resolve().parent
QUICK = os.environ.get("GM_QUICK") == "1" #mode uji cepet (1 epoch,data kecil)

DATA_DIR = ROOT / "data"
_out = os.environ.get("GM_OUT_DIR")
OUT_DIR = Path(_out) if _out else ROOT / "outputs"
if QUICK:
    OUT_DIR = OUT_DIR.parent / (OUT_DIR.name + "_quick")
CKPT_DIR = OUT_DIR / "checkpoints"
HIST_DIR = OUT_DIR / "history"
METRIC_DIR = OUT_DIR / "metrics"
FIG_DIR = OUT_DIR / "figures"
FIGDATA_DIR = OUT_DIR / "figure_data"

#data (Fashion-MNIST, split 80/10/10, batch 128)
BATCH_SIZE = 128
QUICK_SIZES = (4096, 1024, 1024) #(train, val, test) saat --quick

#dimensi
LATENT_DIM = 64 #AE, Sparse AE, VAE (dan z_MLP)
NOISE_DIM = 100 #prior noise GAN & DCGAN
SPARSE_LAMBDA = 1e-4 #bobot penalti L1 pada Sparse AE
DDPM_T = 1000 #jumlah langkah difusi

#training
EPOCHS = {"ae": 30, "sparse_ae": 30, "vae": 30, "gan": 50, "dcgan": 30, "ddpm": 30,
          "mlp": 40, "mlp_decoder": 20}
LR = {"ae": 1e-3, "sparse_ae": 1e-3, "vae": 1e-3, "gan": 2e-4, "dcgan": 2e-4, "ddpm": 2e-4,
      "mlp": 1e-3, "mlp_decoder": 1e-3}
FID_N = 3000 #jumlah sampel sintetis utk FID (semua model sama)
if QUICK:
    EPOCHS = {k: 1 for k in EPOCHS}
    FID_N = 300

MODEL_NAMES = ["ae", "sparse_ae", "vae", "gan", "dcgan", "ddpm"]
DISPLAY = {"ae": "Vanilla AE", "sparse_ae": "Sparse AE", "vae": "VAE",
           "gan": "Vanilla GAN", "dcgan": "DCGAN", "ddpm": "DDPM"}
CLASSES = ["T-shirt/top", "Trouser", "Pullover", "Dress", "Coat",
           "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot"]