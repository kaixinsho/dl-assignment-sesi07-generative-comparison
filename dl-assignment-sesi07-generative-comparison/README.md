# Studi Komparatif Empiris Model Generatif: AE, Sparse AE, VAE, GAN, DCGAN, DDPM

Tugas Take-Home Deep Learning (D6421) Sesi 07, Binus University.
Penulis: Gabriella Annabelle Antoniette (NIM 2802520671, kelas LB01). Repo: https://github.com/kaixinsho/dl-assignment-sesi07-generative-comparison

Repo ini membandingkan enam arsitektur generatif pada **Fashion-MNIST** dan membuktikan secara empiris
mengapa bobot/fitur laten sebuah **MLP Classifier** tidak dapat dipakai untuk image generation.

## Struktur
| File | Fungsi |
|---|---|
| `config.py` | Seluruh hyperparameter (seed 42, batch 128, latent 64, dst.) |
| `data.py` | Fashion-MNIST, gabung 70.000 citra, split 80/10/10 dengan seed tetap |
| `models/` | `autoencoders.py` (AE, Sparse AE, VAE), `gans.py` (GAN, DCGAN), `ddpm.py` (U-Net + difusi), `mlp.py` |
| `train.py` | Melatih satu model |
| `mlp_experiment.py` | Eksperimen pembuktian batasan MLP Classifier (Tahap 1-5) |
| `evaluate.py` | MSE, PSNR, SSIM, FID, latency, waktu training per epoch pada Test Set |
| `make_figures.py` | Lima figur wajib |
| `run_all.py` | Menjalankan semuanya berurutan |
| `notebooks/run_on_colab.ipynb` | Notebook siap jalan di Google Colab (GPU T4) |

## Cara menjalankan
```bash
pip install -r requirements.txt
python run_all.py --quick   # uji cepat (1 epoch, data kecil)
python run_all.py           # run penuh; hasil di outputs/
```
Dataset diunduh otomatis lewat `torchvision.datasets.FashionMNIST(download=True)`.

## Reproducibility
`torch.manual_seed(42)`, `np.random.seed(42)`, `random.seed(42)`, cuDNN deterministic; split data memakai
`torch.Generator().manual_seed(42)`. Semua metrik dihitung pada Test Set (10%) yang tidak dipakai saat training.

## Catatan implementasi
- AE/Sparse AE/VAE: encoder 784 -> 256 -> 64; Sparse AE memakai penalti L1 pada latent (lambda = 1e-4).
- Vanilla GAN: MLP; DCGAN: konvolusional dengan BatchNorm. Keduanya memakai loss non-saturating dan BCEWithLogits.
- DDPM: U-Net kecil, T = 1000, jadwal beta linear, prediksi noise (loss MSE), bobot EMA saat sampling.
- FID memakai fitur InceptionV3 (torchvision) dengan N sampel yang sama untuk semua model; angkanya
  konsisten antar model di tugas ini tetapi tidak sebanding dengan angka FID di paper.

## Hasil utama (Test Set, seed 42)
| Model | Dim laten | Train time/epoch (s) | Latency (ms/batch 64) | MSE | PSNR (dB) | SSIM | FID |
|---|---|---|---|---|---|---|---|
| Vanilla AE | 64 | 1.42 | 0.18 | 0.00818 | 21.91 | 0.7425 | N/A |
| Sparse AE | 64 | 1.45 | 0.33 | 0.00963 | 21.15 | 0.7117 | N/A |
| VAE | 64 | 1.74 | 0.09 | 0.01321 | 19.64 | 0.6473 | 91.68 |
| Vanilla GAN | 100 | 3.35 | 0.23 | N/A | N/A | N/A | 118.74 |
| DCGAN | 100 | 16.61 | 10.19 | N/A | N/A | N/A | 28.72 |
| DDPM | 28x28 | 55.98 | 12140.27 | N/A | N/A | N/A | 12.88 |

Keluaran lengkap (metrik JSON/CSV, riwayat loss, lima figur) ada di folder `outputs/`.
Catatan: satu run (seed 42); FID memakai 3.000 sampel dan Inception torchvision, sehingga hanya valid untuk membandingkan model di repo ini.