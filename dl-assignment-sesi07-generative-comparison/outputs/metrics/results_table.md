| Arsitektur | Dim Laten | Train time/epoch (s) | Latency (ms/batch 64) | Test MSE | Test PSNR (dB) | Test SSIM | FID |
|---|---|---|---|---|---|---|---|
| Vanilla AE | 64 | 1.42 | 0.18 | 0.00818 | 21.91 | 0.7425 | N/A |
| Sparse AE | 64 | 1.45 | 0.33 | 0.00963 | 21.15 | 0.7117 | N/A |
| VAE | 64 | 1.74 | 0.09 | 0.01321 | 19.64 | 0.6473 | 91.68 |
| Vanilla GAN | 100 | 3.35 | 0.23 | N/A | N/A | N/A | 118.74 |
| DCGAN | 100 | 16.61 | 10.19 | N/A | N/A | N/A | 28.72 |
| DDPM | 28x28 | 55.98 | 12140.27 | N/A | N/A | N/A | 12.88 |
