import torch
import config as C
from .autoencoders import VAE, Autoencoder
from .ddpm import GaussianDiffusion, UNet
from .gans import (DCGANDiscriminator, DCGANGenerator, VanillaDiscriminator,
                   VanillaGenerator, dcgan_init)
from .mlp import LatentDecoder, MLPClassifier

def build_model(name):
    if name in ("ae", "sparse_ae"):
        return Autoencoder(C.LATENT_DIM)
    if name == "vae":
        return VAE(C.LATENT_DIM)
    if name == "gan":
        return VanillaGenerator(C.NOISE_DIM), VanillaDiscriminator()
    if name == "dcgan":
        G, D = DCGANGenerator(C.NOISE_DIM), DCGANDiscriminator()
        G.apply(dcgan_init)
        D.apply(dcgan_init)
        return G, D
    if name == "ddpm":
        return UNet()
    raise ValueError(name)

def ckpt_path(name):
    return C.CKPT_DIR / f"{name}.pt"

def load_for_eval(name, device):
    ck = torch.load(ckpt_path(name), map_location=device)
    m = build_model(name)
    if name in ("gan", "dcgan"):
        m = m[0]
        m.load_state_dict(ck["G"])
    else:
        m.load_state_dict(ck["model"])
    return m.to(device).eval()