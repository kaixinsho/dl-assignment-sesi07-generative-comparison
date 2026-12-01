import torch
import config as C
from models import GaussianDiffusion

@torch.no_grad()
def sample(name, model, n, device, seed=C.SEED, batch=500):
    g = torch.Generator(device=device)
    g.manual_seed(seed)
    diffusion = GaussianDiffusion(C.DDPM_T, device) if name == "ddpm" else None
    model.eval()
    outs = []
    for i in range(0, n, batch):
        b = min(batch, n - i)
        if name == "vae":
            x = model.decode(torch.randn(b, C.LATENT_DIM, device=device, generator=g))
        elif name in ("gan", "dcgan"):
            x = (model(torch.randn(b, C.NOISE_DIM, device=device, generator=g)) + 1) / 2
        elif name == "ddpm":
            x = (diffusion.sample(model, b, device, generator=g) + 1) / 2
        else:
            raise ValueError(name)
        outs.append(x.clamp(0, 1).float().cpu())
    return torch.cat(outs)