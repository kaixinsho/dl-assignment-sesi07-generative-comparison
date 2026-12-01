import math
import torch
import torch.nn as nn
import torch.nn.functional as F

def sinusoidal_embedding(t, dim):
    half = dim // 2
    freqs = torch.exp(-math.log(10000.0) * torch.arange(half, device=t.device) / half)
    args = t.float()[:, None] * freqs[None, :]
    return torch.cat([args.sin(), args.cos()], dim=1)

class ResBlock(nn.Module):
    def __init__(self, in_ch, out_ch, tdim):
        super().__init__()
        self.norm1 = nn.GroupNorm(8, in_ch)
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, padding=1)
        self.t_proj = nn.Linear(tdim, out_ch)
        self.norm2 = nn.GroupNorm(8, out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, padding=1)
        self.skip = nn.Conv2d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()

    def forward(self, x, temb):
        h = self.conv1(F.silu(self.norm1(x)))
        h = h + self.t_proj(F.silu(temb))[:, :, None, None]
        h = self.conv2(F.silu(self.norm2(h)))
        return h + self.skip(x)

class UNet(nn.Module):
    def __init__(self, base=64):
        super().__init__()
        self.base = base
        tdim = base * 4
        self.time_mlp = nn.Sequential(nn.Linear(base, tdim), nn.SiLU(), nn.Linear(tdim, tdim))
        self.conv_in = nn.Conv2d(1, base, 3, padding=1)
        self.d1 = ResBlock(base, base, tdim) #64 @28
        self.down1 = nn.Conv2d(base, base, 3, 2, 1) #-> 14
        self.d2 = ResBlock(base, base * 2, tdim) #128 @14
        self.down2 = nn.Conv2d(base * 2, base * 2, 3, 2, 1) #-> 7
        self.m1 = ResBlock(base * 2, base * 4, tdim) #256 @7
        self.m2 = ResBlock(base * 4, base * 4, tdim)
        self.up1 = nn.ConvTranspose2d(base * 4, base * 2, 4, 2, 1) #-> 14
        self.u1 = ResBlock(base * 4, base * 2, tdim) #concat skip s2 (128+128)
        self.up2 = nn.ConvTranspose2d(base * 2, base, 4, 2, 1) #-> 28
        self.u2 = ResBlock(base * 2, base, tdim) #concat skip s1 (64+64)
        self.out_norm = nn.GroupNorm(8, base)
        self.out = nn.Conv2d(base, 1, 3, padding=1)

    def forward(self, x, t):
        temb = self.time_mlp(sinusoidal_embedding(t, self.base))
        h = self.conv_in(x)
        s1 = self.d1(h, temb)
        s2 = self.d2(self.down1(s1), temb)
        h = self.down2(s2)
        h = self.m2(self.m1(h, temb), temb)
        h = self.u1(torch.cat([self.up1(h), s2], 1), temb)
        h = self.u2(torch.cat([self.up2(h), s1], 1), temb)
        return self.out(F.silu(self.out_norm(h)))

class GaussianDiffusion:
    def __init__(self, T, device, beta_start=1e-4, beta_end=0.02):
        self.T = T
        self.betas = torch.linspace(beta_start, beta_end, T, device=device)
        self.alphas = 1.0 - self.betas
        self.ab = torch.cumprod(self.alphas, dim=0) #alpha_bar_t
        self.ab_prev = torch.cat([torch.ones(1, device=device), self.ab[:-1]])
        self.sqrt_ab = self.ab.sqrt()
        self.sqrt_1mab = (1.0 - self.ab).sqrt()
        #koefisien mean posterior q(x_{t-1} | x_t, x_0)
        self.coef_x0 = self.betas * self.ab_prev.sqrt() / (1.0 - self.ab)
        self.coef_xt = (1.0 - self.ab_prev) * self.alphas.sqrt() / (1.0 - self.ab)
        self.post_var = self.betas * (1.0 - self.ab_prev) / (1.0 - self.ab)

    def q_sample(self, x0, t, noise):
        return self.sqrt_ab[t][:, None, None, None] * x0 + self.sqrt_1mab[t][:, None, None, None] * noise

    def loss(self, model, x0):
        t = torch.randint(0, self.T, (x0.size(0),), device=x0.device)
        noise = torch.randn_like(x0)
        return F.mse_loss(model(self.q_sample(x0, t, noise), t), noise)

    @torch.no_grad()
    def sample(self, model, n, device, generator=None, record=None, amp=True):
        x = torch.randn(n, 1, 28, 28, device=device, generator=generator)
        record_set = set(record) if record is not None else set()
        frames = []
        use_amp = amp and device.type == "cuda"
        for t in reversed(range(self.T)):
            if t in record_set:
                frames.append(x.clamp(-1, 1).float().cpu())
            tt = torch.full((n,), t, device=device, dtype=torch.long)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                eps = model(x, tt)
            eps = eps.float()
            x0_hat = ((x - self.sqrt_1mab[t] * eps) / self.sqrt_ab[t]).clamp(-1, 1)
            mean = self.coef_x0[t] * x0_hat + self.coef_xt[t] * x
            if t > 0:
                x = mean + self.post_var[t].sqrt() * torch.randn(x.shape, device=device, generator=generator)
            else:
                x = mean
        if record is not None:
            frames.append(x.clamp(-1, 1).float().cpu())
            return x, frames
        return x