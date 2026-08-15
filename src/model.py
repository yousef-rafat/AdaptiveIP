import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint as checkpoint

class DilatedResBlock(nn.Module):
    def __init__(self, ch, dilation=1):
        super().__init__()
        self.conv1 = nn.Conv2d(ch, ch, 3, padding=dilation, dilation=dilation, bias=False)
        self.norm1 = nn.GroupNorm(8, ch)
        self.act1 = nn.GELU()
        self.conv2 = nn.Conv2d(ch, ch, 3, padding=1, bias=False)
        self.norm2 = nn.GroupNorm(8, ch)
        self.act2 = nn.GELU()

    def forward(self, x):
        r = x
        x = self.act1(self.norm1(self.conv1(x)))
        x = self.norm2(self.conv2(x))
        return self.act2(x + r)


class ConvGRUCell(nn.Module):
    def __init__(self, in_ch, hidden, k=3):
        super().__init__()
        self.Wz = nn.Conv2d(in_ch, hidden, k, padding=1); self.Uz = nn.Conv2d(hidden, hidden, k, padding=1)
        self.Wr = nn.Conv2d(in_ch, hidden, k, padding=1); self.Ur = nn.Conv2d(hidden, hidden, k, padding=1)
        self.Wh = nn.Conv2d(in_ch, hidden, k, padding=1); self.Uh = nn.Conv2d(hidden, hidden, k, padding=1)

    def forward(self, x, h):
        if h is None:
            h = torch.zeros(x.shape[0], self.Uz.out_channels, x.shape[2], x.shape[3], device=x.device)
        z = torch.sigmoid(self.Wz(x) + self.Uz(h))
        r = torch.sigmoid(self.Wr(x) + self.Ur(h))
        h_hat = torch.tanh(self.Wh(x) + r * self.Uh(h))
        return (1 - z) * h + z * h_hat


class CoarseGate(nn.Module):
    """Stage 1 ACROSS time: recurrent coarse gate at 32x32."""
    def __init__(self, in_ch=3, base=32, hidden=32):
        super().__init__()
        self.enc = nn.Sequential(
            nn.Conv2d(in_ch, base, 3, 1, 1), nn.GroupNorm(8, base), nn.GELU(),
            nn.Conv2d(base, hidden, 3, 2, 1), nn.GroupNorm(8, hidden), nn.GELU(),
        )
        self.cell = ConvGRUCell(hidden, hidden)
        self.head = nn.Conv2d(hidden, 1, 1)

    def forward(self, x64, h=None):
        h = self.cell(self.enc(x64), h)
        return torch.sigmoid(self.head(h)), h


class FineRefiner(nn.Module):
    """Stage 2 WITHIN frame: residual-guided learned interpolation at 512."""
    def __init__(self, in_ch=3, base=32):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(2*in_ch + 1, base, 3, 1, 1), nn.GroupNorm(8, base), nn.GELU(),
            nn.Conv2d(base, base, 3, 2, 1), nn.GroupNorm(8, base), nn.GELU(),
            DilatedResBlock(base, 2),
            DilatedResBlock(base, 4),
            nn.Upsample(scale_factor=2, mode="nearest"),
            nn.Conv2d(base, base//2, 3, 1, 1), nn.GroupNorm(8, base//2), nn.GELU(),
            nn.Conv2d(base//2, 2, 1),
        )

        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, res512, coarse_up):
        x = torch.cat([res512, coarse_up, res512 * coarse_up], 1)
        return self.net(x)

class DeltaUpdater(nn.Module):
    """Tiny net: predicts a sparse gate delta for P-frames from cheap features.

    input: z (3) + g_prev (2) + res_norm (3) = 8 -> (delta_real, delta_imag, mask)
    """
    def __init__(self, in_ch=3, base=16):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(2 * in_ch + 1, base, 3, 1, 1), nn.GroupNorm(8, base), nn.GELU(),
            nn.Conv2d(base, base, 3, 1, 1), nn.GroupNorm(8, base), nn.GELU(),
            nn.Conv2d(base, 3, 1),                      # delta_real, delta_imag, mask logit
        )
        # zero-init delta head so g_upd starts equal to g_prev (identity)
        nn.init.zeros_(self.net[-1].weight[:2])
        nn.init.zeros_(self.net[-1].bias[:2])

    def forward(self, z, g_prev, res_norm):
        out = self.net(torch.cat([z, g_prev, res_norm], 1))
        return out[:, :2], torch.sigmoid(out[:, 2:3])   # delta (2ch), M (1ch)

class RefreshGate(nn.Module):
    def __init__(self, in_ch=3, hid=8):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, hid, 3, 2, 1), nn.GELU(),
            nn.Conv2d(hid, hid, 3, 2, 1), nn.GELU(),
            nn.AdaptiveAvgPool2d(4), nn.Flatten(), nn.Linear(hid*16, 1))
    def forward(self, z): 
        return torch.sigmoid(self.net(z)).view(-1, 1, 1, 1)

class MirageNet(nn.Module):
    """Video-native soft two-stage spectral gate. Image = T=1 (h=None)."""
    def __init__(self, in_ch=3, base=64, hidden=64):
        super().__init__()
        self.coarse = CoarseGate(in_ch, base, hidden)
        self.fine = FineRefiner(in_ch, base)

    def forward(self, res512, h=None):
        c, h = self.coarse(F.max_pool2d(res512, 8), h)
        cu = F.interpolate(c, size=res512.shape[-2:], mode="bilinear", align_corners=False)
        return self.fine(res512, cu), c, h

class StreamingMirageNet(nn.Module):
    """Option 3: I-frames run the core, P-frames run the tiny updater.

    Caches h, g_prev, mag_prev between single-frame calls.
    """
    def __init__(self, tau=0.5):
        super().__init__()
        self.core = MirageNet()
        self.gate = RefreshGate()
        self.updater = DeltaUpdater()
        self.tau = tau
        self.reset()

    def count_parameters(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def reset(self):
        self.h = None
        self.g_prev = None
        self.mag_prev = None

    def step(self, res_norm, mag):
        B = res_norm.shape[0]
        z = (mag - self.mag_prev).abs() if self.mag_prev is not None else mag
        first = self.g_prev is None

        if first:
            r = torch.ones(B, 1, 1, 1, device=mag.device)
            refresh = True
        else:
            r = self.gate(z)
            refresh = bool((r > self.tau).any())

        # teacher (full CNN): always in training, only on refresh at inference
        if self.training or refresh or first:
            g_hat, _, h_new = self.core(F.max_pool2d(res_norm, 2), self.h)
            self.h = h_new.detach()
        else:
            g_hat = None

        z512 = F.max_pool2d(z, 2)
        res512 = F.max_pool2d(res_norm, 2)

        if first:
            g = g_hat
        elif self.training:
            delta, M = self.updater(z512, self.g_prev, res512)
            g = torch.clamp(self.g_prev + M * delta, 0.0, 1.0)
        else:
            if refresh:
                g = g_hat
            else:
                delta, M = self.updater(z512, self.g_prev, res512)
                g = torch.clamp(self.g_prev + M * delta, 0.0, 1.0)

        self.g_prev = g.detach()
        self.mag_prev = mag.detach()
        return g, r, (g_hat.detach() if g_hat is not None else None)
