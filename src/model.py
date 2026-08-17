import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint as checkpoint


# =====================
# RATIO LAYERS
class ComplexInteractionLayer(nn.Module):
    """Explicit complex interactions: HF, HF*, |H|, |F|.
    HF* exposes relative phase — the term that made phase gradients healthy."""
    def __init__(self, in_c, hid_c):
        super().__init__()
        self.mix = nn.Sequential(
            nn.Conv2d(5 * hid_c + in_c, 2 * hid_c, kernel_size=1),
            nn.GroupNorm(8, 2 * hid_c),
            nn.GELU(),
        )

    def forward(self, Fr, Fi, Hr, Hi):
        inter = torch.cat([
            Hr * Fr - Hi * Fi,                              # Re(HF)
            Hr * Fi + Hi * Fr,                              # Im(HF)
            Hr * Fr + Hi * Fi,                              # Re(HF*) <- relative phase
            Hi * Fr - Hr * Fi,                              # Im(HF*)
            torch.sqrt(Hr * Hr + Hi * Hi + 1e-8),           # |H|
            torch.sqrt(Fr * Fr + Fi * Fi + 1e-8),           # |F|
        ], dim=1)
        return torch.chunk(self.mix(inter), 2, dim=1)


class ComplexRatioBlock(nn.Module):
    def __init__(self, channels):
        super().__init__()
        hidden = channels
        self.to_hidden = nn.Conv2d(2 * channels, 2 * hidden, kernel_size=3, padding=1)
        self.norm = nn.GroupNorm(8, 2 * hidden)
        self.interaction = ComplexInteractionLayer(channels, hidden)
        self.to_out = nn.Conv2d(2 * hidden, 2 * channels, kernel_size=3, padding=1)

        nn.init.zeros_(self.to_out.weight)
        nn.init.zeros_(self.to_out.bias)

    def forward(self, F_real, F_imag):
        F_cat = torch.cat([F_real, F_imag], dim=1)
        H_cat = F.gelu(self.norm(self.to_hidden(F_cat)))
        H_real, H_imag = torch.chunk(H_cat, 2, dim=1)

        update_real, update_imag = self.interaction(F_real, F_imag, H_real, H_imag)
        update_cat = torch.cat([update_real, update_imag], dim=1)

        out_real, out_imag = torch.chunk(self.to_out(update_cat), 2, dim=1)
        return F_real + out_real, F_imag + out_imag


# ============================================================================
# COARSE TEMPORAL CONDITIONER:
# Pooling here is ok because the output is a smooth prior, never the gate.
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
    """Recurrent temporal prior at 32x32 from cheap pooled log-magnitude."""
    def __init__(self, in_ch=3, base=32, hidden=32):
        super().__init__()
        self.enc = nn.Sequential(
            nn.Conv2d(in_ch, base, 3, 1, 1), nn.GroupNorm(8, base), nn.GELU(),
            nn.Conv2d(base, hidden, 3, 2, 1), nn.GroupNorm(8, hidden), nn.GELU(),
        )
        self.cell = ConvGRUCell(hidden, hidden)
        self.head = nn.Conv2d(hidden, 1, 1)

    def forward(self, x_pooled, h=None):
        h = self.cell(self.enc(x_pooled), h)
        return torch.sigmoid(self.head(h)), h


# ============================================================
# RATIO CORE: full-res RatioLayers, coarse map = conditioning only
class MirageNet(nn.Module):
    def __init__(self, in_ch=3, base=16, num_blocks=2, alpha=2.0, use_checkpoint=True):
        super().__init__()
        self.alpha = alpha
        self.use_checkpoint = use_checkpoint

        self.coarse = CoarseGate(in_ch, 32, 32)

        # +1 channel = upsampled coarse prior
        self.embed = nn.Conv2d(2 * in_ch + 1, 2 * base, 3, padding=1)
        self.norm = nn.GroupNorm(8, 2 * base)

        self.blocks = nn.ModuleList(
            [ComplexRatioBlock(base) for _ in range(num_blocks)]
        )

        self.head = nn.Conv2d(2 * base, 2, 1)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, F_real, F_imag, mag, h=None):
        # coarse temporal prior from cheap pooled log-magnitude
        c, h = self.coarse(F.adaptive_max_pool2d(mag, 64), h)
        cu = F.interpolate(c, size=F_real.shape[-2:], mode="bilinear", align_corners=False)

        H_embed = F.gelu(self.norm(self.embed(torch.cat([F_real, F_imag, cu], dim=1))))
        Fr, Fi = torch.chunk(H_embed, 2, dim=1)
        for blk in self.blocks:
            if self.use_checkpoint and self.training:
                Fr, Fi = checkpoint.checkpoint(blk, Fr, Fi, use_reentrant=False)
            else:
                Fr, Fi = blk(Fr, Fi)

        delta = self.head(torch.cat([Fr, Fi], dim=1))
        return self.alpha * torch.tanh(delta), c, h


# ========================
# P-FRAME UPDATER 
class DeltaUpdater(nn.Module):
    """Sparse residual correction of the cached gate for P-frames.
    input: z (3) + g_prev (2) = 5 -> (delta_real, delta_imag, mask)"""
    def __init__(self, in_ch=3, base=16):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch + 2, base, 3, 1, 1), nn.GroupNorm(8, base), nn.GELU(),
            nn.Conv2d(base, base, 3, 1, 1), nn.GroupNorm(8, base), nn.GELU(),
            nn.Conv2d(base, 3, 1),
        )
        # zero-init delta head so g_upd starts equal to g_prev (identity)
        nn.init.zeros_(self.net[-1].weight[:2])
        nn.init.zeros_(self.net[-1].bias[:2])

    def forward(self, z, g_prev):
        out = self.net(torch.cat([z, g_prev], 1))
        return torch.tanh(out[:, :2]), torch.sigmoid(out[:, 2:3])


class RefreshGate(nn.Module):
    def __init__(self, in_ch=3, hid=8):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, hid, 3, 2, 1), nn.GELU(),
            nn.Conv2d(hid, hid, 3, 2, 1), nn.GELU(),
            nn.AdaptiveAvgPool2d(4), nn.Flatten(), nn.Linear(hid * 16, 1))

    def forward(self, z):
        return torch.sigmoid(self.net(z)).view(-1, 1, 1, 1)


# ============================================================
# STREAMING WRAPPER (adaptive I/P logic)
class StreamingMirageNet(nn.Module):
    """I-frames run the RatioCore, P-frames run the tiny updater.
    Caches h, g_prev, mag_prev between single-frame calls."""
    def __init__(self, tau=0.5, base=64, blocks=6, use_checkpoint=True):
        super().__init__()
        self.core = MirageNet(base=base, blocks=blocks, use_checkpoint=use_checkpoint)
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

    @torch.no_grad()
    def step(self, Fr, Fi, mag):
        """Inference-only single-frame step."""
        B = mag.shape[0]
        z = (mag - self.mag_prev).abs() if self.mag_prev is not None else mag
        first = self.g_prev is None

        if first:
            r = torch.ones(B, 1, 1, 1, device=mag.device)
            refresh = True
        else:
            r = self.gate(z)
            refresh = bool((r > self.tau).any())

        if refresh or first:
            g_hat, _, h_new = self.core(Fr, Fi, mag, self.h)
            self.h = h_new
        else:
            g_hat = None

        if first or refresh:
            g = g_hat
        else:
            delta, M = self.updater(z, self.g_prev)
            g = self.g_prev + M * delta

        self.g_prev = g
        self.mag_prev = mag
        return g, r
