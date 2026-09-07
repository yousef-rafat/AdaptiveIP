import torch
import torch.nn as nn
import torch.nn.functional as F

# ============================================================
# ADAPTIVE I/P STREAMING WRAPPER
# core_fn: frozen callable (B,3,s,s) [0-1 RGB] -> (B,state_ch,s,s)
# normalization, fp16 and output resize handled inside run_core

class DeltaUpdater(nn.Module):
    """P-frame path: sparse residual correction of the cached output."""
    def __init__(self, in_ch=3, out_ch=3, base=16):
        super().__init__()
        self.out_ch = out_ch
        self.net = nn.Sequential(
            nn.Conv2d(in_ch + out_ch, base, 3, 1, 1), nn.GroupNorm(8, base), nn.GELU(),
            nn.Conv2d(base, base, 3, 1, 1), nn.GroupNorm(8, base), nn.GELU(),
            nn.Conv2d(base, out_ch + 1, 1),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, z, g_prev):
        out = self.net(torch.cat([z, g_prev], 1))
        delta = torch.tanh(out[:, :self.out_ch])
        M = torch.sigmoid(out[:, self.out_ch:])
        return delta, M


class RefreshGate(nn.Module):
    """refresh probability from input change (+ accumulated motion, fed by StreamingNet)."""
    def __init__(self, in_ch=3, hid=8):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, hid, 3, 2, 1), nn.GELU(),
            nn.Conv2d(hid, hid, 3, 2, 1), nn.GELU(),
            nn.AdaptiveAvgPool2d(4), nn.Flatten(),
            nn.Linear(hid * 16, 1))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.constant_(self.net[-1].bias, 2.0)

    def forward(self, z):
        return torch.sigmoid(self.net(z)).view(-1, 1, 1, 1)


class StreamingNet(nn.Module):
    def __init__(self, core_fn, state_ch, size, in_ch=3, up_base=16, tau=0.5):
        super().__init__()
        self.core_fn = core_fn
        self.state_ch = state_ch
        self.size = size
        self.tau = tau
        self.gate = RefreshGate(in_ch=in_ch + 1)   # +1 channel for accumulated motion
        self.updater = DeltaUpdater(in_ch=in_ch, out_ch=state_ch, base=up_base)
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))
        self.reset()

    def count_parameters(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def reset(self):
        self.g_prev = None
        self.frame_prev = None
        self.core_calls = 0
        # accumulated |Δframe| since last refresh
        self.cum = None

    def gate_in(self, z, cum):
        """NEW: gate input = [z, normalized cum]. cum is clamped to [0,8]/8 —
        saturation just means 'very stale', which is max refresh signal, so fine."""
        c = cum.clamp(max=8.0).div(8.0).view(-1, 1, 1, 1).expand(-1, 1, z.shape[-2], z.shape[-1])
        return torch.cat([z, c], 1)

    def resize(self, frame):
        return F.interpolate(frame.float(), size=(self.size, self.size),
                             mode="bilinear", align_corners=False)

    @torch.no_grad()
    def run_core(self, f01):
        if f01.dtype == torch.uint8:
            f01 = f01.float() / 255.0
        else:
            f01 = f01.float()
        return self.core_fn((f01 - self.mean) / self.std).float()

    @torch.no_grad()
    def step(self, frame01, force_refresh=False, tau=None):
        """deployment path: the core runs only on refresh frames"""
        f = self.resize(frame01)
        z = (f - self.frame_prev).abs() if self.frame_prev is not None else f
        first = self.g_prev is None
        if self.cum is None:
            self.cum = torch.zeros(f.shape[0], device=f.device)

        thr = self.tau if tau is None else tau
        r = torch.ones(f.shape[0], 1, 1, 1, device=f.device) if first else self.gate(self.gate_in(z, self.cum))
        refresh = first or force_refresh or bool((r > thr).any())

        if refresh:
            g = self.run_core(f)
            self.core_calls += 1
            self.cum = torch.zeros_like(self.cum)
        else:
            delta, M = self.updater(z, self.g_prev)
            g = self.g_prev + M * delta
            self.cum = self.cum + z.mean(dim=(1, 2, 3))

        self.g_prev = g
        self.frame_prev = f
        return g, refresh
