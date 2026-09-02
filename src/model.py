import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint as checkpoint
from dtcwt import DTCWTForward, DTCWTInverse

# DTCWT LAYOUT HELPERS
def canon_y(y):
    s = tuple(y.shape)
    if y.is_complex() and s[-1] == 6: return torch.stack([y.real, y.imag], dim=-2), ("cx",)
    if s[-2] == 2 and s[-1] == 6: return y, None
    if s[-2] == 6 and s[-1] == 2: return y.transpose(-2, -1), ("swap",)
    if s[-4] == 6 and s[-1] == 2: return y.permute(0, 1, 3, 4, 5, 2), ("p1",)
    if s[-3] == 6 and s[-1] == 2: return y.permute(0, 1, 2, 4, 5, 3), ("p3",)
    if s[-4] == 2 and s[-1] == 6: return y.permute(0, 1, 3, 4, 2, 5), ("p2",)
    raise RuntimeError(f"Unknown DTCWT yh layout: {s}")

def y2c(y): return torch.complex(y[..., 0, :], y[..., 1, :])
def c2y(c): return torch.stack([c.real, c.imag], dim=-2)

def decanon_y(y, tag):
    if tag is None: return y
    if tag[0] == "cx": return torch.complex(y[..., 0, :], y[..., 1, :])
    if tag[0] == "swap": return y.transpose(-2, -1)
    if tag[0] == "p1": return y.permute(0, 1, 5, 2, 3, 4)
    if tag[0] == "p3": return y.permute(0, 1, 2, 5, 3, 4)
    if tag[0] == "p2": return y.permute(0, 1, 4, 2, 3, 5)
    raise RuntimeError(f"Unknown decanon tag: {tag}")

# ============================================================
# RATIO LAYERS
class ComplexInteractionLayer(nn.Module):
    """Memory-efficient: split 6-way cat into 3 groups of 2."""
    def __init__(self, hid_c):
        super().__init__()
        out = 2 * hid_c
        self.m1 = nn.Conv2d(2 * hid_c, out, 1)  # HF
        self.m2 = nn.Conv2d(2 * hid_c, out, 1)  # HF*
        self.m3 = nn.Conv2d(2 * hid_c, out, 1)  # magnitudes

        self.norm = nn.GroupNorm(8, out)
        self.act = nn.GELU()

    def forward(self, Fr, Fi, Hr, Hi):
        hf_re = Hr * Fr - Hi * Fi
        hf_im = Hr * Fi + Hi * Fr
        y1 = self.m1(torch.cat([hf_re, hf_im], dim=1))

        hf_star_re = Hr * Fr + Hi * Fi
        hf_star_im = Hi * Fr - Hr * Fi
        y2 = self.m2(torch.cat([hf_star_re, hf_star_im], dim=1))

        h_mag = torch.sqrt(Hr * Hr + Hi * Hi + 1e-8)
        f_mag = torch.sqrt(Fr * Fr + Fi * Fi + 1e-8)
        y3 = self.m3(torch.cat([h_mag, f_mag], dim=1))

        y = y1 + y2 + y3
        return torch.chunk(self.act(self.norm(y)), 2, dim=1)


class ComplexRatioBlock(nn.Module):
    def __init__(self, ch):
        super().__init__()
        self.to_hidden = nn.Conv2d(2 * ch, 2 * ch, 3, padding=1)
        self.norm = nn.GroupNorm(8, 2 * ch)
        self.inter = ComplexInteractionLayer(ch)
        self.to_out = nn.Conv2d(2 * ch, 2 * ch, 3, padding=1)
        nn.init.zeros_(self.to_out.weight)
        nn.init.zeros_(self.to_out.bias)

    def forward(self, Fr, Fi):
        H = F.gelu(self.norm(self.to_hidden(torch.cat([Fr, Fi], dim=1))))
        Hr, Hi = torch.chunk(H, 2, dim=1)
        ur, ui = self.inter(Fr, Fi, Hr, Hi)
        or_, oi = torch.chunk(self.to_out(torch.cat([ur, ui], dim=1)), 2, dim=1)
        return Fr + or_, Fi + oi


# ============================================================
# DYNAMIC SUBBAND NET
# polar complex gain: G = exp(u) * e^{i*theta}
# u < 0 unbounded attenuation, u > 0 capped by boost_cap
# zero-init head -> u = v = 0 -> G = 1 exactly (identity at init)
# polar complex gain: G = exp(u) * e^{i*theta}
# u < 0 unbounded attenuation, u > 0 capped by boost_cap
# zero-init head -> u = v = 0 -> G = 1 exactly (identity at init)
class DynamicSubbandNet(nn.Module):
    def __init__(self, in_ch=3, base=32, num_blocks=6,
                 use_checkpoint=True, tile_size=64, active_ratio=0.25,
                 boost_cap=2.0):
        super().__init__()
        self.in_ch = in_ch
        self.use_checkpoint = use_checkpoint
        self.tile_size = tile_size
        self.active_ratio = active_ratio
        self.boost_cap = boost_cap
        # compile-friendly k: int-only math, no SymFloat promotion
        self._ratio_pct = max(1, int(round(active_ratio * 100)))

        self.embed = nn.Conv2d(2 * in_ch, 2 * base, 3, padding=1)
        self.norm = nn.GroupNorm(8, 2 * base)
        self.blocks = nn.ModuleList([ComplexRatioBlock(base) for _ in range(num_blocks)])
        self.head = nn.Conv2d(2 * base, 2 * in_ch, 1)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

        # mask gates the deviation from identity, starts open.
        # computed at half res (it's a smooth 5x5-RF map) -> cheap
        self.mask_net = nn.Sequential(
            nn.Conv2d(2 * in_ch, base, 3, padding=1), nn.GELU(),
            nn.Conv2d(base, in_ch, 1), nn.Sigmoid()
        )
        nn.init.zeros_(self.mask_net[2].weight)
        nn.init.constant_(self.mask_net[2].bias, 3.0)

    def forward(self, Fr, Fi):
        N, C, H, W = Fr.shape
        T = self.tile_size

        with torch.autocast(device_type=Fr.device.type, enabled=self.training):
            mi = F.interpolate(torch.cat([Fr, Fi], dim=1),
                               size=(H // 2, W // 2), mode='area')
            m = self.mask_net(mi)
        mask = F.interpolate(m, size=(H, W), mode='bilinear')

        pad_h = (T - H % T) % T
        pad_w = (T - W % T) % T
        if pad_h > 0 or pad_w > 0:
            Fr_p = F.pad(Fr, (0, pad_w, 0, pad_h), mode='reflect')
            Fi_p = F.pad(Fi, (0, pad_w, 0, pad_h), mode='reflect')
            M_p  = F.pad(mask, (0, pad_w, 0, pad_h), mode='reflect')
        else:
            Fr_p, Fi_p, M_p = Fr, Fi, mask
        H_pad, W_pad = Fr_p.shape[-2:]
        H_t, W_t = H_pad // T, W_pad // T

        def tiles(x):
            return x.view(N, C, H_t, T, W_t, T).permute(0, 2, 4, 1, 3, 5).reshape(-1, C, T, T)
        Fr_t, Fi_t, M_t = tiles(Fr_p), tiles(Fi_p), tiles(M_p)

        # hard routing: one avg_pool over |F|, int-only k
        with torch.no_grad():
            mag = torch.sqrt(Fr_p.float() ** 2 + Fi_p.float() ** 2 + 1e-8)
            tile_energy = F.avg_pool2d(mag, T).mean(1).flatten()
            k = max(1, (tile_energy.shape[0] * self._ratio_pct) // 100)
            _, active_idx = torch.topk(tile_energy, k)

        Fr_a, Fi_a, M_a = Fr_t[active_idx], Fi_t[active_idx], M_t[active_idx]

        with torch.autocast(device_type=Fr.device.type, enabled=self.training):
            h = F.gelu(self.norm(self.embed(torch.cat([Fr_a, Fi_a], dim=1))))
            Hr, Hi = torch.chunk(h, 2, dim=1)
            for blk in self.blocks:
                if self.use_checkpoint and self.training:
                    Hr, Hi = checkpoint.checkpoint(blk, Hr, Hi, use_reentrant=False)
                else:
                    Hr, Hi = blk(Hr, Hi)
            d = self.head(torch.cat([Hr, Hi], dim=1))

        # M=0 -> u=v=0 -> G=1
        u = d[:, :C].float() * M_a
        v = d[:, C:].float() * M_a

        log_gain = torch.where(u >= 0,
                               self.boost_cap * torch.tanh(u / self.boost_cap), u)
        theta = math.pi * torch.tanh(v)
        G_a = torch.polar(torch.exp(log_gain), theta)

        # scatter back (inactive tiles stay identity)
        G_t = torch.complex(torch.ones_like(Fr_t), torch.zeros_like(Fi_t))
        G_t[active_idx] = G_a

        def untiles(x):
            return x.view(N, H_t, W_t, C, T, T).permute(0, 3, 1, 4, 2, 5).reshape(N, C, H_pad, W_pad)
        G = untiles(G_t)

        if pad_h > 0 or pad_w > 0:
            G = G[..., :H, :W]
        return G

class CoarseSubbandNet(nn.Module):
    """Gain net for level >= 2 bands. Same polar gain, no tiling."""
    def __init__(self, in_ch=3, base=24, num_blocks=2, boost_cap=1.5):
        super().__init__()
        self.in_ch = in_ch
        self.boost_cap = boost_cap
        self.embed = nn.Conv2d(2 * in_ch, 2 * base, 3, padding=1)
        self.norm = nn.GroupNorm(8, 2 * base)
        self.blocks = nn.ModuleList([ComplexRatioBlock(base) for _ in range(num_blocks)])
        self.head = nn.Conv2d(2 * base, 2 * in_ch, 1)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, Fr, Fi):
        h = F.gelu(self.norm(self.embed(torch.cat([Fr, Fi], dim=1))))
        Hr, Hi = torch.chunk(h, 2, dim=1)
        for blk in self.blocks:
            Hr, Hi = blk(Hr, Hi)
        d = self.head(torch.cat([Hr, Hi], dim=1))
        u, v = d[:, :self.in_ch], d[:, self.in_ch:]
        log_gain = torch.where(u >= 0,
                               self.boost_cap * torch.tanh(u / self.boost_cap), u)
        return torch.polar(torch.exp(log_gain), math.pi * torch.tanh(v))

class LowpassNet(nn.Module):
    def __init__(self, in_ch=3, base=64, num_blocks=8):
        super().__init__()
        self.embed = nn.Conv2d(in_ch, base, 3, padding=1)
        self.norm = nn.GroupNorm(8, base)
        blocks = []
        for i in range(num_blocks):
            dil = 2 if 2 <= i < 4 else 1   # dilated middle: see multiple moiré periods
            blk = nn.Sequential(
                nn.Conv2d(base, base, 3, padding=dil, dilation=dil),
                nn.GroupNorm(8, base), nn.GELU(),
                nn.Conv2d(base, base, 3, padding=dil, dilation=dil),
                nn.GroupNorm(8, base),
            )
            nn.init.zeros_(blk[3].weight)
            nn.init.zeros_(blk[3].bias)   # identity at init
            blocks.append(blk)
        self.blocks = nn.ModuleList(blocks)
        self.head = nn.Conv2d(base, in_ch, 1)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, yl):
        h = F.gelu(self.norm(self.embed(yl)))
        for blk in self.blocks:
            h = h + F.gelu(blk(h))
        return yl + self.head(h)

class MirageNet(nn.Module):
    def __init__(self, in_ch=3, base=32, num_blocks=6, levels=3,
                 use_checkpoint=True, tile_size=64, active_ratio=0.25,
                 boost_cap=2.0, lp_base=64, lp_blocks=8,
                 coarse_base=24, coarse_blocks=2):
        super().__init__()
        self.levels = levels
        self.dwt = DTCWTForward(J=levels)
        self.iwt = DTCWTInverse()
        self.lowpass_net_ = LowpassNet(in_ch=in_ch, base=lp_base, num_blocks=lp_blocks)
        self.subnet = DynamicSubbandNet(
            in_ch, base, num_blocks,
            use_checkpoint=use_checkpoint, tile_size=tile_size,
            active_ratio=active_ratio, boost_cap=boost_cap)
        # one net per coarse level (levels-2 of them; 1 when levels=3)
        self.coarse_nets = nn.ModuleList([
            CoarseSubbandNet(in_ch, coarse_base, coarse_blocks, boost_cap=1.5)
            for _ in range(max(0, levels - 2))])
        # tiny pixel-space residual head (catches non-band-limited leftovers)
        self.refine = nn.Sequential(
            nn.Conv2d(in_ch, 16, 3, padding=1), nn.GELU(),
            nn.Conv2d(16, in_ch, 1))
        nn.init.zeros_(self.refine[-1].weight)
        nn.init.zeros_(self.refine[-1].bias)

    def forward(self, frame):
        yl, yh = self.dwt(frame)
        yh_out = []

        for level_idx, y in enumerate(yh):
            yc, tag = canon_y(y)
            if not getattr(self, "_layout_printed", False):
                print(f"DTCWT yh layout {tuple(y.shape)} -> canonical {tuple(yc.shape)}")
                self._layout_printed = True
            c = y2c(yc)

            B_, C_, H_, W_, _ = c.shape
            c6 = c.permute(0, 4, 1, 2, 3).reshape(B_ * 6, C_, H_, W_)
            if level_idx < 2:
                G6 = self.subnet(c6.real, c6.imag)
            else:
                G6 = self.coarse_nets[level_idx - 2](c6.real, c6.imag)
            G = G6.view(B_, 6, C_, H_, W_).permute(0, 2, 3, 4, 1)

            yh_out.append(decanon_y(c2y(c * G), tag))

        yl_out = self.lowpass_net_(yl)
        cleaned = self.iwt((yl_out, yh_out))
        if torch.is_complex(cleaned):
            cleaned = cleaned.real
        cleaned = cleaned + self.refine(cleaned)
        return cleaned.clamp(0.0, 1.0)

# ============================================================
# Streaming wrapper
class DeltaUpdater(nn.Module):
    def __init__(self, in_ch=3, base=16):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch + in_ch, base, 3, 1, 1), nn.GroupNorm(8, base), nn.GELU(),
            nn.Conv2d(base, base, 3, 1, 1), nn.GroupNorm(8, base), nn.GELU(),
            nn.Conv2d(base, in_ch + 1, 1),
        )
        nn.init.zeros_(self.net[-1].weight[:in_ch])
        nn.init.zeros_(self.net[-1].bias[:in_ch])
        nn.init.zeros_(self.net[-1].weight[in_ch:])
        nn.init.constant_(self.net[-1].bias[in_ch:], -5.0)

    def forward(self, z, g_prev):
        out = self.net(torch.cat([z, g_prev], 1))
        delta = torch.tanh(out[:, :3])
        M = torch.sigmoid(out[:, 3:4])
        return delta, M


class RefreshGate(nn.Module):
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


class StreamingMirageNet(nn.Module):
    def __init__(self, tau=0.5, base=32, blocks=6, levels=3,
                 use_checkpoint=True, tile_size=64, active_ratio=0.25,
                 boost_cap=2.0, lp_base=64, lp_blocks=8,
                 coarse_base=24, coarse_blocks=2):
        super().__init__()
        self.core = MirageNet(
            base=base, num_blocks=blocks, levels=levels,
            use_checkpoint=use_checkpoint, tile_size=tile_size,
            active_ratio=active_ratio, boost_cap=boost_cap,
            lp_base=lp_base, lp_blocks=lp_blocks,
            coarse_base=coarse_base, coarse_blocks=coarse_blocks)
        self.gate = RefreshGate(in_ch=3)
        self.updater = DeltaUpdater(in_ch=3)
        self.tau = tau
        self.reset()

    def count_parameters(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def reset(self):
        self.g_prev = None
        self.frame_prev = None

    @torch.no_grad()
    def step(self, frame):
        B = frame.shape[0]
        z = (frame - self.frame_prev).abs() if self.frame_prev is not None else frame
        first = self.g_prev is None

        if first:
            r = torch.ones(B, 1, 1, 1, device=frame.device)
            refresh = True
        else:
            r = self.gate(z)
            refresh = bool((r > self.tau).any())

        if refresh or first:
            cleaned_hat = self.core(frame)
        else:
            cleaned_hat = None

        if first or refresh:
            g = cleaned_hat
        else:
            delta, M = self.updater(z, self.g_prev)
            g = self.g_prev + M * delta

        g = g.clamp(0.0, 1.0)

        self.g_prev = g
        self.frame_prev = frame
        return g, r
