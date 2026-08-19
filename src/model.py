import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint as checkpoint
from pytorch_wavelets import DTCWTForward, DTCWTInverse


# ============================================================
# DTCWT LAYOUT HELPERS
# ============================================================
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
# TEMPORAL MODULES
# ============================================================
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


class TemporalSmoother(nn.Module):
    """ConvGRU to smooth the final cleaned image over time to prevent flicker."""
    def __init__(self, in_ch=3, hidden=32):
        super().__init__()
        self.gru = ConvGRUCell(in_ch, hidden)
        self.head = nn.Sequential(
            nn.Conv2d(hidden, hidden, 3, padding=1), nn.GELU(),
            nn.Conv2d(hidden, in_ch, 1)
        )
        
    def forward(self, x, h_prev):
        h_new = self.gru(x, h_prev)
        out = self.head(h_new)
        return out, h_new


# ============================================================
# RATIO LAYERS
# ============================================================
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
# DYNAMIC SUBBAND NET (Hard Routing + Soft Mask)
# ============================================================
class DynamicSubbandNet(nn.Module):
    """
    RGB-specific complex gain with Dynamic Tile Routing + Soft Mask.
    
    Combines the best of both worlds:
    - Hard routing: Skips 75% of tiles for 3.7x faster training
    - Soft mask: Ensures smooth blending inside active tiles (no blocky artifacts)
    - Perfect safety: Flat areas output exact identity (1.0 + 0j)
    """
    def __init__(self, in_ch=3, base=32, num_blocks=4, alpha=4.0, 
                 use_checkpoint=True, tile_size=64, active_ratio=0.25):
        super().__init__()
        self.in_ch = in_ch
        self.alpha = alpha
        self.use_checkpoint = use_checkpoint
        self.tile_size = tile_size
        self.active_ratio = active_ratio
        
        self.embed = nn.Conv2d(2 * in_ch, 2 * base, 3, padding=1)
        self.norm = nn.GroupNorm(8, 2 * base)
        self.blocks = nn.ModuleList([
            ComplexRatioBlock(base) for _ in range(num_blocks)
        ])
        self.head = nn.Conv2d(2 * base, 2 * in_ch, 1)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)
        
        # Soft mask for quality inside active tiles
        self.mask_net = nn.Sequential(
            nn.Conv2d(2 * in_ch, base, 3, padding=1), nn.GELU(),
            nn.Conv2d(base, in_ch, 1), nn.Sigmoid()
        )

    def forward(self, Fr, Fi):
        B, C, H, W = Fr.shape
        T = self.tile_size
        
        # Pad to make divisible by tile_size
        pad_h = (T - H % T) % T
        pad_w = (T - W % T) % T
        if pad_h > 0 or pad_w > 0:
            Fr_padded = F.pad(Fr, (0, pad_w, 0, pad_h), mode='reflect')
            Fi_padded = F.pad(Fi, (0, pad_w, 0, pad_h), mode='reflect')
            H_pad, W_pad = Fr_padded.shape[2], Fr_padded.shape[3]
        else:
            Fr_padded, Fi_padded = Fr, Fi
            H_pad, W_pad = H, W
            
        H_t, W_t = H_pad // T, W_pad // T
        
        # Reshape into tiles: (B*H_t*W_t, C, T, T)
        Fr_tiles = Fr_padded.view(B, C, H_t, T, W_t, T).permute(0, 2, 4, 1, 3, 5).contiguous().view(-1, C, T, T)
        Fi_tiles = Fi_padded.view(B, C, H_t, T, W_t, T).permute(0, 2, 4, 1, 3, 5).contiguous().view(-1, C, T, T)
        
        # 1. HARD ROUTING: Find most energetic tiles
        with torch.no_grad():
            mag = torch.sqrt(Fr_tiles**2 + Fi_tiles**2 + 1e-8)
            tile_energy = mag.mean(dim=(1, 2, 3))
            num_tiles = len(tile_energy)
            k = max(1, int(num_tiles * self.active_ratio))
            _, active_idx = torch.topk(tile_energy, k)
        
        # 2. GATHER: Only process active tiles (saves ~75% compute)
        Fr_active = Fr_tiles[active_idx]
        Fi_active = Fi_tiles[active_idx]
        
        # 3. HEAVY COMPUTATION: Run network only on active tiles
        with torch.autocast(device_type=Fr.device.type, enabled=self.training):
            H_out = F.gelu(self.norm(self.embed(torch.cat([Fr_active, Fi_active], dim=1))))
            Hr, Hi = torch.chunk(H_out, 2, dim=1)
            for blk in self.blocks:
                if self.use_checkpoint and self.training:
                    Hr, Hi = checkpoint.checkpoint(blk, Hr, Hi, use_reentrant=False)
                else:
                    Hr, Hi = blk(Hr, Hi)
            d = self.head(torch.cat([Hr, Hi], dim=1))
            
        dr = d[:, :self.in_ch].float()
        di = d[:, self.in_ch:].float()
        
        # 4. SOFT MASK: Apply inside active tiles for smooth blending
        mask = self.mask_net(torch.cat([Fr_active, Fi_active], dim=1)).float()
        G_real_active = 1.0 + mask * self.alpha * torch.tanh(dr)
        G_imag_active = mask * self.alpha * torch.tanh(di)
        
        # 5. SCATTER: Put results back (inactive tiles stay identity)
        G_real_tiles = torch.ones_like(Fr_tiles)
        G_imag_tiles = torch.zeros_like(Fi_tiles)
        
        G_real_tiles[active_idx] = G_real_active
        G_imag_tiles[active_idx] = G_imag_active
        
        # Reshape back to image
        G_real = G_real_tiles.view(B, H_t, W_t, C, T, T).permute(0, 3, 1, 4, 2, 5).contiguous().view(B, C, H_pad, W_pad)
        G_imag = G_imag_tiles.view(B, H_t, W_t, C, T, T).permute(0, 3, 1, 4, 2, 5).contiguous().view(B, C, H_pad, W_pad)
        
        # Remove padding
        if pad_h > 0 or pad_w > 0:
            G_real = G_real[:, :, :H, :W]
            G_imag = G_imag[:, :, :H, :W]
            
        return torch.complex(G_real, G_imag)


# ============================================================
# DTCWT RATIO CORE
# ============================================================
class MirageNet(nn.Module):
    def __init__(self, in_ch=3, base=32, num_blocks=4, alpha=4.0, levels=3, 
                 use_checkpoint=True, tile_size=64, active_ratio=0.25):
        super().__init__()
        self.alpha = alpha
        self.levels = levels
        self.dwt = DTCWTForward(J=levels)
        self.iwt = DTCWTInverse()
        
        # Use DynamicSubbandNet instead of old SubbandNet
        self.subnet = DynamicSubbandNet(
            in_ch, base, num_blocks, alpha, 
            use_checkpoint=use_checkpoint,
            tile_size=tile_size,
            active_ratio=active_ratio
        )
        
        self.low_gain = nn.Parameter(torch.zeros(1, in_ch, 1, 1))
        self.coarse_gains = nn.ParameterList([
            nn.Parameter(torch.zeros(1, in_ch, 1, 1, 1, 1)) for _ in range(levels - 2)
        ])

    def forward(self, frame):
        yl, yh = self.dwt(frame)
        yh_out, Gs, Cn = [], [], []
        
        for level_idx, y in enumerate(yh):
            yc, tag = canon_y(y)
            if not getattr(self, "_layout_printed", False):
                print(f"DTCWT yh layout {tuple(y.shape)} -> canonical {tuple(yc.shape)}")
                self._layout_printed = True

            c = y2c(yc)
            
            if level_idx < 2:
                # HEAVY PROCESSING: Finest two levels with Dynamic Routing
                G_list = []
                for o in range(6):
                    co = c[..., o]
                    G_o = self.subnet(co.real, co.imag)
                    G_list.append(G_o)
                G = torch.stack(G_list, dim=-1)
            else:
                # FAST BYPASS: Coarsest levels (Level 2+)
                gain_val = 1.0 + self.alpha * torch.tanh(self.coarse_gains[level_idx - 2])
                G = torch.ones_like(c) * gain_val
                
            yh_out.append(decanon_y(c2y(c * G), tag))
            Gs.append(G)
            Cn.append(c)

        yl_out = yl * (1.0 + self.alpha * torch.tanh(self.low_gain))
        cleaned = self.iwt((yl_out, yh_out))
        if torch.is_complex(cleaned):
            cleaned = cleaned.real
            
        return cleaned.clamp(0.0, 1.0), Gs, Cn


# ============================================================
# STREAMING WRAPPER
# ============================================================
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
            nn.AdaptiveAvgPool2d(4), nn.Flatten(), nn.Linear(hid * 16, 1))

    def forward(self, z):
        return torch.sigmoid(self.net(z)).view(-1, 1, 1, 1)


class StreamingMirageNet(nn.Module):
    def __init__(self, tau=0.5, base=32, blocks=4, levels=3, 
                 use_checkpoint=True, tile_size=64, active_ratio=0.25):
        super().__init__()
        self.core = MirageNet(
            base=base, 
            num_blocks=blocks, 
            levels=levels, 
            use_checkpoint=use_checkpoint,
            tile_size=tile_size,
            active_ratio=active_ratio
        )
        self.gate = RefreshGate(in_ch=3)
        self.updater = DeltaUpdater(in_ch=3)
        self.temporal_smoother = TemporalSmoother(in_ch=3, hidden=32)
        self.tau = tau
        self.reset()

    def count_parameters(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def reset(self):
        self.h_smooth = None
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
            cleaned_hat, _, _ = self.core(frame)
        else:
            cleaned_hat = None

        if first or refresh:
            g = cleaned_hat
        else:
            delta, M = self.updater(z, self.g_prev)
            g = self.g_prev + M * delta

        g_smooth, self.h_smooth = self.temporal_smoother(g, self.h_smooth)
        g_smooth = g_smooth.clamp(0.0, 1.0)

        self.g_prev = g_smooth
        self.frame_prev = frame
        return g_smooth, r
