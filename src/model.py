import torch
import torch.nn as nn

class SpectralAttenuationNet(nn.Module):
    def __init__(self, in_ch=1):
        super().__init__()
        # assumes n_r=64, n_theta=64

        # Stage 1: 64×64 → 32×32 (Downsampled by stride=2 in Conv2)
        self.enc1 = nn.Sequential(
            nn.Conv2d(in_ch, 16, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(num_groups=4, num_channels=16),
            nn.GELU(),
            nn.Conv2d(16, 16, kernel_size=3, stride=2, padding=1, bias=False),
            nn.GroupNorm(num_groups=4, num_channels=16),
            nn.GELU(),
        )
        
        # Stage 2: 32×32 → 16×16 (Downsampled by stride=2 in Conv2)
        self.enc2 = nn.Sequential(
            nn.Conv2d(16, 32, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(num_groups=8, num_channels=32),
            nn.GELU(),
            nn.Conv2d(32, 32, kernel_size=3, stride=2, padding=1, bias=False),
            nn.GroupNorm(num_groups=8, num_channels=32),
            nn.GELU(),
        )
        
        # Bottleneck: 16×16
        self.bottleneck = nn.Sequential(
            nn.Conv2d(32, 32, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(num_groups=8, num_channels=32),
            nn.GELU(),
            nn.Conv2d(32, 32, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(num_groups=8, num_channels=32),
            nn.GELU(),
        )
        
        # Decoder Stage 1: 16×16 → 32×32
        self.up1 = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False)
        self.dec1 = nn.Sequential(
            nn.Conv2d(32, 16, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(num_groups=4, num_channels=16),
            nn.GELU(),
            nn.Conv2d(16, 16, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(num_groups=4, num_channels=16),
            nn.GELU(),
        )
        
        # Decoder Stage 2: 32×32 → 64×64
        self.up2 = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False)
        self.dec2 = nn.Sequential(
            nn.Conv2d(16, 8, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(num_groups=2, num_channels=8),
            nn.GELU(),
            # no normalization
            nn.Conv2d(8, 1, kernel_size=3, padding=1),  
            nn.Sigmoid(),
        )
        
        self._init_weights()
    
    def _init_weights(self):
        """Kaiming (He) initialization adapted for GroupNorm + GELU."""
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.GroupNorm):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
    
    def forward(self, x):
        e1 = self.enc1(x)
        e2 = self.enc2(e1)
        b = self.bottleneck(e2)
        
        d1 = self.up1(b)
        d1 = self.dec1(d1)
        
        d2 = self.up2(d1)
        H_raw = self.dec2(d2)

        H_sys = torch.shifts(H_raw, shifts=32, dims=2)
        H = 0.5 * (H_raw + H_sys)
        
        return H
