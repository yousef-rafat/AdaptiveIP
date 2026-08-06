import torch
import torch.nn as nn

class DilatedResBlock(nn.Module):
    def __init__(self, ch, dilation=1, groups=8, dropout=0.1):
        super().__init__()
        g = max(1, next(d for d in range(min(groups, ch), 0, -1) if ch % d == 0))
        
        self.conv1 = nn.Conv2d(ch, ch, 3, padding=dilation, dilation=dilation, bias=False)
        self.norm1 = nn.GroupNorm(g, ch)
        self.act1 = nn.GELU()
        self.drop1 = nn.Dropout2d(dropout)
        
        self.conv2 = nn.Conv2d(ch, ch, 3, padding=1, dilation=1, bias=False)
        self.norm2 = nn.GroupNorm(g, ch)
        self.act2 = nn.GELU()
        self.drop2 = nn.Dropout2d(dropout)
        
    def forward(self, x):
        res = x
        x = self.conv1(x)
        x = self.norm1(x)
        x = self.act1(x)
        x = self.drop1(x)
        
        x = self.conv2(x)
        x = self.norm2(x)
        x = self.drop2(x)
        
        return self.act2(x + res)

class Stage1Net(nn.Module):
    """Lightweight network for global Cartesian context, outputs block probabilities."""
    def __init__(self, in_ch=3, base_ch=64, num_layers=6, grid_size=8, bottleneck_ch=16):
        super().__init__()
        self.grid_size = grid_size
        self.total_blocks = grid_size * grid_size
        
        self.stem = nn.Sequential(
            nn.Conv2d(in_ch, base_ch, 3, padding=1, bias=False),
            nn.GroupNorm(8, base_ch),
            nn.GELU()
        )

        dilations = [1, 2, 4, 8, 16, 1]
        layers = [DilatedResBlock(base_ch, dilation=dilations[i % len(dilations)]) for i in range(num_layers)]
        self.body = nn.Sequential(*layers)
        
        self.bottleneck = nn.Conv2d(base_ch, bottleneck_ch, kernel_size=1)
        self.downsample = nn.AdaptiveAvgPool2d((grid_size, grid_size))
        # 1x1 Conv acts as a dynamic, parameter-efficient linear head
        self.head = nn.Conv2d(bottleneck_ch, 1, kernel_size=1)

    def forward(self, x):
        x = self.stem(x)
        x = self.body(x)
        x = self.bottleneck(x)
        x = self.downsample(x)
        logits = self.head(x)
        return logits.view(x.size(0), self.total_blocks)

class Stage2Net(nn.Module):
    """Lightweight network for local Cartesian patch refinement."""
    def __init__(self, in_ch=1, base_ch=32):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, base_ch, 3, padding=1, bias=False),
            nn.GroupNorm(8, base_ch),
            nn.GELU(),
            DilatedResBlock(base_ch, dilation=1),
            DilatedResBlock(base_ch, dilation=1),
        )
        self.heatmap_head = nn.Conv2d(base_ch, 1, kernel_size=1)
        
        # takes trunk features and raw stats (go beyond GroupNorm) to predict depth
        self.trunk_pool = nn.AdaptiveAvgPool2d(1)
        self.depth_head = nn.Sequential(
            nn.Linear(base_ch + 2, 2)
        )

    def forward(self, x):
        feat = self.net(x)
        heatmap_logits = self.heatmap_head(feat)
        
        raw_stats = torch.stack([
            x.amax(dim=(-2, -1)),   # Raw max brightness of the patch
            x.mean(dim=(-2, -1))    # Raw average brightness of the patch
        ], dim=-1).squeeze(1)       # Shape: (BT*K, 2)
        
        pooled_feat = self.trunk_pool(feat).flatten(1)
        depth_input = torch.cat([pooled_feat, raw_stats], dim=-1)
        
        depth_logits, sigma_logit = self.depth_head(depth_input).split(1, dim=-1)
        return heatmap_logits, depth_logits, sigma_logit

class MirageNet(nn.Module):
    def __init__(self, in_ch=3, grid_size=8):
        super().__init__()
        # stage1 should be ~600k params, stage2 ~150k params, total ~750k params
        self.stage1 = Stage1Net(in_ch=in_ch, base_ch=64, num_layers=6, grid_size=grid_size)
        
        self.stage2 = Stage2Net(in_ch=1, base_ch=32)

        nn.init.zeros_(self.stage1.head.weight)
        nn.init.zeros_(self.stage1.head.bias)

    def count_parameters(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def forward(self, stage1_input, patches):
        """
        stage1_input: (B, 3, 16, 16)  <-- Cartesian downsampled FFT
        patches: (B*K, 1, patch_size, patch_size)
        """
        stage1_logits = self.stage1(stage1_input)
        stage2_logits = self.stage2(patches)
        
        return stage1_logits, stage2_logits
