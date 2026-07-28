import torch
import torch.nn as nn

class RefinementCNN(nn.Module):
    def __init__(self):
        super().__init__()
        # input is 1 channel (FFT magnitude), output is 2 channels (dx, dy)
        self.conv = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv2d(16, 2, kernel_size=3, padding=1) # outputs dx, dy
        )
        
    def forward(self, patches):
        # patches shape: (BT * K, 1, 7, 7)
        return self.conv(patches)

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

class SpectralAttenuationNet(nn.Module):
    def __init__(self, in_ch=3, base_ch=80, num_layers=9):
        super().__init__()
        
        self.stem = nn.Sequential(
            nn.Conv2d(in_ch, base_ch, 3, padding=1, bias=False),
            nn.GroupNorm(8, base_ch),
            nn.GELU()
        )
        
        dilations = [1, 2, 4, 8, 16, 1, 2, 4, 8]
        layers = []
        for i in range(num_layers):
            layers.append(DilatedResBlock(base_ch, dilation=dilations[i % len(dilations)]))
        self.body = nn.Sequential(*layers)
        
        self.out_conv = nn.Conv2d(base_ch, 2, kernel_size=3, padding=1)
        self.refine_cnn = RefinementCNN()

        self._init_weights()
    
    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.GroupNorm):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

        with torch.no_grad():
            nn.init.zeros_(self.out_conv.weight)
            self.out_conv.bias[0] = 0.0  
            self.out_conv.bias[1] = 0.0
    
    def count_parameters(self):
        return sum(param.numel() for param in self.parameters())

    def forward(self, x):
        x = self.stem(x)
        x = self.body(x)
        out = self.out_conv(x)
        return torch.sigmoid(out[:, 0:1]), out[:, 1:2]
