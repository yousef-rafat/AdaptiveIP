import torch
import torch.nn as nn

class ConvBlock(nn.Module):
    def __init__(self, in_ch, out_ch, stride=1, dilation=1, padding=1, groups=4):
        super().__init__()
        # Ensure group norm divisor matches channel size
        g = max(1, next(d for d in range(min(groups, out_ch), 0, -1) if out_ch % d == 0))
        self.block = nn.Sequential(
            # Dilated convolutions expand the receptive field without downsampling
            nn.Conv2d(in_ch, out_ch, 3, stride=stride, padding=padding, dilation=dilation, bias=False),
            nn.GroupNorm(g, out_ch),
            nn.GELU(),
        )

    def forward(self, x):
        return self.block(x)


class SpectralAttenuationNet(nn.Module):
    def __init__(self, in_ch=3, base_ch=16):
        super().__init__()
        
        self.conv1 = ConvBlock(in_ch, base_ch, dilation=1, padding=1)
        self.conv2 = ConvBlock(base_ch, base_ch, dilation=2, padding=2)
        self.conv3 = ConvBlock(base_ch, base_ch, dilation=4, padding=4)
        self.conv4 = ConvBlock(base_ch, base_ch, dilation=8, padding=8)
        self.conv5 = ConvBlock(base_ch, base_ch, dilation=16, padding=16)
        self.conv6 = ConvBlock(base_ch, base_ch, dilation=1, padding=1)
        
        self.out_conv = nn.Conv2d(base_ch, 2, kernel_size=3, padding=1)
        self.dropout = nn.Dropout2d(0.2)
        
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

        nn.init.constant_(self.out_conv.bias[0], 1.0) # real part
        nn.init.constant_(self.out_conv.bias[1], 0.0) # imaginary part
    
    def count_parameters(self):
        return sum(param.numel() for param in self.parameters())

    def forward(self, x):
        x = self.conv1(x)
        x = self.conv2(x)
        x = self.conv3(x)
        x = self.conv4(x)
        x = self.conv5(x)
        x = self.conv6(x)
        
        x = self.dropout(x)
        H = self.out_conv(x)
        return H
