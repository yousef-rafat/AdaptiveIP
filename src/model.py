import torch
import torch.nn as nn

class ConvBlock(nn.Module):
    def __init__(self, in_ch, out_ch, stride=1, dilation=1, padding=1, groups=4, dropout=0.1, separable=False):
        super().__init__()
        
        # Determine GroupNorm division
        g = max(1, next(d for d in range(min(groups, out_ch), 0, -1) if out_ch % d == 0))
        
        if separable and in_ch > 3:
            # Depthwise Separable Convolution
            self.block = nn.Sequential(
                # depthwise
                nn.Conv2d(
                    in_ch, in_ch, 3, 
                    stride=stride, padding=padding, dilation=dilation, 
                    groups=in_ch, bias=False
                ),
                # pointwise
                nn.Conv2d(in_ch, out_ch, 1, bias=False),
                nn.GroupNorm(g, out_ch),
                nn.GELU(),
                nn.Dropout2d(dropout)
            )
        else:
            # Standard Convolution
            self.block = nn.Sequential(
                nn.Conv2d(
                    in_ch, out_ch, 3, 
                    stride=stride, padding=padding, dilation=dilation, 
                    bias=False
                ),
                nn.GroupNorm(g, out_ch),
                nn.GELU(),
                nn.Dropout2d(dropout)
            )

    def forward(self, x):
        return self.block(x)


class SpectralAttenuationNet(nn.Module):
    def __init__(self, in_ch=3, base_ch=128, separable=True):
        super().__init__()
        
        self.conv1 = ConvBlock(in_ch, base_ch, dilation=1, padding=1, separable=False)
        
        self.conv2 = ConvBlock(base_ch, base_ch, dilation=2, padding=2, separable=separable)
        self.conv3 = ConvBlock(base_ch, base_ch, dilation=4, padding=4, separable=separable)
        self.conv4 = ConvBlock(base_ch, base_ch, dilation=8, padding=8, separable=separable)
        self.conv5 = ConvBlock(base_ch, base_ch, dilation=16, padding=16, separable=separable)
        self.conv6 = ConvBlock(base_ch, base_ch, dilation=1, padding=1, separable=separable)

        self.out_conv = nn.Conv2d(base_ch, 3, kernel_size=3, padding=1)
        self.log_vars = nn.Parameter(torch.zeros(3))
        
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

        nn.init.constant_(self.out_conv.bias[0], 0.0) # log-mag part
        nn.init.constant_(self.out_conv.bias[1], 0.0) # sin part
        nn.init.constant_(self.out_conv.bias[2], 1.0) # cos part
    
    def count_parameters(self):
        return sum(param.numel() for param in self.parameters())

    def forward(self, x):
        x = self.conv1(x)
        x = self.conv2(x)
        x = self.conv3(x)
        x = self.conv4(x)
        x = self.conv5(x)
        x = self.conv6(x)
        
        H = self.out_conv(x)
        return H
