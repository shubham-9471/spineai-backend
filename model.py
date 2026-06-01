import torch
import torch.nn as nn

class ConvBlock3D(nn.Module):
    def __init__(self, i, o):
        super().__init__()
        self.b = nn.Sequential(
            nn.Conv3d(i, o, 3, padding=1, bias=False),
            nn.BatchNorm3d(o), nn.ReLU(),
            nn.Conv3d(o, o, 3, padding=1, bias=False),
            nn.BatchNorm3d(o), nn.ReLU()
        )
    def forward(self, x): return self.b(x)

class UNet3D(nn.Module):
    def __init__(self, c=32):
        super().__init__()
        self.pool = nn.MaxPool3d((1,2,2))
        self.e1 = ConvBlock3D(1, c)
        self.e2 = ConvBlock3D(c, c*2)
        self.e3 = ConvBlock3D(c*2, c*4)
        self.e4 = ConvBlock3D(c*4, c*8)
        self.bn = ConvBlock3D(c*8, c*16)
        self.up4 = nn.ConvTranspose3d(c*16, c*8, (1,2,2), (1,2,2))
        self.d4 = ConvBlock3D(c*16, c*8)
        self.up3 = nn.ConvTranspose3d(c*8, c*4, (1,2,2), (1,2,2))
        self.d3 = ConvBlock3D(c*8, c*4)
        self.up2 = nn.ConvTranspose3d(c*4, c*2, (1,2,2), (1,2,2))
        self.d2 = ConvBlock3D(c*4, c*2)
        self.up1 = nn.ConvTranspose3d(c*2, c, (1,2,2), (1,2,2))
        self.d1 = ConvBlock3D(c*2, c)
        self.head = nn.Conv3d(c, 1, 1)

    def forward(self, x):
        x1 = self.e1(x)
        x2 = self.e2(self.pool(x1))
        x3 = self.e3(self.pool(x2))
        x4 = self.e4(self.pool(x3))
        bn = self.bn(self.pool(x4))
        d4 = self.d4(torch.cat([self.up4(bn), x4], 1))
        d3 = self.d3(torch.cat([self.up3(d4), x3], 1))
        d2 = self.d2(torch.cat([self.up2(d3), x2], 1))
        d1 = self.d1(torch.cat([self.up1(d2), x1], 1))
        return self.head(d1)
