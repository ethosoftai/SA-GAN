import torch
import torch.nn as nn

class Discriminator(nn.Module):
    def __init__(self):
        super().__init__()
        
        def block(in_ch, out_ch, norm=True):
            layers = [nn.Conv2d(in_ch, out_ch, 4, stride=2, padding=1)]
            if norm:
                layers.append(nn.InstanceNorm2d(out_ch))
            layers.append(nn.LeakyReLU(0.2, True))
            return layers
            
        self.model = nn.Sequential(
            *block(2, 64, False), *block(64, 128),
            *block(128, 256), *block(256, 512),
            nn.Conv2d(512, 1, 3, 1, 1),
        )

    def forward(self, x, y):
        return self.model(torch.cat([x, y], 1))
