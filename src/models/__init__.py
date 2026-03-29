from .blocks import ResidualBlock
from .generator import Generator
from .discriminator import Discriminator
from .losses import SlopeLoss

__all__ = ['ResidualBlock', 'Generator', 'Discriminator', 'SlopeLoss']
