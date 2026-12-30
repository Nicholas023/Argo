"""Optional PyTorch adapters for the WishTrain CUDA optimizers."""
from .optim import NativeAdamW, PEM16

__all__ = ["PEM16", "NativeAdamW"]
__version__ = "0.1.0"
