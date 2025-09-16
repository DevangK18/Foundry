"""
myDNN - A Deep Neural Network Framework
=====================================

This framework provides implementations of neural network components including:
- Automatic differentiation (autograd)
- Neural network layers (Dense, BatchNorm1D, Dropout)
- Loss functions (MSE, Cross Entropy)
- Optimizers (SGD, Adam, RMSprop)
"""

from .core.autograd import Function
from .core.tensor import Tensor
from .nn import BatchNorm1D, CrossEntropyLoss, Dense, Dropout, MSELoss
from .optim import SGD, Adam, RMSprop

__version__ = "0.1.0"

__all__ = [
    "Tensor",
    "Function",
    "Dense",
    "BatchNorm1D",
    "Dropout",
    "MSELoss",
    "CrossEntropyLoss",
    "SGD",
    "Adam",
    "RMSprop",
]
