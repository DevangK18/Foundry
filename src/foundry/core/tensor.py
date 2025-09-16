"""
Core Tensor class with automatic differentiation support.

This module implements the fundamental Tensor data structure that serves as the
backbone of the foundry framework. The Tensor class integrates seamlessly with
the autograd engine to enable automatic differentiation through dynamic
computational graphs.
"""

from typing import Any, List, Optional, Tuple, Union

import numpy as np


class Tensor:
    """
    A multi-dimensional array with automatic differentiation capabilities.
    """

    def __init__(
        self,
        data: Union[np.ndarray, list, tuple, float, int],
        requires_grad: bool = False,
        _children: Tuple["Tensor", ...] = (),
    ) -> None:
        # Convert input data to NumPy array
        if isinstance(data, (list, tuple)):
            self.data = np.array(data, dtype=np.float32)
        elif isinstance(data, (int, float, np.floating, np.integer, np.generic)):
            self.data = np.array(data, dtype=np.float32)
        elif isinstance(data, np.ndarray):
            self.data = data.astype(np.float32)
        else:
            raise TypeError(f"Unsupported data type: {type(data)}")

        # Autograd attributes
        self.grad: Optional[np.ndarray] = None
        self.requires_grad = requires_grad
        self.grad_fn: Optional[Any] = None
        self._children = _children

        # Initialize gradient if requires_grad is True
        if self.requires_grad:
            self.grad = np.zeros_like(self.data, dtype=np.float32)

    # --- Properties ---
    @property
    def shape(self) -> Tuple[int, ...]:
        return self.data.shape

    @property
    def dtype(self) -> np.dtype:
        return self.data.dtype

    @property
    def ndim(self) -> int:
        return self.data.ndim

    @property
    def size(self) -> int:
        return self.data.size

    @property
    def T(self):
        if self.ndim != 2:
            raise ValueError("Transpose .T only supported for 2D tensors.")
        return self.transpose(1, 0)

    # --- Autograd Core ---
    def backward(self, gradient: Optional[np.ndarray] = None) -> None:
        if not self.requires_grad:
            return

        topo = self._build_topo()

        # Initialize all gradients to zero
        for tensor in topo:
            if tensor.requires_grad:
                tensor.grad = np.zeros_like(tensor.data, dtype=np.float32)

        # Seed the gradient for the final output tensor
        if gradient is None:
            self.grad = np.ones_like(self.data)
        else:
            self.grad = gradient.copy()

        # Perform backpropagation
        for tensor in reversed(topo):
            if tensor.grad_fn:
                child_grads = tensor.grad_fn.backward(tensor.grad)
                if not isinstance(child_grads, tuple):
                    child_grads = (child_grads,)

                for child, grad in zip(tensor._children, child_grads):
                    if child.requires_grad and grad is not None:
                        child.grad += grad

    def _build_topo(self) -> List["Tensor"]:
        visited = set()
        topo = []

        def _build_topo_rec(tensor: "Tensor") -> None:
            tensor_id = id(tensor)
            if tensor_id not in visited:
                visited.add(tensor_id)
                for child in tensor._children:
                    _build_topo_rec(child)
                topo.append(tensor)

        _build_topo_rec(self)
        return topo

    def zero_grad(self) -> None:
        if self.grad is not None:
            self.grad.fill(0.0)

    # --- Dunder Methods (Operator Overloading) ---
    def __repr__(self) -> str:
        return f"Tensor({self.data}, requires_grad={self.requires_grad})"

    def __add__(self, other: Union["Tensor", float, int]) -> "Tensor":
        from . import autograd

        if not isinstance(other, Tensor):
            other = Tensor(other)
        return autograd.Add()(self, other)

    def __radd__(self, other: Union[float, int]) -> "Tensor":
        return self.__add__(other)

    def __sub__(self, other: Union["Tensor", float, int]) -> "Tensor":
        from . import autograd

        if not isinstance(other, Tensor):
            other = Tensor(other)
        return autograd.Sub()(self, other)

    def __rsub__(self, other: Union[float, int]) -> "Tensor":

        return Tensor(other) - self

    def __mul__(self, other: Union["Tensor", float, int]) -> "Tensor":
        from . import autograd

        if not isinstance(other, Tensor):
            other = Tensor(other)
        return autograd.Mul()(self, other)

    def __rmul__(self, other: Union[float, int]) -> "Tensor":
        return self.__mul__(other)

    def __truediv__(self, other: Union["Tensor", float, int]) -> "Tensor":
        from . import autograd

        if not isinstance(other, Tensor):
            other = Tensor(other)
        return autograd.Div()(self, other)

    def __rtruediv__(self, other: Union[float, int]) -> "Tensor":

        return Tensor(other) / self

    def __pow__(self, other: Union["Tensor", float, int]) -> "Tensor":
        from . import autograd

        if not isinstance(other, Tensor):
            other = Tensor(other)
        return autograd.Pow()(self, other)

    def __matmul__(self, other: "Tensor") -> "Tensor":
        from . import autograd

        return autograd.MatMul()(self, other)

    def __neg__(self) -> "Tensor":
        from . import autograd

        return autograd.Neg()(self)

    # --- Tensor Operations ---
    def sum(self, axis: Optional[int] = None, keepdims: bool = False) -> "Tensor":
        from . import autograd

        return autograd.Sum()(self, axis=axis, keepdims=keepdims)

    def mean(self, axis: Optional[int] = None, keepdims: bool = False) -> "Tensor":
        from . import autograd

        return autograd.Mean()(self, axis=axis, keepdims=keepdims)

    def transpose(self, *axes: int) -> "Tensor":
        from . import autograd

        class TransposeFunction(autograd.Function):
            def forward(self, x):
                self.axes = axes
                return Tensor(
                    x.data.transpose(*axes),
                    requires_grad=x.requires_grad,
                    _children=(x,) if x.requires_grad else (),
                )

            def backward(self, gradient):
                return (gradient.transpose(*np.argsort(self.axes)),)

        if self.requires_grad:
            return TransposeFunction()(self)
        else:
            return Tensor(self.data.transpose(*axes), requires_grad=False)

    # --- Activation Functions ---
    def relu(self) -> "Tensor":
        from . import autograd

        return autograd.ReLU()(self)

    def sigmoid(self) -> "Tensor":
        from . import autograd

        return autograd.Sigmoid()(self)

    def tanh(self) -> "Tensor":
        from . import autograd

        return autograd.Tanh()(self)

    def sin(self) -> "Tensor":
        from . import autograd

        return autograd.Sin()(self)

    def exp(self) -> "Tensor":
        from . import autograd

        return autograd.Exp()(self)

    def log(self) -> "Tensor":
        from . import autograd

        return autograd.Log()(self)

    def max(self, axis: Optional[int] = None, keepdims: bool = False) -> "Tensor":
        from . import autograd

        return autograd.Max()(self, axis=axis, keepdims=keepdims)

    def softmax(self, axis: int = -1) -> "Tensor":
        from . import autograd

        return autograd.Softmax()(self, axis=axis)

    def detach(self) -> "Tensor":
        """Create a new tensor that doesn't require gradients."""
        return Tensor(self.data.copy(), requires_grad=False)

    # --- Utility Methods ---
    def item(self) -> Union[float, int]:
        if self.data.size != 1:
            raise ValueError(
                "Can only convert a tensor with a single element to a Python scalar"
            )
        # Handle both 0-dim array (scalar) and 1-element array
        if self.data.ndim > 0:
            return float(self.data.flat[0])
        return float(self.data.item())
