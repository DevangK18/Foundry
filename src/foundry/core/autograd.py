"""
Automatic differentiation engine for foundry.

This module implements the core autograd functionality using a tape-based system.
It provides the Function base class and specific operation implementations that
enable automatic differentiation using dynamic computational graphs.
"""

from abc import ABC, abstractmethod
from typing import Tuple

import numpy as np


def _reduce_gradient_to_shape(
    gradient: np.ndarray, target_shape: Tuple[int, ...]
) -> np.ndarray:
    """Reduce/broadcast-sum gradient to match target_shape."""
    if gradient is None:
        return None
    if tuple(gradient.shape) == tuple(target_shape):
        return gradient

    g_shape = gradient.shape
    ndim_diff = len(g_shape) - len(target_shape)
    if ndim_diff > 0:
        target_shape_aligned = (1,) * ndim_diff + tuple(target_shape)
    else:
        target_shape_aligned = tuple(target_shape)

    axes_to_sum = [
        axis
        for axis, (gs, ts) in enumerate(zip(g_shape, target_shape_aligned))
        if ts == 1 and gs != 1
    ]
    if axes_to_sum:
        gradient = gradient.sum(axis=tuple(axes_to_sum), keepdims=True)

    if ndim_diff > 0:
        gradient = np.squeeze(gradient, axis=tuple(range(ndim_diff)))

    return gradient


class Function(ABC):
    """
    Abstract base class for all differentiable operations.
    Functions now save their parent tensors and kwargs for the backward pass and only
    return local gradients.
    """

    def __call__(self, *args, **kwargs):
        # Import Tensor here to avoid circular import at module level

        self.parents = args
        self.saved_tensors = []  # For storing tensors/data needed in backward pass
        self.kwargs = kwargs  # Store kwargs for backward pass

        result = self.forward(*args, **kwargs)
        if hasattr(result, "requires_grad") and result.requires_grad:
            result.grad_fn = self
        return result

    @abstractmethod
    def forward(self, *args, **kwargs):
        raise NotImplementedError

    @abstractmethod
    def backward(self, gradient: np.ndarray):
        raise NotImplementedError


# --- Basic Math Operations ---


class Add(Function):
    def forward(self, a, b):
        from .tensor import Tensor

        requires_grad = a.requires_grad or b.requires_grad
        return Tensor(a.data + b.data, requires_grad=requires_grad, _children=(a, b))

    def backward(self, gradient: np.ndarray):
        a, b = self.parents
        grad_a = (
            _reduce_gradient_to_shape(gradient, a.shape) if a.requires_grad else None
        )
        grad_b = (
            _reduce_gradient_to_shape(gradient, b.shape) if b.requires_grad else None
        )
        return grad_a, grad_b


class Sub(Function):
    def forward(self, a, b):
        from .tensor import Tensor

        requires_grad = a.requires_grad or b.requires_grad
        return Tensor(a.data - b.data, requires_grad=requires_grad, _children=(a, b))

    def backward(self, gradient: np.ndarray):
        a, b = self.parents
        grad_a = (
            _reduce_gradient_to_shape(gradient, a.shape) if a.requires_grad else None
        )
        grad_b = (
            _reduce_gradient_to_shape(-gradient, b.shape) if b.requires_grad else None
        )
        return grad_a, grad_b


class Mul(Function):
    def forward(self, a, b):
        from .tensor import Tensor

        self.saved_tensors.extend([a, b])
        requires_grad = a.requires_grad or b.requires_grad
        return Tensor(a.data * b.data, requires_grad=requires_grad, _children=(a, b))

    def backward(self, gradient: np.ndarray):
        a, b = self.saved_tensors
        grad_a = (
            _reduce_gradient_to_shape(gradient * b.data, a.shape)
            if a.requires_grad
            else None
        )
        grad_b = (
            _reduce_gradient_to_shape(gradient * a.data, b.shape)
            if b.requires_grad
            else None
        )
        return grad_a, grad_b


class Div(Function):
    def forward(self, a, b):
        from .tensor import Tensor

        self.saved_tensors.extend([a, b])
        requires_grad = a.requires_grad or b.requires_grad
        return Tensor(a.data / b.data, requires_grad=requires_grad, _children=(a, b))

    def backward(self, gradient: np.ndarray):
        a, b = self.saved_tensors
        grad_a = (
            _reduce_gradient_to_shape(gradient / b.data, a.shape)
            if a.requires_grad
            else None
        )
        grad_b = (
            _reduce_gradient_to_shape(-gradient * a.data / (b.data**2), b.shape)
            if b.requires_grad
            else None
        )
        return grad_a, grad_b


class Pow(Function):
    def forward(self, a, b):
        from .tensor import Tensor

        self.saved_tensors.extend([a, b])
        requires_grad = a.requires_grad or b.requires_grad
        return Tensor(
            np.power(a.data, b.data), requires_grad=requires_grad, _children=(a, b)
        )

    def backward(self, gradient: np.ndarray):
        a, b = self.saved_tensors
        grad_a = (
            _reduce_gradient_to_shape(
                gradient * b.data * np.power(a.data, b.data - 1), a.shape
            )
            if a.requires_grad
            else None
        )
        grad_b = (
            _reduce_gradient_to_shape(
                gradient * np.power(a.data, b.data) * np.log(a.data), b.shape
            )
            if b.requires_grad
            else None
        )
        return grad_a, grad_b


class MatMul(Function):
    def forward(self, a, b):
        from .tensor import Tensor

        self.saved_tensors.extend([a, b])
        requires_grad = a.requires_grad or b.requires_grad
        return Tensor(
            np.matmul(a.data, b.data), requires_grad=requires_grad, _children=(a, b)
        )

    def backward(self, gradient: np.ndarray):
        a, b = self.saved_tensors
        grad_a = np.matmul(gradient, b.data.T) if a.requires_grad else None
        grad_b = np.matmul(a.data.T, gradient) if b.requires_grad else None
        return grad_a, grad_b


# --- Unary Operations ---


class Neg(Function):
    def forward(self, a):
        from .tensor import Tensor

        return Tensor(-a.data, requires_grad=a.requires_grad, _children=(a,))

    def backward(self, gradient: np.ndarray):
        return (-gradient,)


class Log(Function):
    def forward(self, a):
        from .tensor import Tensor

        self.saved_tensors.append(a)
        return Tensor(np.log(a.data), requires_grad=a.requires_grad, _children=(a,))

    def backward(self, gradient: np.ndarray):
        (a,) = self.saved_tensors
        return (gradient / a.data,)


class Exp(Function):
    def forward(self, a):
        from .tensor import Tensor

        out_data = np.exp(a.data)
        result = Tensor(out_data, requires_grad=a.requires_grad, _children=(a,))
        self.saved_tensors.append(result)
        return result

    def backward(self, gradient: np.ndarray):
        (output,) = self.saved_tensors
        return (gradient * output.data,)


# --- Activation Functions ---


class Softmax(Function):
    def forward(self, a, axis=-1):
        from .tensor import Tensor

        # Shift input for numerical stability
        shifted = a.data - np.max(a.data, axis=axis, keepdims=True)
        exp_x = np.exp(shifted)
        sum_exp_x = np.sum(exp_x, axis=axis, keepdims=True)
        out_data = exp_x / sum_exp_x
        result = Tensor(out_data, requires_grad=a.requires_grad, _children=(a,))
        self.saved_tensors.append((result, axis))
        return result

    def backward(self, gradient: np.ndarray):
        (output, axis) = self.saved_tensors[0]
        # Jacobian-vector product for softmax
        s = output.data
        grad_input = gradient - np.sum(gradient * s, axis=axis, keepdims=True)
        grad_input = grad_input * s
        return (grad_input,)


class ReLU(Function):
    def forward(self, a):
        from .tensor import Tensor

        self.saved_tensors.append(a)
        return Tensor(
            np.maximum(0, a.data), requires_grad=a.requires_grad, _children=(a,)
        )

    def backward(self, gradient: np.ndarray):
        (a,) = self.saved_tensors
        return ((gradient * (a.data > 0)),)


class Sigmoid(Function):
    def forward(self, a):
        from .tensor import Tensor

        out_data = 1 / (1 + np.exp(-np.clip(a.data, -88.0, 88.0)))
        result = Tensor(out_data, requires_grad=a.requires_grad, _children=(a,))
        self.saved_tensors.append(result)
        return result

    def backward(self, gradient: np.ndarray):
        (output,) = self.saved_tensors
        return ((gradient * output.data * (1 - output.data)),)


class Tanh(Function):
    def forward(self, a):
        from .tensor import Tensor

        out_data = np.tanh(a.data)
        result = Tensor(out_data, requires_grad=a.requires_grad, _children=(a,))
        self.saved_tensors.append(result)
        return result

    def backward(self, gradient: np.ndarray):
        (output,) = self.saved_tensors
        return ((gradient * (1 - output.data**2)),)


# --- Reduction Operations ---


class Sum(Function):
    def forward(self, a, **kwargs):
        from .tensor import Tensor

        self.input_shape = a.shape
        return Tensor(
            np.sum(a.data, **kwargs), requires_grad=a.requires_grad, _children=(a,)
        )

    def backward(self, gradient: np.ndarray):
        axis = self.kwargs.get("axis")
        keepdims = self.kwargs.get("keepdims", False)

        if not keepdims and axis is not None:
            gradient = np.expand_dims(gradient, axis=axis)

        return np.broadcast_to(gradient, self.input_shape)


class Mean(Function):
    def forward(self, a, **kwargs):
        from .tensor import Tensor

        self.input_shape = a.shape
        return Tensor(
            np.mean(a.data, **kwargs), requires_grad=a.requires_grad, _children=(a,)
        )

    def backward(self, gradient: np.ndarray):
        axis = self.kwargs.get("axis")
        keepdims = self.kwargs.get("keepdims", False)

        if axis is None:
            n = np.prod(self.input_shape)
        else:
            n = self.input_shape[axis]

        if not keepdims and axis is not None:
            grad_expanded = np.expand_dims(gradient, axis=axis)
        else:
            grad_expanded = gradient

        return np.broadcast_to(grad_expanded / n, self.input_shape)


class Max(Function):
    def forward(self, a, **kwargs):
        from .tensor import Tensor

        self.input_shape = a.shape
        axis = kwargs.get("axis")
        keepdims = kwargs.get("keepdims", False)

        if axis is None:
            self.max_indices = np.unravel_index(np.argmax(a.data), a.shape)
        else:
            self.max_indices = np.argmax(a.data, axis=axis)

        return Tensor(
            np.max(a.data, **kwargs), requires_grad=a.requires_grad, _children=(a,)
        )

    def backward(self, gradient: np.ndarray):
        axis = self.kwargs.get("axis")
        keepdims = self.kwargs.get("keepdims", False)

        grad_input = np.zeros(self.input_shape)

        if axis is None:
            grad_input[self.max_indices] = gradient
        else:
            if not keepdims:
                gradient = np.expand_dims(gradient, axis=axis)

            # Create indices for advanced indexing
            shape = list(self.input_shape)
            indices = np.ogrid[tuple(slice(0, s) for s in shape)]
            indices[axis] = self.max_indices
            grad_input[tuple(indices)] = gradient

        return (grad_input,)


class Sin(Function):
    def forward(self, a):
        from .tensor import Tensor

        self.saved_tensors = [a]
        result = np.sin(a.data)
        return Tensor(result, requires_grad=a.requires_grad, _children=(a,))

    def backward(self, gradient):
        a = self.saved_tensors[0]
        return (gradient * np.cos(a.data),)


# --- Complex Layer Operations ---


class BatchNorm1DFunction(Function):
    def forward(self, x, weight, bias, **kwargs):
        from .tensor import Tensor

        running_mean = kwargs["running_mean"]
        running_var = kwargs["running_var"]
        training = kwargs["training"]
        momentum = kwargs["momentum"]
        eps = kwargs["eps"]

        if training:
            batch_mean = x.data.mean(axis=0)
            batch_var = x.data.var(axis=0)

            self.saved_tensors.extend(
                [x, weight, Tensor(batch_mean), Tensor(batch_var)]
            )

            x_normalized_data = (x.data - batch_mean) / np.sqrt(batch_var + eps)
        else:
            x_normalized_data = (x.data - running_mean) / np.sqrt(running_var + eps)
            self.saved_tensors.extend(
                [x, weight, Tensor(running_mean), Tensor(running_var)]
            )

        out_data = x_normalized_data * weight.data + bias.data
        return Tensor(
            out_data,
            requires_grad=x.requires_grad or weight.requires_grad or bias.requires_grad,
            _children=(x, weight, bias),
        )

    def backward(self, gradient: np.ndarray):
        x, weight, mean, var = self.saved_tensors
        eps = self.kwargs["eps"]
        training = self.kwargs["training"]
        N = x.shape[0]

        # bias is the third argument to forward, so retrieve from self.parents
        bias = self.parents[2]

        x_normalized = (x.data - mean.data) / np.sqrt(var.data + eps)

        grad_weight = (
            (gradient * x_normalized).sum(axis=0) if weight.requires_grad else None
        )
        grad_bias = gradient.sum(axis=0) if bias.requires_grad else None

        grad_x = None
        if x.requires_grad:
            dx_normalized = gradient * weight.data
            inv_std = 1.0 / np.sqrt(var.data + eps)

            if training:
                dvar = np.sum(
                    dx_normalized * (x.data - mean.data) * (-0.5) * (inv_std**3), axis=0
                )
                dmean = (
                    np.sum(dx_normalized * (-inv_std), axis=0)
                    + dvar * np.sum(-2 * (x.data - mean.data), axis=0) / N
                )
                grad_x = (
                    dx_normalized * inv_std
                    + (dvar * 2 * (x.data - mean.data) / N)
                    + (dmean / N)
                )
            else:  # Eval mode
                grad_x = dx_normalized * inv_std

        return grad_x, grad_weight, grad_bias
