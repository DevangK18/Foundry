"""
Gradient checking utilities for foundry.

This module provides utilities for verifying the correctness of gradient
computations through numerical differentiation.
"""

from typing import Callable, List, Tuple

import numpy as np

from foundry.core.tensor import Tensor


def numerical_gradient(
    func: Callable[[Tensor], Tensor], x: Tensor, h: float = 1e-5
) -> np.ndarray:
    """
    Compute numerical gradient using finite differences.

    Args:
        func: Function to compute gradient for.
        x: Input tensor.
        h: Step size for finite differences.

    Returns:
        Numerical gradient array.
    """
    grad = np.zeros_like(x.data)

    # Flatten for iteration
    x_shape = x.shape
    for idx in np.ndindex(x_shape):
        orig_val = x.data[idx]

        # Forward difference
        x_perturb = x.data.copy()
        x_perturb[idx] = orig_val + h
        fxh_tensor = func(Tensor(x_perturb))
        fxh = fxh_tensor.item() if fxh_tensor.data.size == 1 else fxh_tensor.data.sum()

        # Backward difference
        x_perturb[idx] = orig_val - h
        fxnh_tensor = func(Tensor(x_perturb))
        fxnh = (
            fxnh_tensor.item() if fxnh_tensor.data.size == 1 else fxnh_tensor.data.sum()
        )

        # Central difference
        grad[idx] = (fxh - fxnh) / (2 * h)

    return grad


def gradient_check(
    func: Callable[[Tensor], Tensor],
    x: Tensor,
    analytical_grad: np.ndarray,
    h: float = 1e-5,
    rtol: float = 1e-3,
    atol: float = 1e-5,
) -> Tuple[bool, float, float]:
    """
    Check if analytical gradient matches numerical gradient.

    Args:
        func: Function to check gradient for.
        x: Input tensor.
        analytical_grad: Analytically computed gradient.
        h: Step size for finite differences.
        rtol: Relative tolerance.
        atol: Absolute tolerance.

    Returns:
        Tuple of (is_close, relative_error, absolute_error).
    """
    # Compute numerical gradient
    numerical_grad = numerical_gradient(func, x, h)

    # Compute errors
    abs_diff = np.abs(analytical_grad - numerical_grad)
    absolute_error = abs_diff.max()
    denom = np.maximum(np.abs(analytical_grad), np.abs(numerical_grad))
    denom = np.where(denom == 0, 1, denom)  # avoid division by zero
    relative_error = (abs_diff / denom).max()

    # Check if gradients are close
    is_close = np.allclose(analytical_grad, numerical_grad, rtol=rtol, atol=atol)

    return is_close, relative_error, absolute_error


def gradient_check_layer(
    layer, x: Tensor, h: float = 1e-5, rtol: float = 1e-3, atol: float = 1e-5
) -> Tuple[bool, List[float], List[float]]:
    """
    Check gradients for a layer's parameters.

    Args:
        layer: Layer to check gradients for.
        x: Input tensor.
        h: Step size for finite differences.
        rtol: Relative tolerance.
        atol: Absolute tolerance.

    Returns:
        Tuple of (all_close, relative_errors, absolute_errors).
    """
    # Forward pass
    output = layer(x)
    loss = output.mean()

    # Backward pass
    loss.backward()

    # Get parameters
    params = layer.parameters()

    all_close = True
    relative_errors = []
    absolute_errors = []

    for param in params:
        if param.grad is None:
            continue

        # Create function that computes loss for this parameter
        def loss_func(p):
            # Temporarily replace parameter
            orig_data = param.data.copy()
            param.data = p.data
            output = layer(x)
            loss = output.mean()
            param.data = orig_data
            return loss

        # Check gradient
        is_close, rel_err, abs_err = gradient_check(
            loss_func, param, param.grad, h, rtol, atol
        )

        all_close = all_close and is_close
        relative_errors.append(rel_err)
        absolute_errors.append(abs_err)

    return all_close, relative_errors, absolute_errors


def gradient_check_model(
    model, x: Tensor, h: float = 1e-5, rtol: float = 1e-3, atol: float = 1e-5
) -> Tuple[bool, List[float], List[float]]:
    """
    Check gradients for a model's parameters.

    Args:
        model: Model to check gradients for.
        x: Input tensor.
        h: Step size for finite differences.
        rtol: Relative tolerance.
        atol: Absolute tolerance.

    Returns:
        Tuple of (all_close, relative_errors, absolute_errors).
    """
    # Forward pass
    output = model(x)
    loss = output.mean()

    # Backward pass
    loss.backward()

    # Get parameters
    params = model.parameters()

    all_close = True
    relative_errors = []
    absolute_errors = []

    for param in params:
        if param.grad is None:
            continue

        # Create function that computes loss for this parameter
        def loss_func(p):
            # Temporarily replace parameter
            orig_data = param.data.copy()
            param.data = p.data
            output = model(x)
            loss = output.mean()
            param.data = orig_data
            return loss

        # Check gradient
        is_close, rel_err, abs_err = gradient_check(
            loss_func, param, param.grad, h, rtol, atol
        )

        all_close = all_close and is_close
        relative_errors.append(rel_err)
        absolute_errors.append(abs_err)

    return all_close, relative_errors, absolute_errors


def gradient_check_operation(
    op_func: Callable[[Tensor], Tensor],
    x: Tensor,
    h: float = 1e-5,
    rtol: float = 1e-3,
    atol: float = 1e-5,
) -> Tuple[bool, float, float]:
    """
    Check gradients for a single operation.

    Args:
        op_func: Operation function to check.
        x: Input tensor.
        h: Step size for finite differences.
        rtol: Relative tolerance.
        atol: Absolute tolerance.

    Returns:
        Tuple of (is_close, relative_error, absolute_error).
    """
    # Forward pass
    output = op_func(x)
    loss = output.mean()

    # Backward pass
    loss.backward()

    # Check gradient
    is_close, rel_err, abs_err = gradient_check(op_func, x, x.grad, h, rtol, atol)

    return is_close, rel_err, abs_err


def print_gradient_check_results(
    is_close: bool,
    relative_errors: List[float],
    absolute_errors: List[float],
    param_names: List[str] = None,
    rtol: float = 5e-3,
    atol: float = 1e-5,
) -> None:
    """
    Print gradient check results in a formatted way.

    Args:
        is_close: Whether all gradients are close.
        relative_errors: List of relative errors.
        absolute_errors: List of absolute errors.
        param_names: Names of parameters (optional).
        rtol: Relative tolerance used for status reporting.
        atol: Absolute tolerance used for status reporting.
    """
    print("Gradient Check Results:")
    print(f"Overall: {'PASSED' if is_close else 'FAILED'}")
    print(f"{'=' * 50}")

    for i, (rel_err, abs_err) in enumerate(zip(relative_errors, absolute_errors)):
        param_name = param_names[i] if param_names else f"Parameter {i}"
        status = "PASSED" if rel_err < rtol and abs_err < atol else "FAILED"
        print(f"{param_name}: {status}")
        print(f"  Relative Error: {rel_err:.2e} (rtol={rtol:.1e})")
        print(f"  Absolute Error: {abs_err:.2e} (atol={atol:.1e})")
        print()
