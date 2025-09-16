"""Tests for gradient checking utilities."""

import numpy as np
import pytest

from foundry.core.tensor import Tensor
from foundry.nn.layers import Dense
from foundry.nn.models import Sequential
from foundry.utils.gradient_checking import (
    gradient_check,
    gradient_check_layer,
    gradient_check_model,
    gradient_check_operation,
    numerical_gradient,
    print_gradient_check_results,
)


def test_numerical_gradient():
    """Test numerical gradient computation."""

    def simple_function(x):
        return (x * x).sum()

    x = Tensor([2.0, 3.0], requires_grad=True)
    numerical_grad = numerical_gradient(simple_function, x)

    # Analytical gradient should be 2*x = [4.0, 6.0]
    expected = 2 * x.data
    assert np.allclose(numerical_grad, expected, rtol=1e-5)


def test_gradient_check():
    """Test gradient checking function."""

    def simple_function(x):
        return (x * x).sum()

    x = Tensor([2.0, 3.0], requires_grad=True)

    # Compute analytical gradient
    y = simple_function(x)
    y.backward()

    is_close, rel_err, abs_err = gradient_check(simple_function, x, x.grad)
    assert is_close
    assert rel_err < 1e-5
    assert abs_err < 1e-8


def test_gradient_check_layer():
    """Test gradient checking for a single Dense layer and print gradients."""
    layer = Dense(2, 1)
    x = Tensor(np.array([[1.0, 2.0], [3.0, 4.0]]))
    is_close, rel_errors, abs_errors = gradient_check_layer(layer, x, h=1e-5)
    if not is_close:
        print("Gradient check failed for Dense layer.")
        print("Relative errors:", rel_errors)
        print("Absolute errors:", abs_errors)
        for i, param in enumerate(layer.parameters()):
            print(
                f"Param {i} shape: {param.shape}, requires_grad: {param.requires_grad}"
            )
            print("Param data:", param.data)
            print("Param grad:", param.grad)
            # Print numerical gradient for comparison
            from foundry.utils.gradient_checking import numerical_gradient

            param_grad_before = param.grad.copy() if param.grad is not None else None

            def loss_func(p):
                orig_data = param.data.copy()
                param.data = p.data.copy()
                param.grad = None  # clear grad to avoid accumulation
                out = layer(x)
                loss = out.mean()
                param.data = orig_data
                return loss

            num_grad = numerical_gradient(loss_func, param)
            print("Numerical grad:", num_grad)
            if param_grad_before is not None:
                print("Diff:", param_grad_before - num_grad)
    assert is_close
    assert all(err < 1e-3 for err in rel_errors)
    assert all(err < 1e-3 for err in abs_errors)


def test_gradient_check_operation():
    """Test gradient checking for operations."""

    def square_op(x):
        return (x * x).sum()

    x = Tensor([2.0, 3.0], requires_grad=True)
    is_close, rel_err, abs_err = gradient_check_operation(square_op, x)

    assert is_close
    assert rel_err < 1e-5
    assert abs_err < 1e-8


def test_gradient_check_model():
    """Test gradient checking for a simple model using gradient_check_model."""
    model = Sequential(Dense(2, 4), Dense(4, 1))
    x = Tensor(np.array([[1.0, 2.0], [3.0, 4.0]]))
    is_close, rel_errors, abs_errors = gradient_check_model(model, x, h=1e-5)
    if not is_close:
        print("Gradient check failed for model.")
        print("Relative errors:", rel_errors)
        print("Absolute errors:", abs_errors)
        # Print parameter names for debugging
        for i, param in enumerate(model.parameters()):
            print(
                f"Param {i} shape: {param.shape}, requires_grad: {param.requires_grad}"
            )
            print("Param data:", param.data)
            print("Param grad:", param.grad)
    assert is_close
    assert all(err < 1e-5 for err in rel_errors)
    assert all(err < 1e-5 for err in abs_errors)


def test_print_gradient_check_results_all_pass(capsys):
    """Test print_gradient_check_results utility with all passing."""
    is_close = True
    rel_errors = [1e-6, 2e-6]
    abs_errors = [1e-7, 2e-7]
    param_names = ["weight", "bias"]
    print_gradient_check_results(is_close, rel_errors, abs_errors, param_names)
    captured = capsys.readouterr()
    assert "PASSED" in captured.out


def test_print_gradient_check_results_some_fail(capsys):
    """Test print_gradient_check_results utility with some failing."""
    is_close = False
    rel_errors = [1e-2, 1e-6]
    abs_errors = [1e-4, 1e-7]
    param_names = ["weight", "bias"]
    print_gradient_check_results(is_close, rel_errors, abs_errors, param_names)
    captured = capsys.readouterr()
    assert "FAILED" in captured.out


def test_gradient_check_layer_no_params():
    """Test gradient_check_layer with a layer that has no parameters."""

    class DummyLayer:
        def __call__(self, x):
            return x * 2

        def parameters(self):
            return []

    layer = DummyLayer()
    x = Tensor(np.array([1.0, 2.0]))
    is_close, rel_errors, abs_errors = gradient_check_layer(layer, x)
    assert is_close
    assert rel_errors == []
    assert abs_errors == []


def test_gradient_check_model_no_params():
    """Test gradient_check_model with a model that has no parameters."""

    class DummyModel:
        def __call__(self, x):
            return x * 2

        def parameters(self):
            return []

    model = DummyModel()
    x = Tensor(np.array([1.0, 2.0]))
    is_close, rel_errors, abs_errors = gradient_check_model(model, x)
    assert is_close
    assert rel_errors == []
    assert abs_errors == []


def test_edge_cases():
    """Test gradient checking edge cases."""

    # Test with zero gradients
    def zero_function(x):
        return x * 0

    x = Tensor([1.0, 2.0], requires_grad=True)
    y = zero_function(x)
    y.backward()

    is_close, rel_err, abs_err = gradient_check(zero_function, x, x.grad)
    assert is_close


def test_complex_function():
    """Test gradient checking with complex function."""

    def complex_function(x):
        return ((x**2) + (x * 2) + 1).sum()

    x = Tensor([1.0, 2.0], requires_grad=True)
    y = complex_function(x)
    y.backward()

    is_close, rel_err, abs_err = gradient_check(complex_function, x, x.grad)
    assert is_close
    assert rel_err < 1e-5


if __name__ == "__main__":
    pytest.main([__file__])
