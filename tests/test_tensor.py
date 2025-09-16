import numpy as np
import pytest

from foundry.core.tensor import Tensor


def test_tensor_creation():
    data = np.array([[1, 2], [3, 4]], dtype=np.float32)
    t = Tensor(data, requires_grad=True)
    assert t.requires_grad
    assert np.array_equal(t.data, data)
    assert t.grad is not None
    assert t.grad.shape == data.shape


def test_tensor_operations():
    a = Tensor([1, 2, 3], requires_grad=True)
    b = Tensor([4, 5, 6], requires_grad=True)

    # Test addition
    c = a + b
    assert np.array_equal(c.data, [5, 7, 9])

    # Test multiplication
    d = a * b
    assert np.array_equal(d.data, [4, 10, 18])

    # Test backward pass
    loss = d.sum()
    loss.backward()
    assert a.grad is not None
    assert b.grad is not None


def test_tensor_gradients():
    # Test more complex computation graph
    x = Tensor([2.0], requires_grad=True)
    y = x * x * 3  # 12x
    z = y.mean() + 2  # 12x/1 + 2
    z.backward()
    assert np.allclose(x.grad, [12.0])

    # Test multiple backward calls
    x = Tensor([1.0], requires_grad=True)
    y = x * 2
    y.backward()
    assert np.allclose(x.grad, [2.0])
    x.zero_grad()
    assert np.allclose(x.grad, [0.0])


def test_tensor_broadcasting():
    # Test broadcasting in operations
    a = Tensor([[1, 2], [3, 4]], requires_grad=True)
    b = Tensor([1, 2], requires_grad=True)
    c = a + b
    assert c.shape == (2, 2)
    c.sum().backward()
    assert b.grad.shape == (2,)
    assert np.array_equal(b.grad, [2, 2])  # Sum across broadcast dimension


def test_tensor_operations_without_grad():
    # Operations with requires_grad=False
    a = Tensor([1, 2, 3], requires_grad=False)
    b = Tensor([4, 5, 6], requires_grad=False)
    c = a + b
    assert not c.requires_grad
    assert c.grad is None


def test_tensor_detach():
    """Test tensor detach functionality."""
    x = Tensor([1.0, 2.0], requires_grad=True)
    y = x.detach()
    assert not y.requires_grad
    assert np.array_equal(x.data, y.data)
    assert y.grad is None


def test_tensor_properties():
    """Test tensor properties."""
    data = np.random.randn(2, 3, 4).astype(np.float32)
    x = Tensor(data)
    assert x.shape == (2, 3, 4)
    assert x.ndim == 3
    assert x.size == 24
    assert x.dtype == np.float32


def test_tensor_item():
    """Test tensor item method."""
    # Scalar tensor
    x = Tensor([5.0])
    assert x.item() == 5.0

    # Multi-element tensor should raise error
    y = Tensor([1.0, 2.0])
    with pytest.raises(ValueError):
        y.item()
