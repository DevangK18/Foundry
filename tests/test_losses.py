import numpy as np

from foundry.core.tensor import Tensor
from foundry.nn.losses import CrossEntropyLoss, MSELoss


def test_mse_forward():
    """Test MSE loss forward computation"""
    loss_fn = MSELoss()

    # Test basic case
    pred = Tensor(np.array([1.0, 2.0, 3.0]), requires_grad=True)
    target = Tensor(np.array([2.0, 2.0, 2.0]))
    loss = loss_fn(pred, target)
    expected = np.mean((pred.data - target.data) ** 2)
    assert np.allclose(loss.data, expected)

    # Test batched input
    pred = Tensor(np.array([[1.0, 2.0], [3.0, 4.0]]), requires_grad=True)
    target = Tensor(np.array([[1.5, 2.5], [3.5, 4.5]]))
    loss = loss_fn(pred, target)
    expected = np.mean((pred.data - target.data) ** 2)
    assert np.allclose(loss.data, expected)


def test_mse_backward():
    """Test MSE loss backward computation"""
    loss_fn = MSELoss()
    pred = Tensor(np.array([1.0, 2.0]), requires_grad=True)
    target = Tensor(np.array([2.0, 2.0]))
    loss = loss_fn(pred, target)
    loss.backward()

    # Gradient should be (pred - target) / n_elements * 2 (due to MSE derivative)
    expected_grad = 2 * (pred.data - target.data) / pred.data.size
    assert np.allclose(pred.grad, expected_grad, rtol=1e-5)


def test_cross_entropy_forward():
    """Test CrossEntropy loss forward computation"""
    loss_fn = CrossEntropyLoss()

    # Test 1D case
    logits = Tensor(np.array([[0.5, 1.5, 2.0]]), requires_grad=True)
    target = Tensor(np.array([2]))
    loss = loss_fn(logits, target)
    assert loss.data.ndim == 0  # Scalar output

    # Test batched input
    logits = Tensor(np.array([[1.0, 2.0], [3.0, 4.0]]), requires_grad=True)
    target = Tensor(np.array([0, 1]))
    loss = loss_fn(logits, target)
    assert loss.data.ndim == 0


def test_cross_entropy_backward():
    """Test CrossEntropy loss backward computation"""
    loss_fn = CrossEntropyLoss()
    logits = Tensor(np.array([[1.0, 2.0]]), requires_grad=True)
    target = Tensor(np.array([1]))
    loss = loss_fn(logits, target)
    loss.backward()

    # Gradient should exist and have correct shape
    assert logits.grad is not None
    assert logits.grad.shape == logits.data.shape


def test_loss_zero_cases():
    """Test loss functions with perfect predictions"""
    # MSE with perfect predictions
    loss_fn = MSELoss()
    pred = Tensor(np.array([1.0, 2.0]), requires_grad=True)
    target = Tensor(np.array([1.0, 2.0]))
    loss = loss_fn(pred, target)
    assert np.allclose(loss.data, 0.0)

    # Cross entropy with perfect predictions
    ce_loss_fn = CrossEntropyLoss()
    logits = Tensor(np.array([[10.0, -10.0], [-10.0, 10.0]]), requires_grad=True)
    target = Tensor(np.array([0, 1]))
    loss = ce_loss_fn(logits, target)
    assert loss.data > 0  # Should be small but non-zero due to numerical precision


def test_loss_edge_cases():
    """Test loss functions with edge cases"""
    # MSE with large values
    loss_fn = MSELoss()
    pred = Tensor(np.array([1000.0, -1000.0]), requires_grad=True)
    target = Tensor(np.array([0.0, 0.0]))
    loss = loss_fn(pred, target)
    assert not np.isnan(loss.data)

    # Cross entropy with extreme logits
    ce_loss_fn = CrossEntropyLoss()
    logits = Tensor(np.array([[1000.0, -1000.0]]), requires_grad=True)
    target = Tensor(np.array([0]))
    loss = ce_loss_fn(logits, target)
    assert not np.isnan(loss.data)


def test_loss_broadcasting():
    """Test loss functions with broadcasting"""
    # MSE with broadcasting
    loss_fn = MSELoss()
    pred = Tensor(np.array([[1.0], [2.0]]), requires_grad=True)
    target = Tensor(np.array([[1.0], [1.0]]))
    loss = loss_fn(pred, target)
    assert not np.isnan(loss.data)

    # Cross entropy with different batch sizes
    ce_loss_fn = CrossEntropyLoss()
    np.random.seed(42)  # For reproducible results
    logits = Tensor(np.random.randn(3, 4), requires_grad=True)
    target = Tensor(np.random.randint(0, 4, size=(3,)))
    loss = ce_loss_fn(logits, target)
    assert not np.isnan(loss.data)


def test_loss_numerical_stability():
    """Test numerical stability of loss functions"""
    # Test MSE with small differences
    loss_fn = MSELoss()
    pred = Tensor(np.array([1e-7, 1e-7]), requires_grad=True)
    target = Tensor(np.array([0.0, 0.0]))
    loss = loss_fn(pred, target)
    loss.backward()
    assert not np.any(np.isnan(pred.grad))

    # Test cross entropy with small probabilities
    ce_loss_fn = CrossEntropyLoss()
    logits = Tensor(np.array([[-1e3, 1e-7]]), requires_grad=True)
    target = Tensor(np.array([1]))
    loss = ce_loss_fn(logits, target)
    loss.backward()
    assert not np.any(np.isnan(logits.grad))


def test_loss_gradient_magnitude():
    """Test that loss gradients have reasonable magnitudes"""
    # MSE gradients
    loss_fn = MSELoss()
    pred = Tensor(np.array([1.0, 2.0]), requires_grad=True)
    target = Tensor(np.array([0.0, 0.0]))
    loss = loss_fn(pred, target)
    loss.backward()
    assert np.all(np.abs(pred.grad) < 10.0)

    # Cross entropy gradients
    ce_loss_fn = CrossEntropyLoss()
    logits = Tensor(np.array([[1.0, -1.0]]), requires_grad=True)
    target = Tensor(np.array([1]))
    loss = ce_loss_fn(logits, target)
    loss.backward()
    assert np.all(np.abs(logits.grad) < 10.0)
