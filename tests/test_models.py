"""Tests for model implementations."""

import numpy as np
import pytest

from foundry.core.tensor import Tensor
from foundry.nn.layers import Dense
from foundry.nn.losses import MSELoss
from foundry.nn.models import MLP, Model, Sequential
from foundry.optim.optimizers import SGD


class SimpleModel(Model):
    """Simple test model."""

    def __init__(self):
        super().__init__()
        self.linear = Dense(2, 1)
        self.add_module("linear", self.linear)

    def forward(self, x: Tensor) -> Tensor:
        return self.linear(x)


def test_model_basic():
    """Test basic model functionality."""
    model = SimpleModel()
    x = Tensor(np.array([[1.0, 2.0], [3.0, 4.0]]))
    y = model(x)
    assert y.shape == (2, 1)


def test_model_parameters():
    """Test model parameter management."""
    model = SimpleModel()
    params = model.parameters()
    assert len(params) == 2  # weight and bias
    assert all(p.requires_grad for p in params)


def test_model_train_eval():
    """Test model train/eval modes."""
    model = SimpleModel()
    assert not model.training  # Models start in eval mode by default
    model.train()
    assert model.training
    assert model._modules["linear"].training
    model.eval()
    assert not model.training
    assert not model._modules["linear"].training


def test_sequential_model():
    """Test Sequential model."""
    model = Sequential(Dense(2, 4), Dense(4, 1))
    x = Tensor(np.array([[1.0, 2.0], [3.0, 4.0]]))
    y = model(x)
    assert y.shape == (2, 1)


def test_mlp_model():
    """Test MLP model."""
    model = MLP(input_size=2, hidden_sizes=[4, 4], output_size=1)
    x = Tensor(np.array([[1.0, 2.0], [3.0, 4.0]]))
    y = model(x)
    assert y.shape == (2, 1)


def test_model_compile_fit():
    """Test model compilation and training."""
    # Create synthetic data
    np.random.seed(42)  # For reproducible results
    X = np.random.randn(100, 2).astype(np.float32)
    y = np.sum(X, axis=1, keepdims=True).astype(np.float32)

    # Create and compile model
    model = SimpleModel()
    loss_fn = MSELoss()
    optimizer = SGD(model.parameters(), lr=0.01)
    model.compile(loss=loss_fn, optimizer=optimizer)

    # Initial loss
    initial_loss = model.evaluate(X, y)

    # Train
    model.fit(X, y, epochs=5, batch_size=32, verbose=0)

    # Final loss should be less than initial
    final_loss = model.evaluate(X, y)
    assert final_loss < initial_loss


def test_model_save_load():
    """Test model state saving and loading."""
    model = SimpleModel()

    # Get initial parameters
    initial_params = model.save_state_dict()

    # Modify parameters
    for p in model.parameters():
        p.data += 1.0

    # Save modified state
    modified_params = model.save_state_dict()

    # Verify parameters changed
    for key in initial_params:
        assert not np.array_equal(initial_params[key], modified_params[key])

    # Load initial state
    model.load_state_dict(initial_params)

    # Verify parameters restored
    loaded_params = model.save_state_dict()
    for key in initial_params:
        assert np.array_equal(initial_params[key], loaded_params[key])


def test_model_predict():
    """Test model prediction."""
    model = SimpleModel()
    np.random.seed(42)  # For reproducible results
    X = np.random.randn(10, 2).astype(np.float32)

    # Test prediction shape
    predictions = model.predict(X)
    assert predictions.shape == (10, 1)

    # Test batch prediction
    predictions_batched = model.predict(X, batch_size=3)
    assert np.array_equal(predictions, predictions_batched)


def test_model_validation():
    """Test model validation during training."""
    # Create synthetic data
    np.random.seed(42)  # For reproducible results
    X = np.random.randn(100, 2).astype(np.float32)
    y = np.sum(X, axis=1, keepdims=True).astype(np.float32)
    X_val = np.random.randn(20, 2).astype(np.float32)
    y_val = np.sum(X_val, axis=1, keepdims=True).astype(np.float32)

    # Create and compile model
    model = SimpleModel()
    loss_fn = MSELoss()
    optimizer = SGD(model.parameters(), lr=0.01)
    model.compile(loss=loss_fn, optimizer=optimizer)

    # Train with validation
    model.fit(X, y, epochs=2, batch_size=32, validation_data=(X_val, y_val), verbose=0)

    # Ensure validation works
    val_loss = model.evaluate(X_val, y_val)
    assert isinstance(val_loss, float)


if __name__ == "__main__":
    pytest.main([__file__])
