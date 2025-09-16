"""
Model base class for foundry.

This module provides the base Model class that serves as the foundation for
building neural network models in Foundry.
"""

from typing import Dict, List, Optional, Tuple

import numpy as np

from ..core.tensor import Tensor
from .layers import Layer


class Model(Layer):
    """
    Base class for all neural network models.

    This class provides a common interface for all models and includes
    methods for training, evaluation, and parameter management.
    """

    def __init__(self) -> None:
        """Initialize the model."""
        super().__init__()
        self._modules: Dict[str, Layer] = {}
        self._compiled = False
        self._loss_fn = None
        self._optimizer = None
        self.training = False  # Initialize in eval mode by default

    def add_module(self, name: str, module: Layer) -> None:
        """
        Add a module to the model.

        Args:
            name: Name of the module.
            module: The module to add.
        """
        self._modules[name] = module

    def parameters(self) -> List[Tensor]:
        """
        Return a list of all trainable parameters in the model.

        Returns:
            List of tensors that require gradients.
        """
        params = []

        # Get parameters from modules
        for module in self._modules.values():
            params.extend(module.parameters())

        # Get parameters from the model itself
        for attr_name in dir(self):
            attr = getattr(self, attr_name)
            if isinstance(attr, Tensor) and attr.requires_grad:
                params.append(attr)

        return params

    def train(self) -> None:
        """Set the model to training mode."""
        super().train()
        for module in self._modules.values():
            module.train()

    def eval(self) -> None:
        """Set the model to evaluation mode."""
        super().eval()
        for module in self._modules.values():
            module.eval()

    def forward(self, *inputs: Tensor) -> Tensor:
        """
        Forward pass of the model.

        This method must be implemented by subclasses.

        Args:
            *inputs: Input tensors to the model.

        Returns:
            Output tensor of the model.
        """
        raise NotImplementedError("Subclasses must implement the forward method")

    def __call__(self, *inputs: Tensor) -> Tensor:
        """
        Make the model callable like a function.

        Args:
            *inputs: Input tensors to the model.

        Returns:
            Output tensor of the model.
        """
        return self.forward(*inputs)

    def save_state_dict(self) -> Dict[str, np.ndarray]:
        """
        Save the model's state dictionary.

        Returns:
            Dictionary containing the model's parameters.
        """
        state_dict = {}

        # Save parameters from modules
        for name, module in self._modules.items():
            # Expose parameter names by attribute inspection
            for attr_name in dir(module):
                attr = getattr(module, attr_name)
                if isinstance(attr, Tensor) and attr.requires_grad:
                    state_dict[f"{name}.{attr_name}"] = attr.data.copy()

        # Save parameters from the model itself
        for attr_name in dir(self):
            attr = getattr(self, attr_name)
            if isinstance(attr, Tensor) and attr.requires_grad:
                state_dict[attr_name] = attr.data.copy()

        return state_dict

    def load_state_dict(self, state_dict: Dict[str, np.ndarray]) -> None:
        """
        Load the model's state dictionary.

        Args:
            state_dict: Dictionary containing the model's parameters.
        """
        # Load parameters into modules
        for name, module in self._modules.items():
            for attr_name in dir(module):
                attr = getattr(module, attr_name)
                key = f"{name}.{attr_name}"
                if (
                    isinstance(attr, Tensor)
                    and attr.requires_grad
                    and key in state_dict
                ):
                    attr.data = state_dict[key].copy()

        # Load parameters into the model itself
        for attr_name in dir(self):
            attr = getattr(self, attr_name)
            if (
                isinstance(attr, Tensor)
                and attr.requires_grad
                and attr_name in state_dict
            ):
                attr.data = state_dict[attr_name].copy()

    # ----- Training utilities -----
    def compile(self, loss, optimizer) -> None:
        """
        Configure the model for training.

        Args:
            loss: Loss instance (callable on (pred, target) -> Tensor)
            optimizer: Optimizer instance initialized with model.parameters()
        """
        self._loss_fn = loss
        self._optimizer = optimizer
        self._compiled = True

    def fit(
        self,
        x: np.ndarray,
        y: np.ndarray,
        epochs: int = 1,
        batch_size: int = 32,
        shuffle: bool = True,
        validation_data: Optional[Tuple[np.ndarray, np.ndarray]] = None,
        verbose: int = 1,
    ) -> None:
        """
        Train the model using mini-batch gradient descent.

        Args:
            x: Training inputs as numpy array
            y: Training targets as numpy array
            epochs: Number of passes over the data
            batch_size: Mini-batch size
            shuffle: Shuffle data each epoch
            validation_data: Optional (x_val, y_val)
            verbose: Verbosity level
        """
        assert self._compiled, "Call compile(loss, optimizer) before fit()"
        num_samples = x.shape[0]
        indices = np.arange(num_samples)

        for epoch in range(1, epochs + 1):
            if shuffle:
                np.random.shuffle(indices)
            epoch_loss = 0.0
            num_batches = int(np.ceil(num_samples / batch_size))
            self.train()

            for b in range(num_batches):
                batch_idx = indices[b * batch_size : (b + 1) * batch_size]
                xb = Tensor(x[batch_idx], requires_grad=False)
                yb = Tensor(y[batch_idx], requires_grad=False)

                # Forward
                preds = self(xb)
                loss = self._loss_fn(preds, yb)
                epoch_loss += float(loss.data.mean())

                # Backward
                for p in self.parameters():
                    p.zero_grad()
                loss.backward()

                # Step
                self._optimizer.step()

            epoch_loss /= num_batches
            msg = f"Epoch {epoch}/{epochs} - loss: {epoch_loss:.4f}"

            # Validation
            if validation_data is not None:
                x_val, y_val = validation_data
                val_loss = self.evaluate(x_val, y_val, batch_size=batch_size)
                msg += f" - val_loss: {val_loss:.4f}"

            if verbose:
                print(msg)

    def evaluate(self, x: np.ndarray, y: np.ndarray, batch_size: int = 32) -> float:
        """
        Evaluate the model on data and return average loss.
        """
        assert self._compiled, "Call compile(loss, optimizer) before evaluate()"
        self.eval()
        num_samples = x.shape[0]
        num_batches = int(np.ceil(num_samples / batch_size))
        total = 0.0

        for b in range(num_batches):
            xb = Tensor(x[b * batch_size : (b + 1) * batch_size], requires_grad=False)
            yb = Tensor(y[b * batch_size : (b + 1) * batch_size], requires_grad=False)
            preds = self(xb)
            loss = self._loss_fn(preds, yb)
            total += float(loss.data.mean())

        return total / max(1, num_batches)

    def predict(self, x: np.ndarray, batch_size: int = 32) -> np.ndarray:
        """Run inference and return numpy predictions."""
        self.eval()
        num_samples = x.shape[0]
        num_batches = int(np.ceil(num_samples / batch_size))
        outputs: List[np.ndarray] = []
        for b in range(num_batches):
            xb = Tensor(x[b * batch_size : (b + 1) * batch_size], requires_grad=False)
            out = self(xb)
            outputs.append(out.data)
        return np.concatenate(outputs, axis=0)


class Sequential(Model):
    """
    Sequential model that applies layers in order.

    This is a simple model that applies a sequence of layers in order,
    similar to PyTorch's nn.Sequential.
    """

    def __init__(self, *layers: Layer):
        """
        Initialize the Sequential model.

        Args:
            *layers: Layers to add to the model in order.
        """
        super().__init__()
        for i, layer in enumerate(layers):
            self.add_module(f"layer_{i}", layer)

    def forward(self, x: Tensor) -> Tensor:
        """
        Forward pass through all layers in sequence.

        Args:
            x: Input tensor.

        Returns:
            Output tensor after passing through all layers.
        """
        for layer in self._modules.values():
            x = layer(x)
        return x


class MLP(Model):
    """
    Multi-Layer Perceptron model.

    A simple feedforward neural network with configurable layers.
    """

    def __init__(
        self,
        input_size: int,
        hidden_sizes: List[int],
        output_size: int,
        activation: str = "relu",
        dropout: float = 0.0,
    ):
        """
        Initialize the MLP model.

        Args:
            input_size: Number of input features.
            hidden_sizes: List of hidden layer sizes.
            output_size: Number of output features.
            activation: Activation function to use.
            dropout: Dropout probability.
        """
        super().__init__()

        # Build layers
        layers = []
        prev_size = input_size

        for i, hidden_size in enumerate(hidden_sizes):
            layers.append(Dense(prev_size, hidden_size, activation=activation))
            if dropout > 0:
                layers.append(Dropout(dropout))
            prev_size = hidden_size

        # Output layer
        layers.append(Dense(prev_size, output_size))

        # Add layers to model
        for i, layer in enumerate(layers):
            self.add_module(f"layer_{i}", layer)

    def forward(self, x: Tensor) -> Tensor:
        """
        Forward pass through the MLP.

        Args:
            x: Input tensor of shape (batch_size, input_size).

        Returns:
            Output tensor of shape (batch_size, output_size).
        """
        for layer in self._modules.values():
            x = layer(x)
        return x


# Import necessary classes for the models
from .layers import Dense, Dropout
