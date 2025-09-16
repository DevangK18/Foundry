"""Neural network layers implementation."""

from abc import ABC, abstractmethod
from typing import List, Optional

import numpy as np

from ..core.tensor import Tensor
from .validation import (
    validate_batchnorm_input,
    validate_dense_input,
    validate_dim_size,
    validate_dropout_input,
    validate_probability,
)


class Layer(ABC):
    """Abstract base class for all neural network layers."""

    def __init__(self) -> None:
        """Initialize the layer."""
        self.training = True

    @abstractmethod
    def forward(self, *inputs: Tensor) -> Tensor:
        """Perform the forward pass."""
        pass

    def __call__(self, *inputs: Tensor) -> Tensor:
        """Make layer callable."""
        return self.forward(*inputs)

    def parameters(self) -> List[Tensor]:
        """Return list of trainable parameters."""
        params = []
        for attr_name in dir(self):
            attr = getattr(self, attr_name)
            if isinstance(attr, Tensor) and attr.requires_grad:
                params.append(attr)
        return params

    def train(self) -> None:
        """Set training mode."""
        self.training = True

    def eval(self) -> None:
        """Set evaluation mode."""
        self.training = False


class Dense(Layer):
    """Dense (fully connected) layer."""

    def __init__(
        self,
        input_features: int,
        output_features: int,
        bias: bool = True,
        activation: Optional[str] = None,
        weight_init: str = "xavier_uniform",
    ) -> None:
        """Initialize Dense layer."""
        super().__init__()

        # Validate input parameters
        validate_dim_size(input_features, "input_features")
        validate_dim_size(output_features, "output_features")

        if activation not in [None, "relu", "sigmoid", "tanh", "softmax"]:
            raise ValueError(
                f"Unsupported activation '{activation}'. "
                "Must be one of: None, 'relu', 'sigmoid', 'tanh', 'softmax'"
            )

        self.input_features = input_features
        self.output_features = output_features
        self.bias = bias
        self.activation = activation

        # Initialize weights using specified method
        if weight_init == "xavier_uniform":
            bound = np.sqrt(6.0 / (input_features + output_features))
            self.weight = Tensor(
                np.random.uniform(-bound, bound, (output_features, input_features)),
                requires_grad=True,
            )
        elif weight_init == "xavier_normal":
            std = np.sqrt(2.0 / (input_features + output_features))
            self.weight = Tensor(
                np.random.normal(0, std, (output_features, input_features)),
                requires_grad=True,
            )
        elif weight_init == "he_uniform":
            bound = np.sqrt(6.0 / input_features)
            self.weight = Tensor(
                np.random.uniform(-bound, bound, (output_features, input_features)),
                requires_grad=True,
            )
        elif weight_init == "he_normal":
            std = np.sqrt(2.0 / input_features)
            self.weight = Tensor(
                np.random.normal(0, std, (output_features, input_features)),
                requires_grad=True,
            )
        else:
            raise ValueError(
                f"Unsupported initialization method '{weight_init}'. "
                "Must be one of: 'xavier_uniform', 'xavier_normal', 'he_uniform', 'he_normal'"
            )

        # Initialize bias
        if self.bias:
            self.bias_tensor = Tensor(np.zeros(output_features), requires_grad=True)
        else:
            self.bias_tensor = None

    def forward(self, x: Tensor) -> Tensor:
        """Forward pass."""
        # Validate input
        validate_dense_input(x, self.input_features)

        # Linear transformation
        output = x @ self.weight.T

        if self.bias:
            output = output + self.bias_tensor

        # Apply activation
        if self.activation == "relu":
            output = output.relu()
        elif self.activation == "sigmoid":
            output = output.sigmoid()
        elif self.activation == "tanh":
            output = output.tanh()
        elif self.activation == "softmax":
            output = output.softmax(axis=-1)

        # Debug: print output shape and value
        # print("Dense forward output:", output.data)
        return output

    def parameters(self) -> List[Tensor]:
        """Return trainable parameters."""
        params = [self.weight]
        if self.bias:
            params.append(self.bias_tensor)
        return params


class BatchNorm1D(Layer):
    """1D Batch Normalization layer."""

    def __init__(
        self, num_features: int, eps: float = 1e-5, momentum: float = 0.1
    ) -> None:
        """Initialize BatchNorm1D layer."""
        super().__init__()

        validate_dim_size(num_features, "num_features")
        if eps <= 0:
            raise ValueError(f"eps must be positive, got {eps}")
        if not 0 <= momentum <= 1:
            raise ValueError(f"momentum must be between 0 and 1, got {momentum}")

        self.num_features = num_features
        self.eps = eps
        self.momentum = momentum

        # Learnable parameters
        self.weight = Tensor(np.ones(num_features), requires_grad=True)
        self.bias = Tensor(np.zeros(num_features), requires_grad=True)

        # Running statistics
        self.running_mean = np.zeros(num_features)
        self.running_var = np.ones(num_features)

    def forward(self, x: Tensor) -> Tensor:
        """Forward pass."""
        validate_batchnorm_input(x, self.num_features)

        from ..core.autograd import BatchNorm1DFunction

        output = BatchNorm1DFunction()(
            x,
            self.weight,
            self.bias,
            running_mean=self.running_mean,
            running_var=self.running_var,
            training=self.training,
            momentum=self.momentum,
            eps=self.eps,
        )

        # Update running statistics during training
        if self.training:
            batch_mean = x.data.mean(axis=0)
            batch_var = x.data.var(axis=0)
            self.running_mean = (
                1 - self.momentum
            ) * self.running_mean + self.momentum * batch_mean
            self.running_var = (
                1 - self.momentum
            ) * self.running_var + self.momentum * batch_var

        return output

    def parameters(self) -> List[Tensor]:
        """Return trainable parameters."""
        return [self.weight, self.bias]


class Dropout(Layer):
    """Dropout layer for regularization."""

    def __init__(self, p: float = 0.5):
        super().__init__()
        validate_probability(p, "dropout probability")
        self.p = p

    def forward(self, x: Tensor) -> Tensor:
        validate_dropout_input(x)

        if not self.training:
            return x

        mask = np.random.binomial(1, 1 - self.p, size=x.shape) / (1 - self.p)
        output = x * Tensor(mask, requires_grad=False)
        return output
