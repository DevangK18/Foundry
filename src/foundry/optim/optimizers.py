"""Optimization algorithms for neural networks."""

from typing import List, Optional

import numpy as np

from ..core.tensor import Tensor


class Optimizer:
    """Base class for all optimizers."""

    def __init__(
        self,
        parameters: List[Tensor],
        lr: float = 0.01,
        max_grad_norm: Optional[float] = None,
    ) -> None:
        """Initialize optimizer."""
        if not isinstance(parameters, list):
            raise TypeError("parameters must be a list of Tensor objects")
        if not all(isinstance(p, Tensor) for p in parameters):
            raise TypeError("all parameters must be Tensor objects")
        if lr <= 0:
            raise ValueError(f"Learning rate must be positive, got {lr}")
        if max_grad_norm is not None and max_grad_norm <= 0:
            raise ValueError(f"max_grad_norm must be positive, got {max_grad_norm}")

        self.parameters = parameters
        self.lr = lr
        self.max_grad_norm = max_grad_norm

    def zero_grad(self) -> None:
        """Zero out gradients of all parameters."""
        for param in self.parameters:
            if param.grad is not None:
                param.grad.fill(0.0)  # In-place zeroing

    def clip_gradients(self) -> None:
        """Clip gradients if max_grad_norm is set."""
        if self.max_grad_norm is None:
            return

        # Calculate total norm of all gradients
        total_norm = np.sqrt(
            sum(
                np.sum(param.grad**2)
                for param in self.parameters
                if param.grad is not None
            )
        )

        # Apply clipping if total norm exceeds max_grad_norm
        if total_norm > self.max_grad_norm:
            clip_coef = self.max_grad_norm / (total_norm + 1e-6)
            for param in self.parameters:
                if param.grad is not None:
                    # Ensure we create a new array for the clipped gradients
                    param.grad = (
                        (param.grad * clip_coef).astype(param.grad.dtype).copy()
                    )

    def step(self) -> None:
        """Update parameters using gradients."""
        # Clip gradients immediately when called
        self.clip_gradients()
        # Then update parameters with clipped gradients
        self._update_params()

    def _update_params(self) -> None:
        """Implement specific update rule in subclasses."""
        raise NotImplementedError


class SGD(Optimizer):
    """Stochastic Gradient Descent optimizer."""

    def __init__(
        self,
        parameters: List[Tensor],
        lr: float = 0.01,
        momentum: float = 0.0,
        weight_decay: float = 0.0,
        max_grad_norm: Optional[float] = None,
    ) -> None:
        """Initialize SGD optimizer."""
        super().__init__(parameters, lr, max_grad_norm)

        if not 0.0 <= momentum < 1.0:
            raise ValueError(f"Momentum must be between 0 and 1, got {momentum}")
        if weight_decay < 0.0:
            raise ValueError(f"Weight decay must be non-negative, got {weight_decay}")

        self.momentum = momentum
        self.weight_decay = weight_decay
        self.velocity = {id(p): np.zeros_like(p.data) for p in parameters}

    def _update_params(self) -> None:
        """Update parameters using SGD."""
        for param in self.parameters:
            if param.grad is None:
                continue

            grad = param.grad

            # Apply weight decay
            if self.weight_decay > 0:
                grad = grad + self.weight_decay * param.data

            # Update velocity
            v = self.velocity[id(param)]
            v *= self.momentum
            v -= self.lr * grad

            # Update parameters
            param.data += v


class Adam(Optimizer):
    """Adam optimizer."""

    def __init__(
        self,
        parameters: List[Tensor],
        lr: float = 0.001,
        betas: tuple = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 0.0,
        max_grad_norm: Optional[float] = None,
    ) -> None:
        """Initialize Adam optimizer."""
        super().__init__(parameters, lr, max_grad_norm)

        if not (0.0 <= betas[0] < 1.0 and 0.0 <= betas[1] < 1.0):
            raise ValueError("Invalid beta parameter at index 0 or 1")
        if not eps > 0:
            raise ValueError(f"Invalid epsilon value: {eps}")
        if weight_decay < 0.0:
            raise ValueError(f"Invalid weight_decay value: {weight_decay}")

        self.betas = betas
        self.eps = eps
        self.weight_decay = weight_decay

        self.step_count = 0
        self.m = {id(p): np.zeros_like(p.data) for p in parameters}  # First moment
        self.v = {id(p): np.zeros_like(p.data) for p in parameters}  # Second moment

    def _update_params(self) -> None:
        """Update parameters using Adam."""
        self.step_count += 1
        beta1, beta2 = self.betas

        for param in self.parameters:
            if param.grad is None:
                continue

            grad = param.grad

            # Apply weight decay
            if self.weight_decay > 0:
                grad = grad + self.weight_decay * param.data

            # Get moment estimates
            m = self.m[id(param)]
            v = self.v[id(param)]

            # Update biased first moment
            m *= beta1
            m += (1 - beta1) * grad

            # Update biased second moment
            v *= beta2
            v += (1 - beta2) * grad**2

            # Compute bias-corrected moments
            m_hat = m / (1 - beta1**self.step_count)
            v_hat = v / (1 - beta2**self.step_count)

            # Update parameters
            param.data -= self.lr * m_hat / (np.sqrt(v_hat) + self.eps)


class RMSprop(Optimizer):
    """RMSprop optimizer."""

    def __init__(
        self,
        parameters: List[Tensor],
        lr: float = 0.01,
        alpha: float = 0.99,
        eps: float = 1e-8,
        weight_decay: float = 0.0,
        momentum: float = 0.0,
        max_grad_norm: Optional[float] = None,
    ) -> None:
        """Initialize RMSprop optimizer."""
        super().__init__(parameters, lr, max_grad_norm)

        if not 0.0 <= alpha < 1.0:
            raise ValueError(f"Invalid alpha parameter: {alpha}")
        if not eps > 0:
            raise ValueError(f"Invalid epsilon value: {eps}")
        if weight_decay < 0.0:
            raise ValueError(f"Invalid weight_decay value: {weight_decay}")
        if not 0.0 <= momentum < 1.0:
            raise ValueError(f"Invalid momentum value: {momentum}")

        self.alpha = alpha
        self.eps = eps
        self.weight_decay = weight_decay
        self.momentum = momentum

        self.square_avg = {id(p): np.zeros_like(p.data) for p in parameters}
        if momentum > 0:
            self.momentum_buffer = {id(p): np.zeros_like(p.data) for p in parameters}

    def _update_params(self) -> None:
        """Update parameters using RMSprop."""
        for param in self.parameters:
            if param.grad is None:
                continue

            grad = param.grad

            # Apply weight decay
            if self.weight_decay > 0:
                grad = grad + self.weight_decay * param.data

            square_avg = self.square_avg[id(param)]

            # Update squared running average
            square_avg *= self.alpha
            square_avg += (1 - self.alpha) * grad**2

            if self.momentum > 0:
                buf = self.momentum_buffer[id(param)]

                # Update momentum buffer
                buf *= self.momentum
                buf += grad / (np.sqrt(square_avg) + self.eps)

                # Update parameters using momentum
                param.data -= self.lr * buf
            else:
                # Update parameters without momentum
                param.data -= self.lr * grad / (np.sqrt(square_avg) + self.eps)
