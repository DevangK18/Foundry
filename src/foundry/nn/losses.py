"""Loss functions for neural networks."""


import numpy as np

from ..core.tensor import Tensor


class Loss:
    """Base class for all loss functions."""

    def __call__(self, predictions: Tensor, targets: Tensor) -> Tensor:
        """Make loss function callable."""
        return self.forward(predictions, targets)

    @staticmethod
    def forward(predictions: Tensor, targets: Tensor) -> Tensor:
        """Forward pass."""
        raise NotImplementedError

    @staticmethod
    def backward(grad_output: Tensor, predictions: Tensor, targets: Tensor) -> Tensor:
        """Backward pass."""
        raise NotImplementedError


class MSELoss(Loss):
    """Mean Squared Error loss."""

    @staticmethod
    def forward(predictions: Tensor, targets: Tensor) -> Tensor:
        """
        Compute MSE loss.

        Args:
            predictions: Predicted values
            targets: Target values

        Returns:
            Loss value
        """
        if predictions.shape != targets.shape:
            raise ValueError(
                f"Predictions shape {predictions.shape} must match targets shape {targets.shape}"
            )

        from ..core.autograd import Function

        class MSEFunction(Function):
            def forward(self, predictions: Tensor, targets: Tensor) -> Tensor:
                # Save for backward pass
                self.saved_tensors = [predictions, targets]

                # Compute the MSE loss value
                diff = predictions.data - targets.data
                loss = Tensor(
                    np.mean(diff**2),
                    requires_grad=predictions.requires_grad,
                    _children=(predictions,) if predictions.requires_grad else (),
                )
                return loss

            def backward(self, gradient: np.ndarray):
                predictions, targets = self.saved_tensors
                # Compute gradient: d(MSE)/dx = 2*(x - y)/n for each element
                n = predictions.data.size
                grad = gradient * 2 * (predictions.data - targets.data) / n
                return (grad,)

        return MSEFunction()(predictions, targets)


class CrossEntropyLoss(Loss):
    """Cross Entropy loss with LogSoftmax."""

    @staticmethod
    def forward(predictions: Tensor, targets: Tensor) -> Tensor:
        """
        Compute Cross Entropy loss.

        Args:
            predictions: Raw logits
            targets: One-hot encoded targets or class indices

        Returns:
            Loss value
        """
        # Handle both 2D and 1D inputs
        # Ensure predictions is 2D (batch_size, num_classes)
        if len(predictions.shape) == 1:
            predictions = predictions.reshape(1, -1)

        # Get batch size and number of classes
        batch_size, num_classes = predictions.shape

        # Handle targets
        # Handle flat array of indices (e.g., shape (batch_size,))
        if len(targets.shape) == 1:
            indices = targets.data.astype(int)
            targets_one_hot = np.zeros(
                (batch_size, num_classes), dtype=predictions.data.dtype
            )
            targets_one_hot[np.arange(batch_size), indices] = 1
            targets = Tensor(targets_one_hot)
        # Handle column vector of indices (e.g., shape (batch_size, 1))
        elif len(targets.shape) == 2 and targets.shape[1] == 1:
            indices = targets.data.flatten().astype(int)
            targets_one_hot = np.zeros(
                (batch_size, num_classes), dtype=predictions.data.dtype
            )
            targets_one_hot[np.arange(batch_size), indices] = 1
            targets = Tensor(targets_one_hot)
        elif targets.shape != predictions.shape:
            raise ValueError(
                f"Predictions shape {predictions.shape} must match targets shape {targets.shape}"
            )

        # Compute log softmax
        max_vals = predictions.max(axis=1, keepdims=True)
        exp_x = (predictions - max_vals).exp()
        sum_exp_x = exp_x.sum(axis=1, keepdims=True)
        log_probs = predictions - max_vals - sum_exp_x.log()

        # Compute cross entropy
        # Compute negative log likelihood and add small epsilon for numerical stability
        eps = 1e-12
        # Clip log probabilities to prevent extreme values
        clipped_log_probs = Tensor(np.clip(log_probs.data, -100, 100))
        loss = -(targets * clipped_log_probs).sum() / predictions.shape[0] + eps
        loss._ctx = (predictions, targets)  # Store for backward pass
        return loss
