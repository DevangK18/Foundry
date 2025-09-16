import numpy as np

from foundry.core.tensor import Tensor
from foundry.nn.losses import MSELoss

# Create sample data
predictions = Tensor(np.array([1.0, 2.0, 3.0]), requires_grad=True)
targets = Tensor(np.array([2.0, 2.0, 2.0]))

# Create MSE loss function
mse_loss_fn = MSELoss()

# Compute MSE loss
mse_loss = mse_loss_fn(predictions, targets)
print(f"MSE Loss: {mse_loss.data}")

# Compute gradients
mse_loss.backward()
print(f"Gradients: {predictions.grad}")

# Verify gradient computation - our MSE loss computes 2*(pred - target)/n
expected_grad = 2 * (predictions.data - targets.data) / predictions.data.size
print(f"Expected gradients: {expected_grad}")
print(f"Gradient check passed: {np.allclose(predictions.grad, expected_grad)}")
