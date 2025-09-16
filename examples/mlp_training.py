import numpy as np

from foundry.nn.losses import CrossEntropyLoss, MSELoss
from foundry.nn.models import MLP
from foundry.optim.optimizers import Adam


def make_regression_dataset(
    num_samples: int = 512, input_size: int = 20
) -> tuple[np.ndarray, np.ndarray]:
    """
    Create a simple synthetic regression dataset: y = Wx + b + noise.
    """
    rng = np.random.default_rng(42)
    W_true = rng.normal(size=(input_size, 1)).astype(np.float32)
    b_true = rng.normal(size=(1,)).astype(np.float32)
    X = rng.normal(size=(num_samples, input_size)).astype(np.float32)
    y = (X @ W_true + b_true + 0.1 * rng.normal(size=(num_samples, 1))).astype(
        np.float32
    )
    return X, y


def make_classification_dataset(
    num_samples: int = 600, input_size: int = 16, num_classes: int = 3
) -> tuple[np.ndarray, np.ndarray]:
    """
    Create a toy multi-class dataset using Gaussian blobs.
    """
    rng = np.random.default_rng(0)
    X = []
    y = []
    for k in range(num_classes):
        center = rng.normal(loc=k * 2.0, scale=0.5, size=(input_size,)).astype(
            np.float32
        )
        Xk = center + rng.normal(
            scale=0.8, size=(num_samples // num_classes, input_size)
        ).astype(np.float32)
        yk = np.full((num_samples // num_classes,), k, dtype=np.int32)
        X.append(Xk)
        y.append(yk)
    X = np.concatenate(X, axis=0)
    y = np.concatenate(y, axis=0)
    idx = rng.permutation(len(X))
    return X[idx], y[idx]


def train_regression():
    X, y = make_regression_dataset()
    model = MLP(
        input_size=X.shape[1],
        hidden_sizes=[64, 64],
        output_size=1,
        activation="relu",
        dropout=0.0,
    )
    loss_fn = MSELoss()
    opt = Adam(model.parameters(), lr=1e-2)
    model.compile(loss=loss_fn, optimizer=opt)
    model.fit(X, y, epochs=20, batch_size=64, validation_data=(X[:128], y[:128]))
    preds = model.predict(X[:5])
    print("Sample predictions (regression):", preds[:5].squeeze())


def train_classification():
    X, y = make_classification_dataset()
    model = MLP(
        input_size=X.shape[1],
        hidden_sizes=[64, 64],
        output_size=3,
        activation="relu",
        dropout=0.0,
    )
    loss_fn = CrossEntropyLoss()
    opt = Adam(model.parameters(), lr=1e-2)
    model.compile(loss=loss_fn, optimizer=opt)
    model.fit(X, y, epochs=15, batch_size=64, validation_data=(X[:180], y[:180]))
    logits = model.predict(X[:8])
    preds = np.argmax(logits, axis=1)
    print("Sample predictions (classification):", preds)


if __name__ == "__main__":
    print("Training regression example...")
    train_regression()
    print("\nTraining classification example...")
    train_classification()
