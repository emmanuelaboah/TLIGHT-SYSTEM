"""Full-batch one-class neural network for the offline TLIGHT benchmark."""

from dataclasses import dataclass

import numpy as np

NU = 0.04
LEARNING_RATE = 0.0001
WIDTH = 32
EPOCHS = 100


def _objective(x, hidden, output, bias):
    """Regularized hinge loss and gradients with bias held fixed."""
    activations = np.maximum(x @ hidden, 0)
    gap = bias - activations @ output
    loss = 0.5 * (np.sum(hidden**2) + output @ output) + np.maximum(gap, 0).mean() / NU - bias
    # Use a zero subgradient at the hinge and at the ReLU kink.
    derivative = -(gap > 0).astype(float) / (NU * len(x))
    grad_output = output + activations.T @ derivative
    grad_hidden = hidden + x.T @ (np.outer(derivative, output) * (activations > 0))
    return loss, grad_hidden, grad_output


@dataclass(frozen=True)
class OneClassNetwork:
    hidden: np.ndarray
    output: np.ndarray
    bias: float

    def decision_function(self, x):
        return np.maximum(x @ self.hidden, 0) @ self.output - self.bias


def fit_ocnn(x, *, seed=42):
    """Fit only on training features. Update the offset after each gradient step."""
    if x.ndim != 2 or not x.size or not np.isfinite(x).all():
        raise ValueError("Expected a nonempty finite training matrix")
    rng = np.random.default_rng(seed)
    hidden = rng.normal(0, 1e-5, size=(x.shape[1], WIDTH))
    output = rng.normal(0, 1e-5, size=WIDTH)
    bias = 0.1
    for _ in range(EPOCHS):
        _, grad_hidden, grad_output = _objective(x, hidden, output, bias)
        hidden -= LEARNING_RATE * grad_hidden
        output -= LEARNING_RATE * grad_output
        scores = np.maximum(x @ hidden, 0) @ output
        bias = float(np.quantile(scores, NU))
    return OneClassNetwork(hidden, output, bias)
