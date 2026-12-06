import numpy as np


def u_shape(n: int = 3000, d: int = 10, seed: int = 0):
    """A noisy open U (half a circle, bent off its plane) rotated into ``d``
    dims and off the origin: ``(X, truth in [0, 1])``, truth along the U."""
    rng = np.random.default_rng(seed)
    truth = rng.random(n)
    a = np.pi * truth
    X = rng.normal(size=(n, d)) * 0.3
    X[:, 0] += 5 * np.cos(a)
    X[:, 1] += 5 * np.sin(a)
    X[:, 2] += 1.5 * np.cos(3 * a)
    Q = np.linalg.qr(rng.normal(size=(d, d)))[0]
    return X @ Q.T + 2.0, truth
