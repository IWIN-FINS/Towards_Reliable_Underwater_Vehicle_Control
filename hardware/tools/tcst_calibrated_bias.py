"""Channel-wise, source-calibrated dead-zone bias estimator for TCST."""

from dataclasses import dataclass
from pathlib import Path
import json

import numpy as np


WINDOW = 40
MIN_SAMPLES = 20
FORGETTING = .98
PREVIOUS_PENALTY = .5
RESIDUAL_TOLERANCE = 1e-14


@dataclass(frozen=True)
class BiasCalibration:
    sigma_r: tuple
    lambda_max: float = .5
    kappa: float = 2.5
    beta: float = .7
    residual_weight: tuple = (1.,) * 6

    def __post_init__(self):
        for name in ("sigma_r", "residual_weight"):
            values = np.asarray(getattr(self, name), dtype=np.float64)
            if values.shape != (6,) or not np.isfinite(values).all() or (values <= 0).any():
                raise ValueError(f"{name} must contain six finite positive values")
            object.__setattr__(self, name, tuple(float(x) for x in values))
        if not np.isfinite([self.lambda_max, self.kappa, self.beta]).all():
            raise ValueError("bias parameters must be finite")
        if self.lambda_max < 0 or self.kappa < 0 or not 0 <= self.beta < 1:
            raise ValueError("lambda_max and kappa must be nonnegative and beta in [0, 1)")

    @classmethod
    def from_file(cls, path):
        raw = json.loads(Path(path).read_text(encoding="utf-8-sig"))
        return cls(**raw["calibration"])


def _update(calibration, previous, mean, total_weight, weight_square_sum, sigma, squared_weight, where):
    """Shared array algebra. Both NumPy and CUDA rows broadcast across channels."""
    threshold = calibration.kappa * sigma * (weight_square_sum ** .5 / total_weight)
    shrinkage = calibration.lambda_max / (1 + (mean / sigma) ** 2)
    data_weight = total_weight * squared_weight
    candidate = (data_weight * mean + PREVIOUS_PENALTY * previous) / (
        data_weight + PREVIOUS_PENALTY + shrinkage
    )
    # The common weighted centered sum cancels from the residual comparison.
    difference = data_weight * ((candidate - mean) ** 2 - (previous - mean) ** 2)
    dead = abs(mean) <= threshold
    accepted = (~dead) & (difference <= RESIDUAL_TOLERANCE)
    updated = where(dead, calibration.beta * previous, where(accepted, candidate, previous))
    return updated, threshold, shrinkage, dead, accepted


class CalibratedBiasUpdater:
    """Update using normalized innovations from completed, zero-bias predictions."""

    def __init__(self, calibration):
        self.calibration = calibration
        self.sigma = np.asarray(calibration.sigma_r, dtype=np.float64)
        self.squared_weight = np.square(calibration.residual_weight)
        self.weights = FORGETTING ** np.arange(WINDOW - 1, -1, -1)
        self.reset()

    def reset(self):
        self.history = []
        self.tick = 0
        self.b = np.zeros(6)

    def update(self, innovation):
        y = np.asarray(innovation, dtype=np.float64)
        if y.shape != (6,) or not np.isfinite(y).all():
            raise ValueError("innovation must be a finite normalized velocity vector (6,)")
        self.history.append(y.copy())
        if len(self.history) > WINDOW:
            self.history.pop(0)
        self.tick += 1
        samples = len(self.history)
        values = np.asarray(self.history)
        weights = self.weights[-samples:]
        total = weights.sum()
        mean = weights @ values / total
        new, threshold, shrinkage, dead, accepted = _update(
            self.calibration, self.b, mean, total, weights @ weights, self.sigma, self.squared_weight, np.where
        )
        branches = np.full(6, "warmup")
        before = float(weights @ ((values - self.b) ** 2 @ self.squared_weight))
        after = before
        if samples >= MIN_SAMPLES:
            self.b = new
            branches = np.where(dead, "decay", np.where(accepted, "accept", "hold"))
            after = float(weights @ ((values - new) ** 2 @ self.squared_weight))
        return dict(b=self.b.copy(), accepted=bool(samples >= MIN_SAMPLES and accepted.any()),
                    before=before, after=after, samples=samples, tick=self.tick,
                    r_bar=mean, tau=threshold, lambda_b=shrinkage, branches=branches.tolist())
