from statistics import NormalDist

import numpy as np


def _data(counts):
    values = np.asarray(counts, dtype=float)
    if (
        values.ndim < 2
        or values.shape[-1] not in (2, 3)
        or np.any(~np.isfinite(values))
        or np.any(values < 0)
        or np.any(values != np.floor(values))
        or np.any(values.sum(axis=-1) == 0)
    ):
        raise ValueError("Expected nonnegative integer counts and nonempty strata")
    return values


def _tilt(counts, penalty):
    n = counts.sum(axis=-1)
    if counts.shape[-1] == 2:
        k = counts[..., 1]
        root = np.sqrt(np.maximum(0, (n + penalty) ** 2 - 4 * penalty * k))
        p = 2 * k / (n + penalty + root)
        return np.stack((1 - p, p), axis=-1)
    minus, same, plus = np.moveaxis(counts, -1, 0)
    d = np.where(minus > 0, minus, n)
    for _ in range(18):
        denominators = np.stack((d, d + penalty, d + 2 * penalty), axis=-1)
        f = (counts / denominators).sum(axis=-1) - 1
        derivative = -(counts / denominators**2).sum(axis=-1)
        d = np.where(minus > 0, d - f / derivative, d)
    linear = 3 * penalty - same - plus
    constant = 2 * penalty**2 - (2 * same + plus) * penalty
    root = np.sqrt(np.maximum(0, linear**2 - 4 * constant))
    denominator = np.where(linear + root > 0, linear + root, 1)
    boundary_d = np.maximum(
        0, np.where(linear > 0, -2 * constant / denominator, (root - linear) / 2)
    )
    d = np.where(minus > 0, d, boundary_d)
    p0 = same / (d + penalty)
    p1 = plus / (d + 2 * penalty)
    pm = np.where(minus > 0, minus / np.where(d > 0, d, 1), 1 - p0 - p1)
    return np.stack((pm, p0, p1), axis=-1)


def constrained_probabilities(counts, target):
    counts = _data(counts)
    support = np.arange(counts.shape[-1], dtype=float)
    if len(support) == 3:
        support -= 1
    n = counts.sum(axis=-1)
    point = ((counts * support).sum(axis=-1) / n).mean(axis=-1)
    target = np.broadcast_to(np.asarray(target, dtype=float), point.shape)
    if np.any(~np.isfinite(target)) or np.any(
        (target < support[0]) | (target > support[-1])
    ):
        raise ValueError("Target lies outside the outcome support")
    reflected = target > point
    working = np.where(reflected[..., None, None], counts[..., ::-1], counts)
    objective = np.where(reflected, support[0] + support[-1] - target, target)
    strata = counts.shape[-2]
    lo = np.zeros_like(point)
    hi = 2 * n.sum(axis=-1) / np.maximum(objective - support[0], 1e-12)
    for _ in range(44):
        middle = (lo + hi) / 2
        probabilities = _tilt(working, middle[..., None] / strata)
        estimate = (probabilities * support).sum(axis=-1).mean(axis=-1)
        lo = np.where(estimate > objective, middle, lo)
        hi = np.where(estimate > objective, hi, middle)
    probabilities = _tilt(working, ((lo + hi) / 2)[..., None] / strata)
    probabilities = np.where(
        reflected[..., None, None], probabilities[..., ::-1], probabilities
    )
    at_point = np.abs(target - point) < 1e-12
    probabilities = np.where(
        at_point[..., None, None], counts / n[..., None], probabilities
    )
    for boundary, index in ((support[0], 0), (support[-1], -1)):
        fixed = np.zeros_like(probabilities)
        fixed[..., index] = 1
        probabilities = np.where(
            (target == boundary)[..., None, None], fixed, probabilities
        )
    fitted = (probabilities * support).sum(axis=-1).mean(axis=-1)
    if (
        np.any(~np.isfinite(probabilities))
        or np.any(probabilities < -1e-8)
        or np.any(np.abs(probabilities.sum(axis=-1) - 1) > 1e-7)
        or np.any(np.abs(fitted - target) > 1e-7)
    ):
        raise ArithmeticError("Constrained likelihood failed to converge")
    return np.clip(probabilities, 0, 1)


def score_statistic(counts, target, corrected=True):
    counts = _data(counts)
    probabilities = constrained_probabilities(counts, target)
    support = np.arange(counts.shape[-1], dtype=float)
    if len(support) == 3:
        support -= 1
    n = counts.sum(axis=-1)
    strata = counts.shape[-2]
    point = ((counts * support).sum(axis=-1) / n).mean(axis=-1)
    means = (probabilities * support).sum(axis=-1)
    variances = np.maximum(0, (probabilities * support**2).sum(axis=-1) - means**2)
    variance = (variances / n).sum(axis=-1) / strata**2
    correction = (0.5 / (strata * n)).max(axis=-1) if corrected else 0
    difference = np.maximum(0, np.abs(point - target) - correction)
    return np.where(
        variance > 1e-15,
        difference**2 / np.maximum(variance, 1e-300),
        np.where(difference < 1e-12, 0, np.inf),
    )


def score_interval(counts, alpha=0.05, corrected=True):
    counts = _data(counts)
    if not 0 < alpha < 1:
        raise ValueError("alpha must lie strictly between zero and one")
    support = np.arange(counts.shape[-1], dtype=float)
    if len(support) == 3:
        support -= 1
    point = ((counts * support).sum(axis=-1) / counts.sum(axis=-1)).mean(axis=-1)
    cutoff = NormalDist().inv_cdf(1 - alpha / 2) ** 2
    bounds = []
    for edge in (support[0], support[-1]):
        outside = np.full_like(point, edge)
        inside = point.copy()
        for _ in range(37):
            middle = (inside + outside) / 2
            accepted = score_statistic(counts, middle, corrected) <= cutoff
            inside = np.where(accepted, middle, inside)
            outside = np.where(accepted, outside, middle)
        bounds.append((inside + outside) / 2)
    return np.stack(bounds, axis=-1).tolist()


def rate_counts(row):
    return [
        [s["observed"] - s["positive"], s["positive"]]
        for s in (row["strata"]["P1"], row["strata"]["P2"])
    ]


def paired_counts(row):
    return [
        [s["b_only"], s["pairs"] - s["a_only"] - s["b_only"], s["a_only"]]
        for s in (row["strata"]["P1"], row["strata"]["P2"])
    ]
