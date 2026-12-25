"""CPU-only Student-t utilities for T017-R1. No SciPy dependency."""

from __future__ import annotations

import math

import numpy as np


def _betacf(a: float, b: float, x: float) -> float:
    max_iter = 200
    eps = 3.0e-14
    fpmin = 1.0e-300
    qab = a + b
    qap = a + 1.0
    qam = a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < fpmin:
        d = fpmin
    d = 1.0 / d
    h = d
    for m in range(1, max_iter + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < eps:
            return h
    raise RuntimeError("incomplete-beta continued fraction did not converge")


def regularized_incomplete_beta(a: float, b: float, x: float) -> float:
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    log_front = (
        math.lgamma(a + b)
        - math.lgamma(a)
        - math.lgamma(b)
        + a * math.log(x)
        + b * math.log(1.0 - x)
    )
    front = math.exp(log_front)
    if x < (a + 1.0) / (a + b + 2.0):
        return front * _betacf(a, b, x) / a
    return 1.0 - front * _betacf(b, a, 1.0 - x) / b


def student_t_cdf(t: float, df: float) -> float:
    if df <= 0.0:
        raise ValueError("Student-t degrees of freedom must be positive")
    x = df / (df + t * t)
    tail = regularized_incomplete_beta(0.5 * df, 0.5, x)
    if t >= 0.0:
        return 1.0 - 0.5 * tail
    return 0.5 * tail


def student_t_ppf(p: float, df: float) -> float:
    if not 0.0 < p < 1.0:
        raise ValueError("Student-t quantile probability must be in (0, 1)")
    lo = -1.0e6
    hi = 1.0e6
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if student_t_cdf(mid, df) < p:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def topic_means(values: list[float], topics: list[str], order: list[str]) -> np.ndarray:
    grouped: dict[str, list[float]] = {topic: [] for topic in order}
    for value, topic in zip(values, topics, strict=True):
        grouped[str(topic)].append(float(value))
    return np.array([float(np.mean(grouped[topic])) for topic in order], dtype=float)


def topic_t_interval(values: list[float], topics: list[str], order: list[str]) -> dict:
    means = topic_means(values, topics, order)
    mean = float(means.mean())
    se = float(means.std(ddof=1) / math.sqrt(means.size))
    crit = float(student_t_ppf(0.975, means.size - 1))
    return {
        "mean": mean,
        "low": mean - crit * se,
        "high": mean + crit * se,
    }


def crossed_topic_draw_interval(matrix: np.ndarray) -> dict[str, float]:
    """Satterthwaite interval for a topics-by-draws contrast matrix."""
    mat = np.asarray(matrix, dtype=float)
    n_topics, n_draws = mat.shape
    grand = float(mat.mean())
    ms_t = n_draws * float(np.sum((mat.mean(1) - grand) ** 2)) / (n_topics - 1)
    ms_d = n_topics * float(np.sum((mat.mean(0) - grand) ** 2)) / (n_draws - 1)
    resid = mat - mat.mean(1, keepdims=True) - mat.mean(0, keepdims=True) + grand
    ms_e = float(np.sum(resid**2) / ((n_topics - 1) * (n_draws - 1)))
    var = ms_t / (n_topics * n_draws) + ms_d / (n_topics * n_draws) - ms_e / (
        n_topics * n_draws
    )
    var = max(var, ms_e / (n_topics * n_draws))
    comps = (
        (ms_t / (n_topics * n_draws), n_topics - 1),
        (ms_d / (n_topics * n_draws), n_draws - 1),
        (-ms_e / (n_topics * n_draws), (n_topics - 1) * (n_draws - 1)),
    )
    df = var**2 / sum(comp**2 / free for comp, free in comps)
    crit = float(student_t_ppf(0.975, max(df, 1.0)))
    half = crit * math.sqrt(var)
    topic_only_low = grand - float(
        student_t_ppf(0.975, n_topics - 1)
    ) * float(mat.mean(1).std(ddof=1) / math.sqrt(n_topics))
    return {
        "mean": grand,
        "low": grand - half,
        "high": grand + half,
        "df": float(df),
        "topic_only_low": topic_only_low,
    }


def cosine(left: np.ndarray, right: np.ndarray) -> float:
    a = np.ravel(left).astype(float)
    b = np.ravel(right).astype(float)
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na <= 0.0 or nb <= 0.0:
        return 0.0
    return float(a @ b / (na * nb))
