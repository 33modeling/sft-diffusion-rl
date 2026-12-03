"""Statistics without scipy (copied from opdgrid.stats): Student t (one-sided "greater"/"less" and
"two-sided"), paired t, non-inferiority (H4), MDE from the noncentral t, Holm, item bootstrap.
"""
from __future__ import annotations

import math

import numpy as np

ALTERNATIVES = ("greater", "less", "two-sided")


# ---------------------------------------------------------------- special functions
def _betacf(a, b, x, eps=1e-15, iterations=10000):
    tiny = 1e-300
    qab, qap, qam = a + b, a + 1., a - 1.
    c, d = 1., 1. - qab * x / qap
    d = 1. / (d if abs(d) > tiny else tiny)
    h = d
    for m in range(1, iterations + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1. + aa * d
        d = 1. / (d if abs(d) > tiny else tiny)
        c = 1. + aa / c
        c = c if abs(c) > tiny else tiny
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1. + aa * d
        d = 1. / (d if abs(d) > tiny else tiny)
        c = 1. + aa / c
        c = c if abs(c) > tiny else tiny
        delta = d * c
        h *= delta
        if abs(delta - 1.) < eps:
            break
    return h


def betainc(a, b, x):
    """Regularized incomplete beta I_x(a, b)."""
    if x <= 0:
        return 0.
    if x >= 1:
        return 1.
    front = math.exp(math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * math.log(x) + b * math.log1p(-x))
    if x < (a + 1.) / (a + b + 2.):
        return front * _betacf(a, b, x) / a
    return 1. - front * _betacf(b, a, 1. - x) / b


def t_cdf(t, df):
    if math.isinf(t):
        return 1. if t > 0 else 0.
    x = df / (df + t * t)
    tail = 0.5 * betainc(df / 2., 0.5, x)
    return 1. - tail if t > 0 else tail


def t_sf(t, df):
    return 1. - t_cdf(t, df) if t <= 0 else t_cdf(-t, df)


def t_ppf(p, df):
    low, high = -1e3, 1e3
    for _ in range(200):
        mid = (low + high) / 2
        if t_cdf(mid, df) < p:
            low = mid
        else:
            high = mid
    return (low + high) / 2


def normal_cdf(z):
    return 0.5 * math.erfc(-z / math.sqrt(2))


def nct_sf(c, df, ncp, points=20001):
    """P(T' > c) for the noncentral t with df and noncentrality ncp: T' = (Z + ncp) / S, S = sqrt(chi2_df / df).
    Integrates P(Z > c s - ncp) over the density of S with Simpson's rule."""
    s_max = 1. + 12. / math.sqrt(df) + 2.
    s = np.linspace(1e-12, s_max, points)
    log_f = (math.log(2.) + (df / 2.) * math.log(df / 2.) - math.lgamma(df / 2.)
             + (df - 1.) * np.log(s) - df * s * s / 2.)
    density = np.exp(log_f)
    tail = 0.5 * np.array([math.erfc((c * v - ncp) / math.sqrt(2)) for v in s])
    h = (s_max - 1e-12) / (points - 1)
    weights = np.ones(points)
    weights[1:-1:2], weights[2:-1:2] = 4., 2.
    return float(h / 3. * np.sum(weights * density * tail))


def mde(sd, n, *, alpha=0.05, power=0.8, alternative="greater"):
    """Smallest true mean difference detected with `power` by the paired t on n pairs with pair SD `sd`."""
    if n < 2 or sd is None:
        return None
    df = n - 1
    crit = t_ppf(1 - (alpha if alternative != "two-sided" else alpha / 2), df)
    low, high = 0., 50.
    for _ in range(80):
        mid = (low + high) / 2
        if nct_sf(crit, df, mid * math.sqrt(n)) < power:
            low = mid
        else:
            high = mid
    return (low + high) / 2 * sd


# ---------------------------------------------------------------- tests
def paired_t(diffs, alternative="greater"):
    """One-sample t on paired differences. Reports the chosen alternative's p, the opposite direction and two-sided.
    Fewer than two differences, or all differences equal (se = 0, "status": "degenerate"): p is None."""
    if alternative not in ALTERNATIVES:
        raise ValueError(f"alternative must be one of {ALTERNATIVES}")
    x = [float(v) for v in diffs]
    n = len(x)
    m = sum(x) / n if n else None
    out = {"n": n, "mean": m, "alternative": alternative, "values": x}
    if n < 2:
        return {**out, "sd": None, "se": None, "t": None, "df": None, "p": None}
    sd = math.sqrt(sum((v - m) ** 2 for v in x) / (n - 1))
    se = sd / math.sqrt(n)
    df = n - 1
    if se == 0:
        # every difference is the same value: t is undefined and the t test gives no p-value (it is not 0); the
        # caller reports the result as degenerate instead of a rejection
        return {**out, "sd": sd, "se": se, "t": None, "df": df, "p": None, "p_opposite": None, "p_two_sided": None,
                "p_greater": None, "p_less": None, "status": "degenerate",
                "note": "all paired differences are equal (se = 0): t undefined, no p-value",
                "positive": sum(v > 0 for v in x), "negative": sum(v < 0 for v in x)}
    t = m / se
    greater = t_sf(t, df)
    less = 1. - greater
    two = min(1., 2 * min(greater, less))
    p = {"greater": greater, "less": less, "two-sided": two}[alternative]
    opposite = {"greater": less, "less": greater, "two-sided": None}[alternative]
    return {**out, "sd": sd, "se": se, "t": t, "df": df, "p": p, "p_opposite": opposite, "p_two_sided": two,
            "status": "ok",
            "p_greater": greater, "p_less": less,
            "positive": sum(v > 0 for v in x), "negative": sum(v < 0 for v in x)}


def noninferiority(diffs, margin):
    """H0: mean <= -margin; H1: mean > -margin (one-sided t on diffs + margin). margin in the units of diffs."""
    result = paired_t([v + margin for v in diffs], "greater")
    result["mean"] = sum(diffs) / len(diffs) if diffs else None
    result["margin"] = margin
    result["values"] = list(diffs)
    return result


def holm(pvalues):
    """{name: p} -> {name: Holm-adjusted p}; None entries are left out."""
    items = sorted(((p, k) for k, p in pvalues.items() if p is not None))
    m = len(items)
    adjusted, running = {}, 0.
    for i, (p, k) in enumerate(items):
        running = max(running, min(1., (m - i) * p))
        adjusted[k] = running
    return adjusted


def item_bootstrap(per_item_diffs, *, iterations=10000, seed=0, level=0.95):
    """per_item_diffs: array [pairs, items] of per-item differences (the same item columns in every pair).
    Resamples item columns with replacement; returns the percentile interval of the mean pair difference."""
    data = np.asarray(per_item_diffs, float)
    if data.ndim != 2 or data.shape[1] == 0:
        return None
    rng = np.random.default_rng(seed)
    items = data.shape[1]
