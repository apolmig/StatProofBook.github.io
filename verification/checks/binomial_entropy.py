"""Verify the binomial entropy expansion against the exact mass function."""

from fractions import Fraction
from math import comb, e, fsum, log, pi

import sympy as sp


def entropy(n, p):
    """Normalize binomial probabilities relative to the mode to avoid underflow."""
    q = 1.0 - p
    mode = int((n + 1) * p)
    weights = [0.0] * (n + 1)
    weights[mode] = 1.0
    for k in range(mode, n):
        weights[k + 1] = weights[k] * ((n - k) * p) / ((k + 1) * q)
    for k in range(mode, 0, -1):
        weights[k - 1] = weights[k] * (k * q) / ((n - k + 1) * p)
    total = fsum(weights)
    return log(total) - fsum(w * log(w) for w in weights if w > 0) / total


def check_exact_moments():
    count = 0
    for n in range(1, 17):
        for p in (Fraction(1, 20), Fraction(1, 5), Fraction(1, 2), Fraction(5, 7)):
            q, v = 1 - p, p * (1 - p)
            masses = [comb(n, k) * p**k * q**(n - k) for k in range(n + 1)]
            assert sum(masses) == 1
            centered = [Fraction(k, n) - p for k in range(n + 1)]
            targets = [0, v / n, v * (1 - 2*p) / n**2,
                       3*v**2 / n**2 + v*(1 - 6*v) / n**3]
            for power, target in enumerate(targets, 1):
                assert sum(m * u**power for m, u in zip(masses, centered)) == target
            direct = -fsum(float(m) * log(float(m)) for m in masses)
            assert abs(direct - entropy(n, float(p))) < 2e-14
            count += 1
    print(f"Verified four exact centered moments and entropy in {count} finite laws.")


def check_symbolic_coefficient():
    p, y = sp.symbols("p y", positive=True)
    v = p * (1 - p)
    d = y * sp.log(y / p) + (1-y) * sp.log((1-y) / (1-p))
    g = sp.log(y * (1-y))
    r = 1/y + 1/(1-y) - 1
    coefficient = (d.diff(y, 3).subs(y, p) * v * (1-2*p) / 6
                   + d.diff(y, 4).subs(y, p) * 3*v**2 / 24
                   + g.diff(y, 2).subs(y, p) * v / 4 + r.subs(y, p) / 12)
    assert sp.simplify(coefficient + (1-2*p)**2 / (12*v)) == 0


def check_asymptotics():
    count = 0
    for p in (0.025, 0.05, 0.1, 0.2, 1/3, 0.45, 0.5, 0.55, 2/3, 0.8, 0.95):
        v = p * (1-p)
        coefficient = -(1-2*p)**2 / (12*v)
        scaled = []
        for n in (512, 1024, 2048, 4096, 8192, 16384):
            observed = entropy(n, p)
            leading = 0.5 * log(2*pi*e*n*v)
            scaled.append(n**2 * (observed-leading-coefficient/n))
            assert abs(observed - entropy(n, 1-p)) < 2e-13
            count += 1
        # With a nonzero leading remainder the last two scaled errors approach
        # the same limit. At p=1/2 the literature's next coefficient is -1/12.
        assert abs(scaled[-1] - scaled[-2]) < 0.025 * abs(scaled[-1]), (p, scaled)
        if p == 0.5:
            assert abs(scaled[-1] + 1/12) < 0.0001
    print(f"Verified the asymptotic remainder and symmetry in {count} large laws.")


if __name__ == "__main__":
    check_exact_moments()
    check_symbolic_coefficient()
    check_asymptotics()
