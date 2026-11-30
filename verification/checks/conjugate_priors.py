"""Independently integrate canonical prior densities and check their updates."""

import itertools
import math
from fractions import Fraction

from scipy.integrate import dblquad, quad


def bernoulli(eta):
    return max(eta, 0) + math.log1p(math.exp(-abs(eta)))


def poisson(eta):
    return math.exp(eta) if eta < 700 else math.inf


def exponential(eta):
    return -math.log(-eta)


def normalized_integral(nu, mean, log_partition, limits, expected):
    def density(eta):
        return math.exp(nu * (mean * eta - log_partition(eta)))

    value, error = quad(density, *limits, epsabs=1e-11, epsrel=1e-11, limit=200)
    assert math.isclose(value, expected, rel_tol=4e-10, abs_tol=1e-12), (value, expected)
    assert error <= 1e-9 * max(expected, 1)


def univariate():
    count = 0
    for nu, mean in ((1.5, 0.2), (2, 0.5), (4, 0.75), (8, 0.25)):
        left, right = nu * mean, nu * (1 - mean)
        beta = math.exp(math.lgamma(left) + math.lgamma(right) - math.lgamma(nu))
        normalized_integral(nu, mean, bernoulli, (-math.inf, math.inf), beta)
        count += 1

    for nu, mean in ((0.5, 0.8), (1, 1), (2, 3), (4, 0.5)):
        shape = nu * mean
        expected = math.exp(math.lgamma(shape) - shape * math.log(nu))
        normalized_integral(nu, mean, poisson, (-math.inf, math.inf), expected)
        shape = nu + 1
        expected = math.exp(math.lgamma(shape) - shape * math.log(nu * mean))
        normalized_integral(nu, mean, exponential, (-math.inf, 0), expected)
        count += 2
    return count


def categorical():
    # Directly integrate in two natural coordinates and compare with the
    # independently known Dirichlet integral after the softmax change of variables.
    cases = 0
    for shapes in ((2, 2, 3), (3, 2, 3), (4, 3, 2)):
        nu = sum(shapes)
        def density(b, a):
            return math.exp(shapes[1] * a + shapes[2] * b
                            - nu * math.log1p(math.exp(a) + math.exp(b)))

        result, _ = dblquad(density, -26, 26, -26, 26, epsabs=1e-11, epsrel=1e-10)
        expected = math.exp(sum(math.lgamma(s) for s in shapes) - math.lgamma(nu))
        assert math.isclose(result, expected, rel_tol=1e-8), (shapes, result, expected)
        cases += 1

    # Repeated observations at a vertex still give a strictly interior posterior mean.
    for counts in itertools.product(range(5), repeat=3):
        alpha = (Fraction(1, 2), Fraction(2, 3), Fraction(3, 4))
        nu = sum(alpha)
        n = sum(counts)
        means = [a / nu for a in alpha]
        updated = [(nu * m + c) / (nu + n) for m, c in zip(means, counts)]
        assert sum(updated) == 1 and all(m > 0 for m in updated)
        assert [(nu + n) * m for m in updated] == [a + c for a, c in zip(alpha, counts)]
        for a, b in ((-8, 3), (-1, -2), (0, 0), (3, 9)):
            part = math.log1p(math.exp(a) + math.exp(b))
            prior = alpha[1] * a + alpha[2] * b - nu * part
            data = counts[1] * a + counts[2] * b - n * part
            posterior = (nu + n) * (updated[1] * a + updated[2] * b - part)
            assert math.isclose(prior + data, posterior, abs_tol=1e-12)
    return cases, 5**3 * 4


if __name__ == "__main__":
    one = univariate()
    two, updates = categorical()
    print(f"{one} one-dimensional and {two} two-dimensional normalizing integrals passed.")
    print(f"{updates} posterior-kernel comparisons passed, including samples on each boundary.")
