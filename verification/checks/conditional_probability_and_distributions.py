"""Independent checks for four requested probability and sampling results."""

import math

import numpy as np
from numpy.testing import assert_allclose
from scipy import integrate, stats


def check_conditional_bound():
    pairs = sharp = 0
    for n in range(1, 9):
        for a in range(1 << n):
            for b in range(1, 1 << n):
                minimum = max(0, a.bit_count() + b.bit_count() - n)
                assert (a & b).bit_count() >= minimum
                pairs += 1
        for size_a in range(n + 1):
            for size_b in range(1, n + 1):
                left = (1 << size_a) - 1
                right = ((1 << size_b) - 1) << (n - size_b)
                assert (left & right).bit_count() == max(0, size_a + size_b - n)
                sharp += 1
    print(f"Conditional probability: {pairs} pairs of events and {sharp} sharp marginal cases.")


def check_normal_variance():
    rng = np.random.default_rng(319728)
    sample_count = 40000
    probabilities = np.array([0.05, 0.5, 0.95])
    tolerance = 6 * np.sqrt(probabilities * (1 - probabilities) / sample_count)
    cases = 0
    for n in (2, 3, 5, 12, 31):
        for mean, variance in ((-4, 0.16), (0, 1.0), (12, 9.0)):
            draws = rng.normal(mean, math.sqrt(variance), size=(sample_count, n))
            centered = ((draws - draws.mean(axis=1, keepdims=True)) ** 2).sum(axis=1)
            for divisor in (n - 1, n):
                rate = divisor / (2 * variance)
                theory = stats.gamma((n - 1) / 2, scale=1 / rate)
                quantiles = theory.ppf(probabilities)
                observed = np.mean((centered / divisor)[:, None] <= quantiles, axis=0)
                assert np.all(np.abs(observed - probabilities) < tolerance), (n, divisor, observed)
                assert_allclose(theory.mean(), variance * (n - 1) / divisor)
                cases += 1
    print(f"Normal sample variance: both divisor conventions checked in {cases} gamma laws.")


def check_erlang():
    cases = convolutions = 0
    for order in (1, 2, 4, 9, 16):
        for rate in (0.125, 1.0, 7.5):
            for multiple in (0.15, 0.7, 1.0, 1.7, 4.0):
                t = multiple * order / rate
                scaled = rate * t
                count_tail = math.exp(-scaled) * sum(
                    scaled ** j / math.factorial(j) for j in range(order)
                )
                gamma_law = stats.gamma(order, scale=1 / rate)
                assert_allclose(count_tail, gamma_law.sf(t), rtol=3e-12, atol=1e-15)
                if order > 1:
                    previous = stats.gamma(order - 1, scale=1 / rate)
                    density, _ = integrate.quad(
                        lambda x: previous.pdf(x) * rate * math.exp(-rate * (t - x)),
                        0, t, epsabs=1e-13, epsrel=1e-10,
                    )
                    assert_allclose(density, gamma_law.pdf(t), rtol=2e-10, atol=1e-14)
                    convolutions += 1
                cases += 1
    print(f"Erlang: {cases} survival probabilities and {convolutions} density convolutions.")


def joint_correlation(exposures, masses, rate):
    rates = rate * exposures
    ymax = int(stats.poisson.ppf(1 - 1e-14, max(rates)))
    counts = np.arange(ymax + 1)
    joint = masses[:, None] * stats.poisson.pmf(counts[None, :], rates[:, None])
    assert_allclose(joint.sum(), 1, rtol=0, atol=4e-14)
    joint /= joint.sum()
    dx = exposures - joint.sum(axis=1) @ exposures
    dy = counts - joint.sum(axis=0) @ counts
    variance_x = float(joint.sum(axis=1) @ (dx ** 2))
    variance_y = float(joint.sum(axis=0) @ (dy ** 2))
    return float(dx @ joint @ dy) / math.sqrt(variance_x * variance_y)


def check_exposure():
    cases = other = 0
    for rate in (0.03, 0.4, 1, 4.0):
        for mean in (0.1, 0.7, 3.0, 10.0):
            xmax = int(stats.poisson.ppf(1 - 1e-14, mean))
            xs = np.arange(xmax + 1)
            observed = joint_correlation(xs, stats.poisson.pmf(xs, mean), rate)
            assert_allclose(observed, math.sqrt(rate / (1 + rate)), rtol=2e-10)
            cases += 1
        for xs, probs in (([0, 2], [0.4, 0.6]), ([1, 3, 7], [0.1, 0.2, 0.7])):
            xs, probs = np.array(xs), np.array(probs)
            mean = probs @ xs
            variance = probs @ ((xs - mean) ** 2)
            expected = math.sqrt(rate * variance / (mean + rate * variance))
            assert_allclose(joint_correlation(xs, probs, rate), expected, rtol=2e-10)
            other += 1
    print(f"Count and exposure: {cases} Poisson mixtures and {other} other exposure laws.")


if __name__ == "__main__":
    check_conditional_bound()
    check_normal_variance()
    check_erlang()
    check_exposure()
