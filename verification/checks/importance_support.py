"""Test support and normalization in importance sampling and leave-one-out prediction."""

from fractions import Fraction
from itertools import product

import numpy as np
from scipy.integrate import quad


def check_leave_one_out():
    # Bidirectional likelihood checks with three prior masses and all
    # combinations of a zero and two positive observation probabilities.
    prior = [Fraction(1, 6), Fraction(1, 3), Fraction(1, 2)]
    full_support = partial_support = 0
    probabilities = (Fraction(0), Fraction(1, 4), Fraction(1))
    for likelihood in product(probabilities, repeat=3):
        predictive = sum(p * ell for p, ell in zip(prior, likelihood))
        if predictive == 0:
            continue
        full = [p * ell / predictive for p, ell in zip(prior, likelihood)]
        reciprocal = sum(p / ell for p, ell in zip(full, likelihood) if p > 0)
        covered_mass = sum(p for p, ell in zip(prior, likelihood) if ell > 0)
        assert reciprocal * predictive == covered_mass
        if covered_mass == 1:
            assert 1 / reciprocal == predictive
            full_support += 1
        else:
            assert 1 / reciprocal > predictive
            partial_support += 1
    assert (full_support, partial_support) == (8, 18)
    print("Leave-one-out predictions agree in 8 full-support and 18 truncated-support models.")


def check_importance_sampling():
    # f(x) is an unnormalized target on [0, 1]. The three proposals cover
    # different intervals. Compute exact limiting expectations by quadrature,
    # then compare with simulations using a nonconstant proposal density.
    rng = np.random.default_rng(8801)
    f = lambda x: 6 * (1 + 2 * x)
    h = lambda x: x**2 - x / 4
    target_mean = quad(lambda x: f(x) * h(x), 0, 1)[0] / quad(f, 0, 1)[0]
    for lower, upper in ((0, 1), (0, 0.5), (0.25, 1)):
        mass = quad(f, lower, upper)[0]
        expected = quad(lambda x: f(x) * h(x), lower, upper)[0] / mass
        # A mixture of uniform and triangular densities keeps weights bounded.
        sample_size = 180_000
        u = rng.random(sample_size)
        z = np.where(rng.random(sample_size) < 0.5, u, np.sqrt(u))
        x = lower + (upper - lower) * z
        proposal = (0.5 + z) / (upper - lower)
        weights = f(x) / proposal
        observed = np.average(h(x), weights=weights)
        assert abs(observed - expected) < 0.002
        np.testing.assert_allclose(observed, np.average(h(x), weights=37 * weights))
        if (lower, upper) != (0, 1):
            assert abs(observed - target_mean) > 0.04
    # The proposal may initially draw only zero weights.
    states = np.array([0, 0, 1, 0, 1])
    cumulative = np.cumsum(np.where(states == 1, 2.0, 0.0))
    assert list(cumulative > 0) == [False, False, True, True, True]
    print("Three proposal supports recover their covered target means and preserve scale invariance.")


if __name__ == "__main__":
    check_leave_one_out()
    check_importance_sampling()
