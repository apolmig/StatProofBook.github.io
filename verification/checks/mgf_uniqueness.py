"""Check the MGF examples, Gaussian smoothing, and rectangular quadratic forms."""

from itertools import product
from math import comb, exp, pi, sin

import numpy as np
from scipy.integrate import quad
from scipy.special import gamma as gamma_function
from scipy.stats import chi2, gamma, norm


def transform_and_smoothing():
    points = np.array([-2, 0, 3])
    weights = np.array([0.25, 0.50, 0.25])
    for sigma, y in product((0.35, 0.8, 1.7), (-3, -0.3, 0, 1.1, 3.5)):
        direct = weights @ norm.pdf(y, loc=points, scale=sigma)

        def integrand(t):
            return exp(-0.5 * (sigma * t) ** 2) * (weights @ np.cos(t * (points - y))) / pi

        fourier, _ = quad(integrand, 0, np.inf, epsabs=2e-12, limit=200)
        assert abs(direct - fourier) < 1e-11

    # Splitting binomial coefficients by parity matches seven moments exactly.
    signed = [(-1)**j * comb(7, j) for j in range(8)]
    assert all(sum(w * j**k for j, w in enumerate(signed)) == 0 for k in range(7))
    assert sum(w * j**7 for j, w in enumerate(signed)) != 0
    assert abs(sum(w * exp(0.7*j) for j, w in enumerate(signed)) - (1-exp(0.7))**7) < 1e-11
    print("15 Gaussian-smoothed densities match independent Fourier integration.")


def lognormal_and_chi_square():
    # Tilting the normal by e^(kz) centers it at k. The integral below
    # measures the relative perturbation of the kth lognormal moment.
    for k in range(13):
        perturbation, _ = quad(lambda u: norm.pdf(u) * sin(2*pi*(u+k)), -11, 11, epsabs=1e-13)
        assert abs(perturbation) < 1e-12
    half_change, _ = quad(lambda z: 0.5*norm.pdf(z)*sin(2*pi*z), -11, 0, epsabs=1e-13)
    assert abs(half_change) > 0.03
    x = np.array([-1, 0, 0.1, 0.5, 1, 4, 20])
    for n in (1, 2, 3, 7, 18):
        np.testing.assert_allclose(chi2.cdf(x,n), gamma.cdf(x, n/2, scale=2), atol=1e-13)
        for t in (-1.0, -0.25, 0.1, 0.4):
            # Integrating against a gamma density with rate 1/2 - t avoids
            # overflow in exp(t*x) at distant quadrature nodes.
            integral, _ = quad(lambda z: z**(n/2-1) * exp(-(0.5-t)*z)
                               / (2**(n/2)*gamma_function(n/2)), 0, np.inf)
            assert abs(integral / (1-2*t)**(-n/2) - 1) < 2e-9
    assert abs(chi2.sf(0.5, 2) - exp(-0.25)) < 1e-14
    print(f"Thirteen relative moment changes vanish. The lognormal CDF at one changes by {half_change:.8f}.")
    print(f"A chi-square with two degrees of freedom exceeds 1/2 with probability {exp(-0.25):.8f}.")


def rectangular_quadratic_forms():
    # A two-point rule on each independent coordinate is exact for degree two.
    # This gives the Gaussian quadratic expectations without Monte Carlo.
    mean = np.array([[2, -1, 3], [1, 4, 0]])
    left = np.array([[2, 0], [-1, 3]])
    right = np.array([[1, 0, 0], [2, 1, 0], [-1, 3, 2]])
    u, v = left @ left.T, right @ right.T
    a = np.array([[3, -1, 2], [4, 1, 0], [1, -2, 5]])
    b = np.array([[1, 3], [-2, 4]])
    c = np.array([[1, 5], [2, -3], [4, 0]])
    results = [np.zeros_like(k) for k in (u, v, mean)]
    for values in product((-1, 1), repeat=mean.size):
        x = mean + left @ np.array(values).reshape(mean.shape) @ right.T
        for total, item in zip(results, (x@a@x.T, x.T@b@x, x@c@x)):
            total += item
    expected = (mean@a@mean.T + u*np.trace(a.T@v),
                mean.T@b@mean + v*np.trace(u@b.T),
                mean@c@mean + u@c.T@v)
    for total, target in zip(results, expected):
        np.testing.assert_array_equal(total, 2**mean.size * target)
    print("Three matrix-normal identities hold exactly on a noncentral 2 by 3 example.")


if __name__ == "__main__":
    transform_and_smoothing()
    lognormal_and_chi_square()
    rectangular_quadratic_forms()
