"""Check the AIC derivation against two independent likelihood calculations."""

import math
from fractions import Fraction

from scipy.integrate import quad
from scipy.special import gammaln


def normal_location(n):
    # X_1,...,X_n,Y_1,...,Y_n have unit covariance. The variance of a
    # linear combination is therefore the sum of its squared coefficients.
    def variance_of_residual(index):
        coefficients = [-Fraction(1, n)] * n + [Fraction(0)] * n
        coefficients[index] += 1
        return sum(a * a for a in coefficients)

    training = sum(variance_of_residual(i) for i in range(n))
    fresh = sum(variance_of_residual(i) for i in range(n, 2 * n))
    assert (training, fresh, fresh - training) == (n - 1, n + 1, 2)


def exponential_rate(n):
    # For mean-one exponential data the sample sum S has a Gamma(n, 1)
    # density. At the MLE n/S, the log-rate terms cancel when comparing
    # training log likelihood with its conditional fresh-sample expectation.
    def integrand(s):
        density = math.exp((n - 1) * math.log(s) - s - gammaln(n))
        return 2 * (n * n / s - n) * density

    below, _ = quad(integrand, 0, n, epsabs=1e-10)
    above, _ = quad(integrand, n, math.inf, epsabs=1e-10)
    difference = below + above
    assert abs(difference - 2 * n / (n - 1)) < 1e-8
    return round(difference, 7)


if __name__ == "__main__":
    for sample_size in range(1, 21):
        normal_location(sample_size)
    gaps = {n: exponential_rate(n) for n in (2, 3, 5, 10, 30, 100)}
    print(f"Checked 20 exact normal-model penalties. Exponential-model deviance gaps by sample size: {gaps}")
