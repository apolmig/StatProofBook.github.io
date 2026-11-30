"""Check the nested Gaussian likelihood ratio and two regular nonquadratic examples."""

from statistics import NormalDist

import numpy as np
from scipy.special import xlogy
from scipy.stats import binom, chi2, ncx2
from sympy import Matrix, Rational, eye, zeros


def gaussian_constraints():
    # Solve the first-order equations with Lagrange multipliers, independently
    # of the lower-dimensional quadratic given in the proof.
    covariance = Matrix([[4, 1, 2], [1, 3, 1], [2, 1, 5]])
    precision = covariance.inv()
    mean = Matrix([Rational(5, 4), -2, Rational(7, 3)])
    designs = (
        (Matrix([[2, -1, 1]]), Matrix([1])),
        (Matrix([[1, 0, -1], [0, 1, 1]]), Matrix([2, -1])),
        (eye(3), Matrix([0, -2, 4])),
    )
    for design, target in designs:
        rank = design.rows
        system = precision.row_join(design.T).col_join(
            design.row_join(zeros(rank, rank))
        )
        solution = system.LUsolve((precision * mean).col_join(target))
        constrained = solution[:3, :]
        assert design * constrained == target
        shift = mean - constrained
        contrast = design * mean - target
        variance = design * covariance * design.T
        for sample_size in (1, 7, 25):
            fitted = sample_size * (shift.T * precision * shift)[0]
            predicted = sample_size * (contrast.T * variance.inv() * contrast)[0]
            assert fitted == predicted
            assert predicted > 0
    print("Exact rational Gaussian fits agree for 1, 2 and 3 constraints at n=1,7,25.")


def nuisance_profile():
    # For a bivariate mean, examine a fixed hypothesized first coordinate.
    # The second sample-mean coordinate and candidate first coordinate are
    # chosen independently so that a fixed nuisance estimate differs from its fit.
    rho = Rational(4, 5)
    covariance = Matrix([[1, rho], [rho, 1]])
    precision = covariance.inv()
    sample = Matrix([Rational(11, 5), Rational(-3, 4)])
    for first in (-1, 0, 2, Rational(13, 5)):
        dx = sample[0] - first
        second = sample[1] - rho * dx
        residual = sample - Matrix([first, second])
        fixed = sample - Matrix([first, sample[1]])
        assert (precision * residual)[1] == 0
        assert (residual.T * precision * residual)[0] == dx**2
        assert (fixed.T * precision * fixed)[0] == dx**2 / (1 - rho**2)
    normal = NormalDist()
    critical = normal.inv_cdf(0.975)
    coverage = 2 * normal.cdf(critical * float(1 - rho**2) ** 0.5) - 1
    assert 0.760 < coverage < 0.761
    print(f"At rho=0.8 the fixed-nuisance 95% interval covers {coverage:.6f}, "
          "while the profiled interval covers 0.950000 exactly.")


def binomial_and_curved_nulls():
    # Sum all binomial masses, including the endpoints where the fitted
    # success probability is zero or one. xlogy takes 0 log 0 to be zero.
    probability = 0.37
    critical = chi2.ppf(0.95, df=1)
    for n in (32, 256, 4096):
        k = np.arange(n + 1)
        p_hat = k / n
        ratio = 2 * (xlogy(k, p_hat / probability)
                     + xlogy(n - k, (1 - p_hat) / (1 - probability)))
        masses = binom.pmf(k, n, probability)
        assert np.isclose(masses.sum(), 1.0)
        assert ratio.min() >= -1e-10
        coverage = masses[ratio <= critical].sum()
        print(f"Binomial null acceptance at n={n}: {coverage:.6f}")
    assert abs(coverage - 0.95) < 0.005

    # For a 2d normal mean with unit covariance, fix ||mu||=1. Direct
    # minimization projects the sample mean onto the unit circle. Its
    # squared, scaled radius has a noncentral chi-squared law under H0.
    for n in (4, 16, 256):
        radius_margin = np.sqrt(critical / n)
        lower = n * max(0, 1 - radius_margin) ** 2
        upper = n * (1 + radius_margin) ** 2
        coverage = ncx2.cdf(upper, df=2, nc=n) - ncx2.cdf(lower, df=2, nc=n)
        print(f"Curved-null acceptance at n={n}: {coverage:.6f}")
    assert abs(coverage - 0.95) < 0.001


if __name__ == "__main__":
    gaussian_constraints()
    nuisance_profile()
    binomial_and_curved_nulls()
