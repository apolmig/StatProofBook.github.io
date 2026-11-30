"""Check the Gaussian projection law, its converse, and weighted regression."""

from fractions import Fraction

import numpy as np
from scipy.stats import chi2, ncx2


def check_projection():
    rng = np.random.default_rng(39164)
    mean = np.array([2.0, -1.5, 0.25, 1.0])
    basis, _ = np.linalg.qr(rng.normal(size=(4, 4)))
    sigma = 1.7
    samples = mean + sigma * rng.normal(size=(160_000, 4))
    probabilities = [0.10, 0.30, 0.50, 0.75, 0.90]
    for rank in (1, 2, 3, 4):
        columns = basis[:, :rank]
        projector = columns @ columns.T
        lam = mean @ projector @ mean / sigma**2
        law = ncx2(rank, lam)
        np.testing.assert_allclose(law.mean(), rank + lam)
        np.testing.assert_allclose(law.var(), 2 * rank + 4 * lam)
        quadratic = np.einsum("ij,jk,ik->i", samples, projector, samples) / sigma**2
        for prob in probabilities:
            observed = np.mean(quadratic <= law.ppf(prob))
            assert abs(observed - prob) < 0.005, (rank, prob, observed)
    # Ranks alone cannot identify a chi-squared law. Compare the MGF
    # determinant polynomial at rational arguments without numerical error.
    for eigenvalues in ((1, 1), (0, 1, 1), (2, 1), (-1, 1), (Fraction(1, 2), 1)):
        rank = sum(a != 0 for a in eigenvalues)
        points = [Fraction(i, 17) for i in range(rank + 1)]
        matches = True
        for t in points:
            determinant = Fraction(1)
            for a in eigenvalues:
                determinant *= 1 - 2 * t * a
            matches &= determinant == (1 - 2 * t) ** rank
        assert matches == all(a in (0, 1) for a in eigenvalues)
    print("Four projection ranks match 20 reference distribution quantiles.")
    print("Five rational spectra distinguish projections from other symmetric matrices.")


def check_gls():
    rng = np.random.default_rng(10593)
    sigma = 2.3
    mean = 7.0
    for rho in (-0.5, 0.0, 0.75):
        covariance = np.array([[1, rho], [rho, 1]])
        precision = np.linalg.inv(covariance)
        samples = mean + sigma * rng.normal(size=(140_000, 2)) @ np.linalg.cholesky(covariance).T
        ones = np.ones(2)
        fitted = (samples @ precision @ ones) / (ones @ precision @ ones)
        residual = samples - fitted[:, None]
        raw = np.einsum("ij,ij->i", residual, residual) / sigma**2
        weighted = np.einsum("ij,jk,ik->i", residual, precision, residual) / sigma**2
        np.testing.assert_allclose(raw, (1 - rho) * weighted, atol=1e-12)
        for probability in (0.10, 0.50, 0.90):
            assert abs(np.mean(weighted <= chi2.ppf(probability, 1)) - probability) < 0.005
        assert abs(raw.mean() - (1 - rho)) < 0.012
    print("Weighted GLS residuals match chi-squared quantiles at three correlations.")


if __name__ == "__main__":
    check_projection()
    check_gls()
