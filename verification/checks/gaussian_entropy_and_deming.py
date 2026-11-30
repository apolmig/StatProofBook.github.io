"""Independent numerical checks of the entropy and measurement-error derivations."""

import math

import numpy as np
from numpy.testing import assert_allclose
from scipy import integrate, optimize, special, stats


def integral(fun, lo=-np.inf, hi=np.inf):
    return integrate.quad(fun, lo, hi, epsabs=2e-10, epsrel=2e-10, limit=200)[0]


def entropy_term(density):
    return -special.xlogy(density, density)


def check_entropy():
    normal_entropy = 0.5 * math.log(2 * math.pi * math.e)
    laws = [
        ("Gaussian", stats.norm().pdf, -np.inf, np.inf),
        ("uniform", stats.uniform(-math.sqrt(3), 2*math.sqrt(3)).pdf, -math.sqrt(3), math.sqrt(3)),
        ("Laplace", stats.laplace(scale=1/math.sqrt(2)).pdf, -np.inf, np.inf),
        ("exponential", stats.expon(loc=-1).pdf, -1, np.inf),
        ("logistic", stats.logistic(scale=math.sqrt(3)/math.pi).pdf, -np.inf, np.inf),
        ("Student", stats.t(df=5, scale=math.sqrt(3/5)).pdf, -np.inf, np.inf),
    ]
    for offset in (0.3, 0.65, 0.85, 0.97):
        width = math.sqrt(1 - offset**2)
        left, right = stats.norm(-offset, width), stats.norm(offset, width)
        def mixture(x, left=left, right=right):
            return (left.pdf(x) + right.pdf(x)) / 2
        laws.append(("mixture", mixture, -np.inf, np.inf))

    for name, pdf, lo, hi in laws:
        moments = [integral(lambda x: x**power * pdf(x), lo, hi) for power in (0, 1, 2)]
        assert_allclose(moments, [1, 0, 1], atol=2e-8)
        observed = integral(lambda x: entropy_term(pdf(x)), lo, hi)
        if name == "Gaussian":
            assert_allclose(observed, normal_entropy, atol=2e-10)
        else:
            assert observed < normal_entropy - 1e-8, (name, observed)

    def p4(x):
        return (35*x**4 - 30*x*x + 3) / 8

    g = stats.norm().pdf
    for power in (0, 1, 2):
        assert abs(integral(lambda x: x**power * p4(x), -1, 1)) < 1e-13
    assert abs(integral(lambda x: (-1-math.log(g(x))) * p4(x), -1, 1)) < 1e-12
    for step in [i/100 for i in range(-18, 19) if i]:
        change = integral(lambda x: entropy_term(g(x)+step*p4(x))-entropy_term(g(x)), -1, 1)
        assert change < 0

    for mean, sd in ((-7, 0.13), (2.25, 4.2), (1000, 2.5)):
        def scaled_entropy(z):
            return sd * entropy_term(stats.norm.pdf(z)/sd)
        assert_allclose(integral(scaled_entropy), 0.5*math.log(2*math.pi*math.e*sd**2))
        # Evaluate the three constraint multipliers in the original coordinates.
        for z in (-2.1, -1, 0, 0.75, 1.8):
            x = mean + sd*z
            assert_allclose(-1-stats.norm.logpdf(x, mean, sd),
                            -1+math.log(sd*math.sqrt(2*math.pi))+0.5*z*z, atol=2e-12)

    print(f"Entropy checked in {len(laws)} continuous laws, 36 moment-preserving perturbations and 3 changes of location and scale.")


def deming(x, y, ratio):
    xx, yy = x - np.mean(x), y - np.mean(y)
    sxx, sxy, syy = xx @ xx, xx @ yy, yy @ yy
    delta = syy - ratio*sxx
    root = math.hypot(delta, 2*math.sqrt(ratio)*sxy)
    slope = (delta+root)/(2*sxy) if delta >= 0 else 2*ratio*sxy/(root-delta)
    intercept = np.mean(y) - slope*np.mean(x)
    inputs = (ratio*x + slope*(y-intercept)) / (ratio+slope*slope)
    objective = sum((x-inputs)**2 + (y-intercept-slope*inputs)**2/ratio)
    return slope, intercept, inputs, objective


def check_deming():
    rng = np.random.default_rng(20261130)
    n_geometric = n_joint = 0
    for index in range(24):
        x = rng.normal(size=7)
        y = (1 if index % 2 else -1)*(x + rng.normal(scale=0.6, size=7)) + index/5
        for ratio in (0.04, 0.3, 1.0, 3.0, 25.0):
            slope, intercept, inputs, objective = deming(x, y, ratio)
            # The orthogonal fit after rescaling the second coordinate is independent
            # of the quadratic-formula calculation and includes vertical directions.
            coordinates = np.column_stack((x-x.mean(), (y-y.mean())/math.sqrt(ratio)))
            evals, evecs = np.linalg.eigh(coordinates.T @ coordinates)
            direction = evecs[:, 1]
            assert_allclose(slope, math.sqrt(ratio)*direction[1]/direction[0], rtol=1e-9)
            assert_allclose(objective, evals[0], rtol=2e-9, atol=1e-11)
            inverse, reverse_intercept, _, _ = deming(y, x, 1/ratio)
            assert_allclose([slope*inverse, intercept+slope*reverse_intercept], [1, 0], atol=1e-9)
            residual = (y-intercept-slope*x)
            assert_allclose(objective, residual@residual/(ratio+slope*slope), atol=1e-9)
            best_scale = objective/(2*len(x))
            def loglik(scale):
                return -len(x)*math.log(2*math.pi*scale*math.sqrt(ratio)) - objective/(2*scale)
            assert all(loglik(best_scale) > loglik(best_scale*k) for k in (0.5, 0.9, 1.1, 2))
            n_geometric += 1
            if index < 6:
                def differences(params):
                    a, b, *latent = params
                    latent = np.asarray(latent)
                    return np.r_[x-latent, (y-a-b*latent)/math.sqrt(ratio)]
                fit = optimize.least_squares(differences, np.r_[np.mean(y), np.sign(slope), x],
                                             ftol=1e-13, xtol=1e-13, gtol=1e-13, max_nfev=1000)
                assert fit.success
                assert_allclose(fit.x, np.r_[intercept, slope, inputs], rtol=2e-6, atol=2e-6)
                n_joint += 1
    # Orthogonal axes in the scatter matrix target zero covariance exactly.
    for ratio in (0.25, 1, 4):
        for syy in (ratio/2, ratio, 2*ratio):
            profile = lambda b: (syy+b*b)/(ratio+b*b)
            row = [profile(t) for t in (0, 1, 2, 100)]
            if syy < ratio:
                assert row == sorted(row) and row[0] < row[-1]
            elif syy > ratio:
                assert row == sorted(row, reverse=True) and row[-1] > 1
            else:
                assert_allclose(row, np.ones(4))
    x = np.array([-2.0, 0, 1, 3])
    for ratio in (0.25, 1, 9):
        slope, intercept, latent, criterion = deming(x, 3-2*x, ratio)
        assert_allclose([slope, intercept, criterion], [-2, 3, 0], atol=1e-12)
        assert_allclose(x, latent, atol=1e-12)
    print(f"Deming checked against {n_geometric} eigenvalue fits, {n_joint} joint nonlinear fits, 9 zero-covariance cases and 3 exact lines.")


if __name__ == "__main__":
    check_entropy()
    check_deming()
