"""Check the coordinate optimum and a random-effects model against exact posteriors."""

from itertools import product

import numpy as np
from scipy.integrate import quad
from scipy.optimize import minimize
from scipy.special import betaln, digamma, logsumexp, softmax, xlogy
from scipy.stats import beta


def check_discrete_updates():
    rng = np.random.default_rng(20261130)
    for _ in range(24):
        joint = rng.uniform(0.03, 1, size=(4, 3))
        joint /= joint.sum()
        fixed = rng.dirichlet(np.ones(3))
        previous = rng.dirichlet(np.ones(4))

        def free_energy(q):
            mass = q[:, None] * fixed
            return np.sum(mass * np.log(joint) - xlogy(mass, mass))

        optimum = softmax(np.log(joint) @ fixed)
        improvement = free_energy(optimum) - free_energy(previous)
        discrepancy = np.sum(previous * np.log(previous / optimum))
        np.testing.assert_allclose(improvement, discrepancy, rtol=1e-11, atol=1e-13)
        numeric = minimize(lambda q: -free_energy(q), np.full(4, 0.25), method="SLSQP",
                           constraints={"type": "eq", "fun": lambda q: q.sum()-1},
                           bounds=[(1e-10, 1)]*4, options={"ftol": 1e-13, "maxiter": 100})
        assert numeric.success, numeric.message
        np.testing.assert_allclose(numeric.x, optimum, rtol=1e-5, atol=1e-7)
    print("24 coordinate updates match constrained optimization and the exact free-energy gain.")


def exact_frequency_moments(likelihood, prior):
    n = len(likelihood)
    # Integrate the exact likelihood times the beta prior over frequency r.
    def density(r):
        return beta.pdf(r, *prior) * np.prod(likelihood[:, 0]*r + likelihood[:, 1]*(1-r))

    moments = np.array([quad(lambda r: r**j*density(r), 0, 1, epsabs=1e-13)[0]
                        for j in (0, 1, 2)])
    by_integration = moments[1:] / moments[0]

    # Separately integrate out the frequency first and enumerate the label vectors.
    component_logs, component_moments = [], []
    for assignment in product((0, 1), repeat=n):
        count = np.bincount(assignment, minlength=2)
        a, b = prior + count
        log_emissions = np.log(likelihood[np.arange(n), assignment]).sum()
        component_logs.append(log_emissions + betaln(a, b) - betaln(*prior))
        component_moments.append([a/(a+b), a*(a+1)/((a+b)*(a+b+1))])
    assert abs(np.exp(logsumexp(component_logs))-moments[0]) < 1e-12
    np.testing.assert_allclose(softmax(component_logs) @ component_moments, by_integration, atol=1e-11)
    return by_integration, np.log(moments[0])


def fit_mean_field(likelihood, prior, log_evidence):
    alpha = prior.copy()
    responsibilities = np.full_like(likelihood, 0.5)

    def expected_log_frequency():
        return digamma(alpha) - digamma(alpha.sum())

    def free_energy():
        elog = expected_log_frequency()
        expected_log_emissions = np.sum(responsibilities*np.log(likelihood))
        expected_log_labels = responsibilities.sum(axis=0) @ elog
        expected_log_prior_minus_factor = (prior-alpha) @ elog + betaln(*alpha)-betaln(*prior)
        return (expected_log_emissions + expected_log_labels + expected_log_prior_minus_factor
                - xlogy(responsibilities, responsibilities).sum())

    objective = free_energy()
    for _ in range(1000):
        next_responsibilities = softmax(np.log(likelihood)+expected_log_frequency(), axis=1)
        difference = np.max(abs(next_responsibilities-responsibilities))
        responsibilities = next_responsibilities
        first = free_energy()
        alpha = prior + responsibilities.sum(axis=0)
        second = free_energy()
        assert objective <= first+1e-12 and first <= second+1e-12 and second <= log_evidence+1e-10
        np.testing.assert_allclose(alpha.sum(), prior.sum()+len(likelihood), atol=1e-12)
        objective = second
        if difference < 1e-13:
            return alpha
    raise AssertionError("The variational iteration did not converge.")


def check_model_frequencies():
    rng = np.random.default_rng(2048)
    cases = [(np.array([[0.4, 0.4]]), np.ones(2))]
    for n in (1, 2, 3, 4, 6):
        cases.append((rng.uniform(0.05, 0.95, (n, 2)), np.array([2., 3.])))
    for i, (likelihood, prior) in enumerate(cases):
        (mean, moment2), log_evidence = exact_frequency_moments(likelihood, prior)
        alpha = fit_mean_field(likelihood, prior, log_evidence)
        if i == 0:
            np.testing.assert_allclose(alpha, [1.5, 1.5], atol=1e-13)
            np.testing.assert_allclose(mean, 0.5, atol=1e-13)
            np.testing.assert_allclose(moment2-mean**2, 1/12, atol=1e-13)
            np.testing.assert_allclose(beta.var(*alpha), 1/16, atol=1e-13)
    print("Six exact posterior calculations agree by integration and label enumeration.")
    print("For one uninformative observation the exact variance is 1/12 and the variational variance is 1/16.")


if __name__ == "__main__":
    check_discrete_updates()
    check_model_frequencies()
