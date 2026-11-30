# Numerical checks for eighteen submitted proofs and two further corrections

These scripts reproduce the calculations cited in seven contributions to *The Book of Statistical Proofs* and two additional results prepared on separate branches of this fork. Each pull request contains the mathematical argument. The scripts check examples, identities and limiting behavior using separate calculations.

To reproduce the results, use Python 3.12 in a virtual environment and clone the branch that holds the checks.

```sh
git clone --depth 1 --branch research/november-support-checks https://github.com/apolmig/StatProofBook.github.io.git statproof-checks
cd statproof-checks
python -m pip install -r verification/requirements.txt
python verification/run.py
```

The checks run on a CPU and use no network access after installation. The final line reports how many scripts passed. Each file in `verification/checks` also runs on its own. Simulations use fixed seeds and check their results against tolerances stated in the code.

| Proofs | What the scripts check |
| --- | --- |
| [Birthday collisions and coupon collection](https://github.com/StatProofBook/StatProofBook.github.io/pull/352) | Enumerate all small draw sequences for the birthday problem. Solve a first-step equation on subsets of coupons for the expected collection time. |
| [Akaike information criterion and Wilks' theorem](https://github.com/StatProofBook/StatProofBook.github.io/pull/353) | Calculate the expected deviance gap for normal and exponential samples. Solve nine constrained Gaussian fits exactly. Check profile-interval coverage, a binomial likelihood ratio and a curved Gaussian null. |
| [Cochran's theorem, a prediction interval and uniqueness of moment-generating functions](https://github.com/StatProofBook/StatProofBook.github.io/pull/354) | Check orthogonal decompositions with rational matrices and measure new-response coverage across nine designs. Compare smoothed densities with Fourier integrals, distinguish lognormal laws with equal moments and evaluate three rectangular matrix-normal identities exactly. |
| [Conjugate priors and the mean-field coordinate update](https://github.com/StatProofBook/StatProofBook.github.io/pull/355) | Integrate prior kernels in four exponential families and test posterior updates at the boundary. Compare coordinate updates with constrained optimization and six small exact posteriors with both integration and enumeration. |
| [Binomial entropy and the variance of sums](https://github.com/StatProofBook/StatProofBook.github.io/pull/356) | Check finite-sample moments, differentiate the asymptotic coefficient symbolically, compare with exact-mass entropy, and convolve binomial laws to check variance and equality conditions. |
| [Strong law of large numbers](https://github.com/StatProofBook/StatProofBook.github.io/pull/357) | Check truncation and geometric estimates with rational arithmetic, variance addition under pairwise independence, and the bounds for an integrable distribution with infinite variance. |
| [Gaussian entropy, Deming regression and four probability results](https://github.com/StatProofBook/StatProofBook.github.io/pull/358) | Integrate standardized densities, perturb the Gaussian while preserving the moments, and fit Deming lines by eigendecomposition and numerical optimization. Check a sharp conditional probability bound, normal sample variance, Erlang waiting times and Poisson exposures. |

Two additional check scripts cover the [Gaussian projection and weighted residual sums](https://github.com/apolmig/StatProofBook.github.io/tree/research/gaussian-projection) and the [effect of missing target support in posterior reweighting](https://github.com/apolmig/StatProofBook.github.io/tree/research/importance-support). The corresponding corrections are available on this fork for later consideration.

OpenAI Codex prepared these scripts for [@apolmig](https://github.com/apolmig).
