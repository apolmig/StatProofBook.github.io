---
layout: proof
mathjax: true

author: "Osvaldo Martin"
affiliation: "Aalto University"
e_mail: "aloctavodia@gmail.com"
date: 2026-11-24 09:29:00

title: "Leave-one-out posterior predictive density is harmonic mean of the likelihood"
chapter: "General Theorems"
section: "Machine learning"
topic: "Cross-validation"
theorem: "Leave-one-out predictive density"

sources:
  - authors: "Vehtari A, Mononen T, Tolvanen V, Sivula T, Winther O"
    year: 2016
    title: "Bayesian leave-one-out cross-validation approximations for Gaussian latent variable models"
    in: "Journal of Machine Learning Research"
    pages: "vol. 17, pp. 1-38, eq. 24"
    url: "https://jmlr.org/papers/v17/14-540.html"

proof_id: "P572"
shortcut: "cv-loo"
username: "aloctavodia"
---


**Theorem:** Let $y = \left\lbrace y_1, \ldots, y_n \right\rbrace$ be a [data set](/D/data) and let $y_i$ be the observation that is left out in the $i$-th cross-validation fold, with $y_{\neg i} = y \setminus \left\lbrace y_i \right\rbrace$. Assume a [generative model](/D/gm) with [model parameters](/D/para) $\theta$, [likelihood function](/D/lf) $p(y \vert \theta)$ and [prior distribution](/D/prior) $p(\theta)$, and assume that the observations are [conditionally independent](/D/ind-cond) given $\theta$. Let the marginal likelihoods $p(y)$ and $p(y_{\neg i})$ be finite and positive. Assume $0<p(y_i\vert\theta)<\infty$ almost surely under the leave-one-out posterior $p(\theta\vert y_{\neg i})$. Then, the leave-one-out [posterior predictive density](/D/post-pred) of the left-out observation is the harmonic mean of its likelihood with respect to the full posterior distribution:

$$ \label{eq:lpd-hm}
p(y_i \vert y_{\neg i}) = \frac{1}{\mathrm{E}_{\theta \vert y}\!\left[ \frac{1}{p(y_i \vert \theta)} \right]} \; .
$$


**Proof:** By [the definition of conditional probability](/D/prob-cond), the leave-one-out predictive density is the ratio of the marginal likelihoods

$$ \label{eq:lpd-def}
p(y_i \vert y_{\neg i}) = \frac{p(y_i, y_{\neg i})}{p(y_{\neg i})} = \frac{p(y)}{p(y_{\neg i})} \; .
$$

The [marginal likelihood](/D/ml) of the remaining observations is obtained by marginalizing over the model parameters

$$ \label{eq:ml-loo}
p(y_{\neg i}) = \int p(y_{\neg i} \vert \theta) \, p(\theta) \, \mathrm{d}\theta \; .
$$

Because the observations are [conditionally independent](/D/ind-cond) given $\theta$, the likelihood factorizes as $p(y \vert \theta) = p(y_i \vert \theta) \, p(y_{\neg i} \vert \theta)$, and the positivity assumption permits division by the held-out likelihood in $\eqref{eq:ml-loo}$. Thus

$$ \label{eq:ml-loo-fact}
p(y_{\neg i}) = \int \frac{1}{p(y_i \vert \theta)} \, p(y \vert \theta) \, p(\theta) \, \mathrm{d}\theta \; .
$$

By [Bayes' theorem](/P/bayes-th), $p(y \vert \theta) \, p(\theta) = p(\theta \vert y) \, p(y)$, and since $p(y)$ does not depend on $\theta$, it can be taken out of the integral

$$ \label{eq:ml-loo-post}
p(y_{\neg i}) = p(y) \int \frac{1}{p(y_i \vert \theta)} \, p(\theta \vert y) \, \mathrm{d}\theta = p(y) \, \mathrm{E}_{\theta \vert y}\!\left[ \frac{1}{p(y_i \vert \theta)} \right] \; .
$$

Inserting \eqref{eq:ml-loo-post} into \eqref{eq:lpd-def}, the marginal likelihood $p(y)$ cancels out

$$
p(y_i \vert y_{\neg i}) = \frac{1}{\mathrm{E}_{\theta \vert y}\!\left[ \frac{1}{p(y_i \vert \theta)} \right]} \; ,
$$

which proves $\eqref{eq:lpd-hm}$.

If the held-out likelihood can vanish, set $L(\theta)=p(y_i\vert\theta)$ and $S=\lbrace\theta:L(\theta)>0\rbrace$, still assuming $L$ finite almost surely under the leave-one-out posterior. The full posterior gives $S$ probability one. Integrating only over $S$, where the reciprocal is defined, yields the more general identity

$$ \label{eq:lpd-support}
\mathrm{E}_{\theta\vert y}\!\left[\frac{1}{L(\theta)}\right]
=\int_S\frac{p(\theta\vert y_{\neg i})}{p(y_i\vert y_{\neg i})}\,\mathrm{d}\theta
=\frac{\Pr(\theta\in S\mid y_{\neg i})}{p(y_i\vert y_{\neg i})}.
$$

For example, give $\theta=0$ and $\theta=1$ equal prior probabilities and observe a single deterministic measurement $y=\theta=1$. Its leave-one-out predictive probability is $1/2$. Under the full posterior the likelihood is always one, so its harmonic mean is one. Equation $\eqref{eq:lpd-support}$ accounts for the missing half of the prior mass.