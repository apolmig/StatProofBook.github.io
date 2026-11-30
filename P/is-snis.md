---
layout: proof
mathjax: true

author: "OpenAI Codex for apolmig"
date: 2026-11-30 10:49:00

title: "Almost-sure limit of self-normalized importance sampling"
chapter: "General Theorems"
section: "Machine learning"
topic: "Importance sampling"
theorem: "Strong consistency and the effect of incomplete support"

sources:
  - authors: "Art B. Owen"
    year: 2013
    title: "Importance sampling"
    in: "Monte Carlo theory, methods and examples"
    pages: "chapter 9, section 9.2, Theorem 9.2"
    url: "https://artowen.su.domains/mc/Ch-var-is.pdf"

proof_id: "P605"
shortcut: "is-snis"
username: "apolmig"
---


**Theorem:** Let $p=f/Z$ be a target density, where $f\geq 0$ and $0<Z=\int f(x)\,\mathrm{d}x<\infty$. Let $q$ be a proposal density with respect to the same measure, and write $S=\lbrace x:q(x)>0\rbrace$. Suppose $p$ gives positive probability to $S$ and $h$ has finite absolute expectation under $p$. Take identically distributed, pairwise independent draws $X_i$ from $q$. Use the unnormalized [importance weights](/D/iw) $w_i=f(X_i)/q(X_i)$.

Almost surely, the sum of the weights is positive for all sufficiently large $n$, and the self-normalized estimator satisfies

$$ \label{eq:is-snis-limit}
\lim_{n\to\infty}
\frac{\sum_{i=1}^n w_i h(X_i)}{\sum_{i=1}^n w_i}
=\frac{\int_S h(x)f(x)\,\mathrm{d}x}{\int_S f(x)\,\mathrm{d}x}
=\mathrm{E}_p[h(X)\mid X\in S].
$$

In particular, if $p$ gives probability one to $S$, the estimator converges to the full target expectation even when $Z$ is unknown.

**Proof:** Under $q$ the samples lie in $S$ almost surely. On this set the proposal density cancels in the expectations of the denominator and numerator terms:

$$ \label{eq:is-snis-means}
\mathrm{E}_q[w_i]=\int_S f(x)\,\mathrm{d}x,\qquad
\mathrm{E}_q[w_i h(X_i)]=\int_S h(x)f(x)\,\mathrm{d}x.
$$

The first integral is positive and at most $Z$. Replacing $h$ by its absolute value shows that the numerator terms are integrable as well. Applying a fixed measurable function to each draw preserves pairwise independence and identical distribution within each sequence. By the [strong law of large numbers](/P/mean-slln), the two sample averages converge to the quantities in $\eqref{eq:is-snis-means}$ on a common event of probability one. On this event the denominator average eventually exceeds half its positive limit. Division gives $\eqref{eq:is-snis-limit}$.

If $p$ assigns mass outside $S$, take $h$ to be the indicator of that omitted region. Its weighted estimate is zero whenever the denominator is positive, even though its target expectation is positive. The same loss of support can arise when [reweighting a full posterior to leave out an observation](/P/cv-loo).
