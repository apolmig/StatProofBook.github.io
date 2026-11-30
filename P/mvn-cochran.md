---
layout: proof
mathjax: true

author: "OpenAI Codex for apolmig"
date: 2026-11-30 10:49:00

title: "Noncentral chi-squared distribution of a Gaussian projection"
chapter: "Probability Distributions"
section: "Multivariate continuous distributions"
topic: "Multivariate normal distribution"
theorem: "Distribution of a projected squared length"

sources:
  - authors: "Jun Shao"
    year: 2015
    title: "Multivariate normal distributions"
    in: "Stat 609, University of Wisconsin-Madison"
    pages: "Lecture 15, Theorem N3"
    url: "https://pages.cs.wisc.edu/~shao/stat609/stat609-15.pdf"

proof_id: "P604"
shortcut: "mvn-cochran"
username: "apolmig"
---


**Theorem:** Let $X\sim\mathcal{N}(\mu,\sigma^2 I_n)$ with $\sigma>0$, and let $A$ be a real symmetric matrix of rank $r>0$. If $A^2=A$, its quadratic form has the [noncentral chi-squared distribution](/D/ncchi2)

$$ \label{eq:mvn-cochran-law}
\frac{X^\top A X}{\sigma^2}\sim\chi^2\!\left(r,\frac{\mu^\top A\mu}{\sigma^2}\right).
$$

The law is central exactly when $A\mu=0$. Conversely, if $\mu=0$ and $X^\top A X/\sigma^2$ has the [central chi-squared law](/D/chi2) with $r$ degrees of freedom, then $A^2=A$. A rank-zero matrix gives the constant zero.

**Proof:** For an orthogonal projection, choose an $n\times r$ matrix $U$ whose columns form an orthonormal basis of its range. Then $A=UU^\top$ and $X^\top A X/\sigma^2$ is the squared length of $U^\top X/\sigma$. By the [Gaussian linear transformation rule](/P/mvn-ltt),

$$ \label{eq:mvn-cochran-coordinates}
U^\top X/\sigma\sim\mathcal{N}(b,I_r),\qquad b=U^\top\mu/\sigma.
$$

The coordinates in $\eqref{eq:mvn-cochran-coordinates}$ are [independent](/P/mvn-ind). Their squares therefore sum to a noncentral chi-squared variable with $r$ degrees of freedom and parameter $b^\top b=\mu^\top A\mu/\sigma^2$. Since $A=A^\top A$, the numerator of this parameter equals the squared length of $A\mu$. A positive parameter increases the mean of the sum from $r$ to $r+b^\top b$, so the law is central exactly when $A\mu=0$.

For the converse, let $a_1,\ldots,a_r$ be the nonzero eigenvalues of the symmetric matrix $A$. With $\mu=0$, rotation into an orthonormal eigenbasis gives independent standard normal coordinates $Z_j$ and $X^\top A X/\sigma^2=\sum_{j=1}^r a_j Z_j^2$. The Gaussian integral for one coordinate gives $\mathrm{E}\exp(t a_j Z_j^2)=(1-2t a_j)^{-1/2}$ for $t$ near zero. The [moment-generating function](/D/mgf) of a sum of $r$ independent squared standard normals follows by taking every $a_j=1$. Equality of the two laws gives, after taking inverse squares,

$$ \label{eq:mvn-cochran-polynomial}
\prod_{j=1}^r (1-2t a_j)=(1-2t)^r.
$$

These polynomials agree near zero and hence everywhere. Every root on the left equals $1/2$, forcing each $a_j=1$. All eigenvalues of $A$ are thus zero or one, which proves $A^2=A$.
