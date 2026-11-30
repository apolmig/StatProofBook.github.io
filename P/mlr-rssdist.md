---
layout: proof
mathjax: true

author: "Joram Soch"
affiliation: "BCCN Berlin"
e_mail: "joram.soch@bccn-berlin.de"
date: 2022-12-13 07:08:00

title: "Distribution of residual sum of squares in multiple linear regression with weighted least squares"
chapter: "Statistical Models"
section: "Univariate normal data"
topic: "Multiple linear regression"
theorem: "Distribution of residual sum of squares"

sources:
  - authors: "Koch, Karl-Rudolf"
    year: 2007
    title: "Estimation of the Variance Factor in Traditional Statistics"
    in: "Introduction to Bayesian Statistics"
    pages: "Springer, Berlin/Heidelberg, 2007, ch. 4.2.3, eq. 4.37"
    url: "https://www.springer.com/de/book/9783540727231"
    doi: "10.1007/978-3-540-72726-2"
  - authors: "Penny, William"
    year: 2006
    title: "Estimating error variance"
    in: "Mathematics for Brain Imaging"
    pages: "ch. 2.2, pp. 49-51, eqs. 2.4-2.8"
    url: "https://ueapsylabs.co.uk/sites/wpenny/mbi/mbi_course.pdf"
  - authors: "Wikipedia"
    year: 2022
    title: "Ordinary least squares"
    in: "Wikipedia, the free encyclopedia"
    pages: "retrieved on 2022-12-13"
    url: "https://en.wikipedia.org/wiki/Ordinary_least_squares#Estimation"
  - authors: "ocram"
    year: 2022
    title: "Why is RSS distributed chi square times n-p?"
    in: "StackExchange CrossValidated"
    pages: "retrieved on 2022-12-21"
    url: "https://stats.stackexchange.com/a/20230"

proof_id: "P390"
shortcut: "mlr-rssdist"
username: "JoramSoch"
---


**Theorem:** Assume a [linear regression model](/D/mlr) with correlated observations

$$ \label{eq:mlr}
y = X\beta + \varepsilon, \; \varepsilon \sim \mathcal{N}(0, \sigma^2 V)
$$

where $V$ is positive definite, $\sigma>0$ and the $n\times p$ design matrix $X$ has full column rank with $0<p<n$. Let $\hat{\beta}$ be the [weighted least-squares estimate](/P/mlr-wls) and let $\hat{\varepsilon}=y-X\hat{\beta}$ denote the residuals in the original coordinates. The weighted residual sum of squares has the distribution

$$ \label{eq:mlr-rss-dist}
\frac{\hat{\varepsilon}^\mathrm{T} V^{-1} \hat{\varepsilon}}{\sigma^2} \sim \chi^2(n-p).
$$

For $V=I_n$ the numerator is the ordinary [residual sum of squares](/D/rss).


**Proof:** Consider an $n \times n$ square matrix $W$, such that

$$ \label{eq:W-def}
W V W^\mathrm{T} = I_n \; .
$$

This implies $W^\mathrm{T}W=V^{-1}$. Then, left-multiplying the regression model in \eqref{eq:mlr} with $W$ gives

$$ \label{eq:mlr-W-s1}
Wy = WX\beta + W\varepsilon, \; W\varepsilon \sim \mathcal{N}(0, \sigma^2 W V W^\mathrm{T})
$$

which can be rewritten as

$$ \label{eq:mlr-W-s2}
\tilde{y} = \tilde{X}\beta + \tilde{\varepsilon}, \; \tilde{\varepsilon} \sim \mathcal{N}(0, \sigma^2 I_n)
$$

where $\tilde{y} = Wy$, $\tilde{X} = WX$ and $\tilde{\varepsilon} = W\varepsilon$. This [implies the distribution](/P/mvn-ltt)

$$ \label{eq:y-tilde-dist}
\tilde{y} \sim \mathcal{N}(\tilde{X} \beta, \sigma^2 I_n) \; .
$$

For a symmetric idempotent matrix $A$ of positive rank, the [Gaussian projection theorem](/P/mvn-cochran) gives the [noncentral chi-squared law](/D/ncchi2)

$$ \label{eq:mvn-cochran}
x \sim \mathcal{N}(\mu,\sigma^2 I_n)
\quad\Rightarrow\quad
\frac{x^\mathrm{T} A x}{\sigma^2}\sim
\chi^2\!\left(\mathrm{rk}(A),\frac{\mu^\mathrm{T}A\mu}{\sigma^2}\right).
$$

[Least squares in the transformed coordinates](/P/mlr-mat) gives the fitted-value projector $\tilde{P}=\tilde{X}(\tilde{X}^\mathrm{T}\tilde{X})^{-1}\tilde{X}^\mathrm{T}$ and the residual projector $\tilde{R}=I_n-\tilde{P}$. In particular, the residual vector in these coordinates is

$$ \label{eq:rss-y-s1}
W\hat{\varepsilon}=W(y-X\hat{\beta})=\tilde{y}-\tilde{X}\hat{\beta}
=\tilde{R}\tilde{y}.
$$

Taking squared lengths gives

$$ \label{eq:rss-y-s2}
\hat{\varepsilon}^\mathrm{T} V^{-1}\hat{\varepsilon}
=(W\hat{\varepsilon})^\mathrm{T}(W\hat{\varepsilon})
=\tilde{y}^\mathrm{T}\tilde{R}^\mathrm{T}\tilde{R}\tilde{y}.
$$

Since $\tilde{R}$ is [symmetric](/P/mlr-symm) and [idempotent](/P/mlr-idem), this reduces to

$$ \label{eq:rss-y-s3}
\frac{\hat{\varepsilon}^\mathrm{T} V^{-1}\hat{\varepsilon}}{\sigma^2}
=\frac{\tilde{y}^\mathrm{T}\tilde{R}\tilde{y}}{\sigma^2}.
$$

The columns of $\tilde{X}$ span a space of dimension $p$. The residual projector maps onto its orthogonal complement and annihilates every column of $\tilde{X}$. Thus

$$ \label{eq:R-rk-tr}
\mathrm{rk}(\tilde{R})=n-p,\qquad \tilde{R}\tilde{X}\beta=0.
$$

Applying $\eqref{eq:mvn-cochran}$ with the mean from $\eqref{eq:y-tilde-dist}$ gives

$$ \label{eq:rss-dist}
\frac{\tilde{y}^\mathrm{T}\tilde{R}\tilde{y}}{\sigma^2}
\sim\chi^2\!\left(n-p,\frac{(\tilde{X}\beta)^\mathrm{T}\tilde{R}\tilde{X}\beta}{\sigma^2}\right)
=\chi^2(n-p,0).
$$

By the [definition of the noncentral chi-squared distribution](/D/ncchi2), this is the central law, proving

$$ \label{eq:rss-dist-qed}
\frac{\hat{\varepsilon}^\mathrm{T} V^{-1}\hat{\varepsilon}}{\sigma^2}\sim\chi^2(n-p).
$$

The weight matters even for two observations. Take an intercept-only model and let $V$ have unit diagonal and off-diagonal entries $\rho$, with $-1<\rho<1$. The fitted intercept is the sample mean, so the unweighted sum of squares is $(y_1-y_2)^2/2$. Since $\mathrm{Var}(y_1-y_2)=2\sigma^2(1-\rho)$, dividing that sum by $\sigma^2$ gives $(1-\rho)$ times a $\chi^2(1)$ variable.
