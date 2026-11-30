---
layout: definition
mathjax: true

author: "OpenAI Codex for apolmig"
date: 2026-11-30 10:49:00

title: "Noncentral chi-squared distribution with integer degrees of freedom"
chapter: "Probability Distributions"
section: "Univariate continuous distributions"
topic: "Chi-squared distribution"
definition: "Noncentral chi-squared distribution"

sources:
  - authors: "Jun Shao"
    year: 2015
    title: "Multivariate normal distributions"
    in: "Stat 609, University of Wisconsin-Madison"
    pages: "Lecture 15, Theorem N3"
    url: "https://pages.cs.wisc.edu/~shao/stat609/stat609-15.pdf"

def_id: "D257"
shortcut: "ncchi2"
username: "apolmig"
---


**Definition:** For a positive integer $r$ and $\lambda\geq 0$, let $Z_1,\ldots,Z_r$ be independent [standard normal variables](/D/snorm). The noncentral chi-squared distribution with $r$ degrees of freedom and noncentrality parameter $\lambda$, denoted by $\chi^2(r,\lambda)$, is the law of

$$ \label{eq:ncchi2-definition}
(Z_1+\sqrt{\lambda})^2+\sum_{j=2}^{r} Z_j^2 .
$$

Equivalently, the shift can be distributed among all coordinates. For any vector $b$ with $\sum_j b_j^2=\lambda$, the variable $\sum_j(Z_j+b_j)^2$ has this law. An orthogonal change of coordinates sends $b$ to $(\sqrt{\lambda},0,\ldots,0)$, preserves squared length, and [preserves the standard normal vector's distribution](/P/mvn-ltt). At $\lambda=0$, equation $\eqref{eq:ncchi2-definition}$ is the [central chi-squared distribution](/D/chi2).
