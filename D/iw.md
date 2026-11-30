---
layout: definition
mathjax: true

author: "OpenAI Codex for apolmig"
date: 2026-11-30 10:49:00

title: "Importance sampling and importance weights"
chapter: "General Theorems"
section: "Machine learning"
topic: "Importance sampling"
definition: "Importance sampling and importance weights"

sources:
  - authors: "Art B. Owen"
    year: 2013
    title: "Importance sampling"
    in: "Monte Carlo theory, methods and examples"
    pages: "chapter 9, sections 9.1-9.2"
    url: "https://artowen.su.domains/mc/Ch-var-is.pdf"

def_id: "D258"
shortcut: "iw"
username: "apolmig"
---


**Definition:** Importance sampling estimates an expectation under a target density $p$ using draws from a proposal density $q$. Both densities use the same reference measure, which can also be counting measure for discrete data. Assume the proposal gives positive density almost everywhere that the target does. The importance weight at a draw $X$ is $w(X)=p(X)/q(X)$. For every function $h$ with finite absolute [expectation](/D/mean) under $p$,

$$ \label{eq:iw-change}
\mathrm{E}_q[w(X)h(X)]=\int_{\{q>0\}}h(x)p(x)\,\mathrm{d}x=\mathrm{E}_p[h(X)].
$$

When the target is known only up to a positive constant, write $p=f/Z$ and use the weights $f(X)/q(X)$. Dividing each sampled weight by the sum of the weights cancels $Z$. The resulting weighted average is the [self-normalized importance sampling estimator](/P/is-snis).
