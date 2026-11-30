"""Check the variance identity using exact probability mass functions."""

from fractions import Fraction
from itertools import product
from math import comb


def binomial_mass(n, p):
    return [comb(n, k) * p**k * (1 - p) ** (n - k) for k in range(n + 1)]


def convolve(a, b):
    mass = [Fraction(0)] * (len(a) + len(b) - 1)
    for i, x in enumerate(a):
        for j, y in enumerate(b):
            mass[i + j] += x * y
    return mass


def moments(mass):
    assert sum(mass) == 1
    mean = sum(k * m for k, m in enumerate(mass))
    return mean, sum((k - mean) ** 2 * m for k, m in enumerate(mass))


def check_case(sizes, probabilities):
    total = sum(sizes)
    mean_p = sum(n * p for n, p in zip(sizes, probabilities)) / total
    grouped = [Fraction(1)]
    for size, probability in zip(sizes, probabilities):
        grouped = convolve(grouped, binomial_mass(size, probability))
    pooled = binomial_mass(total, mean_p)
    group_mean, group_variance = moments(grouped)
    pool_mean, pool_variance = moments(pooled)
    difference = sum(n * (p - mean_p) ** 2 for n, p in zip(sizes, probabilities))
    assert group_mean == pool_mean
    assert pool_variance - group_variance == difference
    all_same = all(p == mean_p for n, p in zip(sizes, probabilities) if n)
    assert (difference == 0) == all_same == (grouped == pooled)


if __name__ == "__main__":
    grid = tuple(Fraction(i, 4) for i in range(5))
    count = 0
    for sizes in product(range(4), repeat=2):
        if sum(sizes):
            for probabilities in product(grid, repeat=2):
                check_case(sizes, probabilities)
                count += 1
    for sizes in ((1, 2, 4), (3, 0, 2), (2, 2, 2)):
        for probabilities in product(grid, repeat=3):
            check_case(sizes, probabilities)
            count += 1
    print(f"Verified exact masses, means, variances and equality conditions for {count} grouped distributions.")
