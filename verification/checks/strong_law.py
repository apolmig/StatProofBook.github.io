"""Exact checks of the estimates and independence assumptions in the strong-law proof."""

from fractions import Fraction as F
from math import ceil, floor


def geometric_subsequences():
    checked = 0
    for ratio in (F(101, 100), F(11, 10), F(5, 4), F(3, 2), F(2), F(5, 2), F(3)):
        powers = [ratio**k for k in range(1, 86)]
        indices = [floor(power) for power in powers]
        assert all(n >= p / 2 for n, p in zip(indices, powers))
        for threshold in (1, 2, 3, 4, 7, 11, 29, 43, 103):
            observed = sum(F(1, n*n) for n in indices if n >= threshold)
            first = 1
            while ratio**first < threshold:
                first += 1
            geometric_tail = ratio**(-2*first) / (1-ratio**-2)
            assert observed <= 4*geometric_tail <= 4 / ((1-ratio**-2)*threshold**2)
            checked += 1
    return checked


def atom_bounds():
    values = [F(i, 8) for i in range(201)] + [F(1, 1000), F(101), F(400)]
    for value in values:
        start = max(1, ceil(value))
        end = start + 75
        observed = sum(F(1, n*n) for n in range(start, end+1))
        # The uncomputed infinite tail is at most the integral from end to infinity.
        assert value**2*(observed + F(1, end)) <= 2*value
        truncations = sum(1 for n in range(1, start+1) if value > n)
        assert truncations <= value
    return len(values)


def pairwise_independent_sums():
    checked = 0
    for prime in (3, 5, 7, 11, 13, 17):
        pairs = [(u, v) for u in range(prime) for v in range(prime)]
        count = prime**2
        for i in range(prime):
            for j in range(i + 1, prime):
                mapped = {((u+i*v) % prime, (u+j*v) % prime) for u, v in pairs}
                assert len(mapped) == count
        # All three coordinates vanish exactly when u=v=0, not with probability 1/p^3.
        triple = sum(1 for u, v in pairs if u == (u+v) % prime == (u+2*v) % prime == 0)
        assert F(triple, count) == F(1, prime**2) and F(triple, count) != F(1, prime**3)
        for sign in (1, -1):
            partial_sums = [0]*count
            sum_variances = F(0)
            for i in range(1, prime+1):
                values = [max(0, sign*(2*((u+i*v) % prime) - prime)) for u, v in pairs]
                truncated = [a if a <= i else 0 for a in values]
                mean = F(sum(truncated), count)
                sum_variances += F(sum(a*a for a in truncated), count) - mean**2
                partial_sums = [a+b for a, b in zip(partial_sums, truncated)]
                variance = F(sum(a*a for a in partial_sums), count) - F(sum(partial_sums), count)**2
                assert variance == sum_variances
                checked += 1
    return checked


def infinite_variance_law():
    # P(X >= m)=2/[m(m+1)], so E[X]=2 and E[X^2] diverges like a harmonic series.
    cutoff = 200
    def tail(m):
        return F(2, m*(m+1))
    assert sum(tail(m) for m in range(1, cutoff+1)) + F(2, cutoff+1) == 2
    weights = [tail(m)-tail(m+1) for m in range(1, cutoff+1)]
    assert sum(weights) + tail(cutoff+1) == 1
    assert sum(tail(i+1) for i in range(1, cutoff+1)) < 2
    partial_series = F(0)
    second_moment = F(0)
    for i, probability in enumerate(weights, 1):
        second_moment += i*i*probability
        partial_series += second_moment / i**2
        assert partial_series <= 4
        if i >= 3:
            assert i*i*probability >= F(1, i)
    return cutoff


if __name__ == '__main__':
    print(f'{geometric_subsequences()} geometric tail comparisons')
    print(f'{atom_bounds()} exact truncation and second-moment bounds')
    print(f'{pairwise_independent_sums()} variance identities from six pairwise-independent families')
    print(f'{infinite_variance_law()} cutoff levels in an integrable, infinite-variance distribution')
