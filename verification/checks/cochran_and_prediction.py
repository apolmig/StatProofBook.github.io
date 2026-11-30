"""Independent numerical and exact checks for the two normal-model pages."""

import itertools
from fractions import Fraction

import numpy as np
from scipy.stats import t


def check_blocks():
    count = 0
    for size in (2, 3, 5, 7):
        identity = np.array(
            [[Fraction(i == j) for j in range(size)] for i in range(size)], dtype=object
        )
        direction = np.array([Fraction(j + 1) for j in range(size)], dtype=object)
        basis = identity - 2 * np.outer(direction, direction) / (direction @ direction)
        assert np.array_equal(basis.T @ basis, identity)
        vector = np.array([Fraction((-1)**j * (j + 2)) for j in range(size)], dtype=object)
        rotated = basis.T @ vector
        for cuts in itertools.product((False, True), repeat=size - 1):
            edges = [0] + [j + 1 for j, split in enumerate(cuts) if split] + [size]
            blocks = []
            for lo, hi in zip(edges, edges[1:]):
                frame = basis[:, lo:hi]
                matrix = frame @ frame.T
                assert np.array_equal(matrix @ matrix, matrix)
                assert vector @ matrix @ vector == sum(value**2 for value in rotated[lo:hi])
                assert all(not (matrix @ earlier).any() for earlier in blocks)
                blocks.append(matrix)
            assert np.array_equal(sum(blocks), identity)
            count += 1
        # Dropping rank additivity gives two identical, nonconstant forms.
        half = identity / Fraction(2)
        assert np.array_equal(half + half, identity)
        assert not np.array_equal(half @ half, half)
        assert vector @ half @ vector == (vector @ vector) / 2
    return count


def check_predictions():
    rng = np.random.default_rng(1413067)
    trials = 100_000
    designs = (([0, 1, 3], 0.90), ([-2, -2, 0, 1, 4], 0.95),
               ([-3, -2, -1, 0, 0, 1, 2, 3, 4, 5, 7, 8, 9], 0.95))
    coverage = []
    for values, level in designs:
        x = np.asarray(values, dtype=float)
        n = x.size
        design = np.column_stack((np.ones(n), x))
        y = (3 - .7 * x)[:, None] + 1.7 * rng.normal(size=(n, trials))
        estimates = np.linalg.lstsq(design, y, rcond=None)[0]
        residual_sd = np.sqrt(np.square(y - design @ estimates).sum(axis=0) / (n - 2))
        for xnew in (x.mean(), x.min() + .4, x.max() + 2.5):
            row = np.array([1.0, xnew])
            leverage = 1 / n + (xnew - x.mean())**2 / np.sum((x - x.mean())**2)
            assert abs(leverage - row @ np.linalg.solve(design.T @ design, row)) < 1e-12
            prediction = row @ estimates
            actual = 3 - .7 * xnew + 1.7 * rng.normal(size=trials)
            half_width = t.ppf((1 + level) / 2, n - 2) * residual_sd * np.sqrt(1 + leverage)
            observed = np.mean(np.abs(actual - prediction) <= half_width)
            sampling_error = np.sqrt(level * (1 - level) / trials)
            assert abs(observed - level) < 6 * sampling_error
            coverage.append((n, xnew, level, float(observed)))
    return coverage


if __name__ == "__main__":
    print(f"Verified {check_blocks()} exact matrix decompositions.")
    for n, xnew, level, coverage in check_predictions():
        print(
            f"n={n}, new predictor={xnew:.3g}, target coverage={level}, "
            f"observed coverage={coverage:.5f} in 100,000 trials"
        )
