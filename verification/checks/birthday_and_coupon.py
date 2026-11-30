"""Exact enumeration for birthday collisions and coupon collection times."""

import itertools
import math
from fractions import Fraction


def birthday_probability(types, draws):
    if draws > types:
        return Fraction(1)
    return 1 - Fraction(math.perm(types, draws), types**draws)


def check_birthdays():
    cases = 0
    for types in range(1, 7):
        for draws in range(types + 2):
            matches = sum(
                len(set(seq)) < draws
                for seq in itertools.product(range(types), repeat=draws)
            )
            assert Fraction(matches, types**draws) == birthday_probability(types, draws)
            cases += 1
    assert round(float(birthday_probability(365, 22)), 4) == 0.4757
    assert round(float(birthday_probability(365, 23)), 4) == 0.5073
    return cases


def check_collectors():
    for size in range(1, 11):
        full = (1 << size) - 1
        expected = {full: Fraction(0)}
        for state in range(full - 1, -1, -1):
            next_states = [state | (1 << draw) for draw in range(size)]
            progress = [new for new in next_states if new != state]
            # First-step equation on the complete set of observed types.
            expected[state] = (size + sum(expected[new] for new in progress)) / Fraction(len(progress))
        formula = sum(Fraction(size, k) for k in range(1, size + 1))
        assert expected[0] == formula
        if size == 3:
            assert expected[0] == Fraction(11, 2)


if __name__ == "__main__":
    cases = check_birthdays()
    check_collectors()
    print(f"Checked {cases} birthday cases and the expected collection times for 1 through 10 coupon types.")
