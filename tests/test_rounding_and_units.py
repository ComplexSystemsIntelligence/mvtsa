"""Decimal data and other units must not change the result."""
from fractions import Fraction

import numpy as np
import pytest

from mvtsa.representation import visibility_graph
from mvtsa.representation.matrix_profile import matrix_profile


def test_visibility_graph_of_decimals_is_exact():
    r = np.random.default_rng(0)
    assert sorted(visibility_graph([0.2, 0.3, 0.4]).edges) == [(0, 1), (1, 2)]
    for _ in range(30):
        k = [Fraction(int(v)) for v in r.integers(0, 12, 40)]
        exact = {
            (i, j)
            for i in range(39)
            for j in range(i + 1, 40)
            if all((k[q] - k[i]) / (q - i) < (k[j] - k[i]) / (j - i) for q in range(i + 1, j))
        }
        got = {tuple(sorted(e)) for e in visibility_graph([float(v) / 10 for v in k]).edges}
        assert got == exact


@pytest.mark.parametrize("f", [1e-8, 1e6])
def test_matrix_profile_does_not_depend_on_the_unit(f):
    r = np.random.default_rng(1)
    x = np.sin(np.arange(300) / 5) + 0.1 * r.normal(size=300)
    a, b = (np.asarray(matrix_profile(g * x, 20)[0], float) for g in (1.0, f))
    np.testing.assert_allclose(a, b, rtol=1e-5, atol=1e-5)
