"""Analytical benchmarks for the generalized effective stress-energy tensor."""

import unittest
import sympy as sp
from qnmtd.geometry import effective_stress_energy


class TestGeometry(unittest.TestCase):
    def setUp(self):
        self.r, self.M, self.Q, self.b, self.L = sp.symbols(
            "r M Q b Lambda", positive=True
        )

    def check_source(self, f, g, h, expected, Lambda=0):
        result = effective_stress_energy(f, g, h, self.r, Lambda)
        for actual, target in zip(result, expected):
            self.assertEqual(sp.simplify(8*sp.pi*actual - target), 0)

    def test_minkowski(self):
        self.check_source(1, None, None, (0, 0, 0))

    def test_schwarzschild(self):
        r, M = self.r, self.M
        self.check_source(1-2*M/r, None, None, (0, 0, 0))

    def test_reissner_nordstrom(self):
        r, M, Q = self.r, self.M, self.Q
        a = Q**2/r**4
        self.check_source(1-2*M/r+Q**2/r**2, None, None, (a, -a, a))

    def test_schwarzschild_de_sitter_effective_source(self):
        r, M, L = self.r, self.M, self.L
        f = 1-2*M/r-L*r**2/3
        self.check_source(f, None, None, (L, -L, -L))

    def test_schwarzschild_de_sitter_vacuum(self):
        r, M, L = self.r, self.M, self.L
        f = 1-2*M/r-L*r**2/3
        self.check_source(f, None, None, (0, 0, 0), Lambda=L)

    def test_ellis_wormhole(self):
        r, b = self.r, self.b
        a = b**2/(r**2+b**2)**2
        self.check_source(1, 1, r**2+b**2, (-a, -a, a))

    def test_independent_metric_functions(self):
        r, M = self.r, self.M
        self.check_source(1, 1-2*M/r, None, (0, -2*M/r**3, M/r**3))

    def test_non_areal_schwarzschild(self):
        r, M = self.r, self.M
        # Areal radius R = r**2/M, with g = F / (dR/dr)**2.
        f = 1-2*M**2/r**2
        self.check_source(f, f*M**2/(4*r**2), r**4/M**2, (0, 0, 0))


if __name__ == "__main__":
    unittest.main()
