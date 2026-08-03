import unittest
import numpy as np
from src.finance_models import continuous_compounding
from src.ordinary_differential_equations import euler_solve, scipy_solve

class TestPublicFinanceODEs(unittest.TestCase):

    def setUp(self):
        """Set up common test parameters."""
        self.S0 = 1000      # Initial Principal
        self.r = 0.05       # 5% interest rate
        self.t_span = (0, 5) # 5 years
        self.dt = 0.001     # Step size for Euler

    def test_euler_continuous_compounding(self):
        """Public Test: Verify custom Euler solver against exact analytical solution."""
        t, y = euler_solve(continuous_compounding, self.S0, self.t_span, self.dt, r=self.r)
        
        # Analytical expected ending balance: S = S0 * e^(r*t)
        expected_final = self.S0 * np.exp(self.r * self.t_span[1])
        
        # Using a delta tolerance for floating-point comparison (approx 1% for Euler)
        self.assertAlmostEqual(y[-1], expected_final, delta=expected_final * 0.01,
                               msg=f"Euler method failed continuous compounding. Expected approx {expected_final}, got {y[-1]}")

    def test_scipy_continuous_compounding(self):
        """Public Test: Verify SciPy solver achieves high accuracy."""
        higher_rate = 0.08
        t, y = scipy_solve(continuous_compounding, self.S0, self.t_span, r=higher_rate)
        
        expected_final = self.S0 * np.exp(higher_rate * self.t_span[1])
        
        # SciPy RK45 is highly precise, so we check for closer convergence
        self.assertAlmostEqual(y[-1], expected_final, delta=expected_final * 0.0001,
                               msg="SciPy solver failed continuous compounding test.")

if __name__ == '__main__':
    unittest.main()