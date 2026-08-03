import unittest
import numpy as np
from src.finance_models import retirement_accumulation, mean_reverting_interest
from src.ordinary_differential_equations import scipy_solve

class TestHiddenFinanceODEs(unittest.TestCase):

    def test_hidden_retirement_accumulation(self):
        """Hidden Test: Checks retirement equation with continuous cash influx."""
        S0 = 0           # Starting balance
        r = 0.06         # 6% yield
        k = 10000        # Save $10,000 continuously per year
        t_span = (0, 40) # 40-year horizon
        
        # Analytical solution for dS/dt = rS + k when S(0)=0 is: S(t) = (k/r) * (e^(rt) - 1)
        expected_final = (k / r) * (np.exp(r * t_span[1]) - 1)
        
        _, y_scipy = scipy_solve(retirement_accumulation, S0, t_span, r=r, k=k)
        
        self.assertAlmostEqual(y_scipy[-1], expected_final, delta=expected_final * 0.0001,
                               msg="SciPy failed retirement balance threshold verification.")

    def test_hidden_mean_reverting_interest(self):
        """Hidden Test: Checks Vasicek-style interest rate mean-reversion behavior."""
        r0 = 0.12        # Current rates are high at 12%
        theta = 0.04     # Long term average equilibrium is 4%
        k_speed = 0.5    # Speed of reversion
        t_span = (0, 10) # 10 years tracking
        
        # Analytical solution: r(t) = theta + (r0 - theta) * e^(-k*t)
        expected_final = theta + (r0 - theta) * np.exp(-k_speed * t_span[1])
        
        _, y_scipy = scipy_solve(mean_reverting_interest, r0, t_span, k_speed=k_speed, theta=theta)
        
        self.assertAlmostEqual(y_scipy[-1], expected_final, delta=expected_final * 0.001,
                               msg="Interest rate profile deviated from analytical mean-reversion curve.")

if __name__ == '__main__':
    unittest.main()