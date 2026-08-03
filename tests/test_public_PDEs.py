import unittest
import numpy as np
from src.partial_differential_equations import price_call_fdm_scratch, price_call_scipy
from src.analytical_black_scholes import black_scholes_call

class TestPublicBSM(unittest.TestCase):
    def setUp(self):
        self.S_target = 100.0
        self.K = 100.0
        self.T = 1.0
        self.r = 0.05
        self.sigma = 0.2
        
        # Re-tuned Grid bounds
        self.S_max = 250.0  # Kept closer to S_target to increase spatial density

    def test_scratch_fdm_atm(self):
        """Public: Check At-The-Money option pricing via scratch FDM."""
        # M = 50 -> dS = 5.0
        # N = 5000 -> dt = 0.0002
        # This safely honors the stability limit: dt <= 1 / (sigma^2 * M^2)
        M_scratch = 100   
        N_scratch = 5000 
        
        analytical_val = black_scholes_call(self.S_target, self.K, self.T, self.r, self.sigma)
        numerical_val = price_call_fdm_scratch(
            self.S_target, self.K, self.T, self.r, self.sigma, self.S_max, M_scratch, N_scratch
        )
        
        # Pass criteria within 0.1 decimal accuracy
        self.assertAlmostEqual(numerical_val, analytical_val, places=1)

    def test_scipy_ode_atm(self):
        """Public: Check At-The-Money option pricing via SciPy method of lines."""
        M_scipy = 150
        
        analytical_val = black_scholes_call(self.S_target, self.K, self.T, self.r, self.sigma)
        numerical_val = price_call_scipy(
            self.S_target, self.K, self.T, self.r, self.sigma, self.S_max, M_scipy
        )
        self.assertAlmostEqual(numerical_val, analytical_val, places=1)

if __name__ == '__main__':
    unittest.main()