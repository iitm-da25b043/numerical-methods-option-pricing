import unittest
import numpy as np
from src.partial_differential_equations import price_call_fdm_scratch, price_call_scipy
from src.analytical_black_scholes import black_scholes_call

class TestHiddenBSM(unittest.TestCase):
    def setUp(self):
        self.S_max = 400.0
        self.M = 40
        self.N = 2000

    def test_hidden_deep_itm(self):
        """Hidden: Evaluation of a Deep In-The-Money option (Intrinsic Value validation)."""
        S_target = 130.0
        K = 100.0
        T = 0.5
        r = 0.03
        sigma = 0.25
        
        analytical_val = black_scholes_call(S_target, K, T, r, sigma)
        
        # Test Scratch
        num_scratch = price_call_fdm_scratch(S_target, K, T, r, sigma, self.S_max, self.M, self.N)
        self.assertAlmostEqual(num_scratch, analytical_val, places=1)
        
        # Test SciPy
        num_scipy = price_call_scipy(S_target, K, T, r, sigma, self.S_max, self.M)
        self.assertAlmostEqual(num_scipy, analytical_val, places=1)

    def test_hidden_deep_otm(self):
        """Hidden: Evaluation of a Deep Out-of-The-Money option (Asymptotic Decay validation)."""
        S_target = 60.0
        K = 100.0
        T = 0.75
        r = 0.06
        sigma = 0.15
        
        analytical_val = black_scholes_call(S_target, K, T, r, sigma)
        
        # Test Scratch
        num_scratch = price_call_fdm_scratch(S_target, K, T, r, sigma, self.S_max, self.M, self.N)
        self.assertAlmostEqual(num_scratch, analytical_val, places=1)
        
        # Test SciPy
        num_scipy = price_call_scipy(S_target, K, T, r, sigma, self.S_max, self.M)
        self.assertAlmostEqual(num_scipy, analytical_val, places=1)

if __name__ == '__main__':
    unittest.main()