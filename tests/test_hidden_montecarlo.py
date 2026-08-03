import unittest
import math
from src.monte_carlo import price_european_call, MonteCarloPiEstimator


class TestMonteCarloHiddenPi(unittest.TestCase):

    def test_is_inside_circle_quadrants_and_precision(self):
        """Hidden: Ensure boundary logic works across all 4 quadrants near perimeter."""
        estimator = MonteCarloPiEstimator()

        # All 4 quadrants
        self.assertTrue(estimator.is_inside_circle(-0.5, 0.5))
        self.assertTrue(estimator.is_inside_circle(-0.5, -0.5))
        self.assertTrue(estimator.is_inside_circle(0.5, -0.5))

        # Precision test near boundary (1 / sqrt(2) ≈ 0.7071)
        self.assertTrue(estimator.is_inside_circle(0.707, 0.707))
        self.assertFalse(estimator.is_inside_circle(0.708, 0.708))

    def test_convergence_law_of_large_numbers(self):
        """Hidden: Verify error decreases as sample size increases."""
        est_small = MonteCarloPiEstimator(seed=1).estimate(num_samples=100)
        est_large = MonteCarloPiEstimator(seed=1).estimate(num_samples=500000)

        err_small = abs(est_small - math.pi)
        err_large = abs(est_large - math.pi)

        self.assertLess(
            err_large, 0.02, "500k samples should yield error less than 0.02"
        )
        self.assertLess(
            err_large, err_small, "Larger sample size should produce lower error"
        )

    def test_invalid_samples_input(self):
        """Hidden: Ensure handling zero samples raises ZeroDivisionError."""
        estimator = MonteCarloPiEstimator()
        with self.assertRaises(ZeroDivisionError):
            estimator.estimate(num_samples=0)

    def test_no_hardcoded_output(self):
        """Hidden: Ensure simulation is dynamic by comparing different seeds."""
        pi_a = MonteCarloPiEstimator(seed=10).estimate(num_samples=500)
        pi_b = MonteCarloPiEstimator(seed=20).estimate(num_samples=500)
        self.assertNotEqual(
            pi_a, pi_b, "Different seeds should produce distinct estimates"
        )



class TestHiddenMonteCarloOptions(unittest.TestCase):

    def black_scholes_call(self, S0, K, r, sigma, T):
        """Helper to calculate exact analytical solution for grading validation."""
        if K == 0: return S0
        # Approximating normal CDF function for standard library vanilla implementation
        def norm_cdf(x):
            return (1.0 + math.erf(x / math.sqrt(2.0))) / 2.0
        
        d1 = (math.log(S0 / K) + (r + 0.5 * sigma**2) * T) / (sigma * math.sqrt(T))
        d2 = d1 - sigma * math.sqrt(T)
        return S0 * norm_cdf(d1) - K * math.exp(-r * T) * norm_cdf(d2)

    def test_standard_market_call_pricing(self):
        """Test pricing accuracy against exact Black-Scholes formula using high sample size."""
        S0, K, r, sigma, T = 100, 105, 0.05, 0.25, 1.0
        paths = 50000  # High path count ensures convergence close to true price
        
        exact_price = self.black_scholes_call(S0, K, r, sigma, T)
        student_price = price_european_call(S0, K, r, sigma, T, paths, steps=150)
        
        # Exact price is ~11.11. With 50k paths, statistical error should easily be within $0.35
        self.assertIsNotNone(student_price, "Function returned None.")
        self.assertAlmostEqual(student_price, exact_price, delta=0.35, 
                               msg=f"Simulated price {student_price} deviated too far from exact price {exact_price}")

    def test_out_of_the_money_expiration(self):
        """Test an option that is deeply out of the money with low volatility."""
        S0, K, r, sigma, T = 50, 150, 0.01, 0.05, 0.5
        paths = 1000
        
        student_price = price_european_call(S0, K, r, sigma, T, paths)
        # Price should be exactly 0 or extraordinarily close to it
        self.assertAlmostEqual(student_price, 0.0, delta=0.01)

if __name__ == '__main__':
    unittest.main()