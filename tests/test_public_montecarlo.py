import unittest
import math
from src.monte_carlo import generate_asset_paths, price_european_call, MonteCarloPiEstimator


class TestMonteCarloPublicPi(unittest.TestCase):

    def setUp(self):
        """Set up standard estimator instances before each test."""
        self.estimator = MonteCarloPiEstimator()

    def test_is_inside_circle_boundary_and_points(self):
        """Test specific points on, inside, and outside the unit circle."""
        self.assertTrue(
            self.estimator.is_inside_circle(0.0, 0.0), "Origin should be inside"
        )
        self.assertTrue(
            self.estimator.is_inside_circle(1.0, 0.0),
            "Boundary point (1,0) should be inside",
        )
        self.assertTrue(
            self.estimator.is_inside_circle(0.5, 0.5), "Point (0.5,0.5) should be inside"
        )
        self.assertFalse(
            self.estimator.is_inside_circle(1.0, 1.0),
            "Corner point (1,1) should be outside",
        )
        self.assertFalse(
            self.estimator.is_inside_circle(-1.5, 0.0),
            "Point (-1.5,0) should be outside",
        )

    def test_estimate_pi_reproducibility(self):
        """Test that setting a seed yields reproducible results across runs."""
        est_1 = MonteCarloPiEstimator(seed=42)
        est_2 = MonteCarloPiEstimator(seed=42)

        pi_1 = est_1.estimate(num_samples=1000)
        pi_2 = est_2.estimate(num_samples=1000)

        self.assertIsInstance(pi_1, float, "Return type must be a float")
        self.assertEqual(pi_1, pi_2, "Same seed must produce identical estimates")

    def test_estimate_pi_range(self):
        """Test that estimated value is near 3.14 for a moderate sample size."""
        estimator = MonteCarloPiEstimator(seed=123)
        pi_est = estimator.estimate(num_samples=10000)
        self.assertAlmostEqual(
            pi_est, 3.14, delta=0.1, msg="Estimate should be approximately 3.14"
        )


class TestPublicMonteCarloOptions(unittest.TestCase):

    def test_path_dimensions(self):
        """Check if the return types and matrix dimensions are correct."""
        S0, mu, sigma, T, steps, paths = 100, 0.05, 0.2, 1.0, 50, 10
        result = generate_asset_paths(S0, mu, sigma, T, steps, paths)
        
        self.assertIsInstance(result, list, "Output must be a list.")
        self.assertEqual(len(result), paths, "Number of paths generated does not match input.")
        for path in result:
            self.assertEqual(len(path), steps + 1, "Each path length must be steps + 1 (including S0).")
            self.assertAlmostEqual(path[0], S0, msg="Each path must start with S0.")

    def test_zero_volatility_path(self):
        """With zero volatility, the asset path should be perfectly deterministic."""
        S0, mu, sigma, T, steps, paths = 100, 0.10, 0.0, 1.0, 2, 5
        result = generate_asset_paths(S0, mu, sigma, T, steps, paths)
        
        # S_t = S_0 * exp(mu * t)
        expected_final = S0 * math.exp(mu * T)
        for path in result:
            self.assertAlmostEqual(path[-1], expected_final, places=4)

    def test_call_option_deep_in_the_money(self):
        """A call option with a strike price of 0 should roughly equal the stock price."""
        # Max(S_T - 0, 0) = S_T. Discounted average of S_T is exactly S0.
        S0, K, r, sigma, T, paths = 100, 0, 0.05, 0.15, 1.0, 1000
        price = price_european_call(S0, K, r, sigma, T, paths)
        
        # Allow a slight statistical margin of error
        self.assertAlmostEqual(price, S0, delta=2.0)

if __name__ == '__main__':
    unittest.main()