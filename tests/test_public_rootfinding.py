import unittest
import math
from src.root_finding import bisection_method, newton_raphson

class TestPublicBasicQuadratic(unittest.TestCase):
    
    def setUp(self):
        """
        Set up the quadratic equation f(x) = x^2 - 5x + 6
        Roots are at x = 2 and x = 3.
        """
        self.func = lambda x: x**2 - 5*x + 6
        self.dfunc = lambda x: 2*x - 5
        self.tolerance = 1e-6

    def test_bisection_finds_lower_root(self):
        """Public Test: Bisection finds the root at x=2 when bracketed."""
        # Bracket [1.0, 2.5] contains root 2.0. f(1)=2 (+), f(2.5)=-0.25 (-)
        root, _ = bisection_method(self.func, a=1.0, b=2.5, tol=self.tolerance)
        self.assertAlmostEqual(root, 2.0, places=5)

    def test_bisection_finds_upper_root(self):
        """Public Test: Bisection finds the root at x=3 when bracketed."""
        # Bracket [2.6, 4.0] contains root 3.0. f(2.6)=-0.24 (-), f(4)=2 (+)
        root, _ = bisection_method(self.func, a=2.6, b=4.0, tol=self.tolerance)
        self.assertAlmostEqual(root, 3.0, places=5)

    def test_newton_finds_root_two(self):
        """Public Test: Newton-Raphson converges to x=2 from a close initial guess."""
        # Initial guess 1.5 should slide into root 2.0
        root, _ = newton_raphson(self.func, self.dfunc, x0=1.5, tol=self.tolerance)
        self.assertAlmostEqual(root, 2.0, places=5)

    def test_newton_finds_root_three(self):
        """Public Test: Newton-Raphson converges to x=3 from a close initial guess."""
        # Initial guess 3.5 should slide into root 3.0
        root, _ = newton_raphson(self.func, self.dfunc, x0=3.5, tol=self.tolerance)
        self.assertAlmostEqual(root, 3.0, places=5)

class TestPublicFinancialApplications(unittest.TestCase):
    
    def setUp(self):
        # Financial Problem: Find IRR for a project requiring $100 upfront,
        # yielding $30 in Year 1, $40 in Year 2, and $50 in Year 3.
        # NPV(r) = -100 + 30/(1+r) + 40/(1+r)^2 + 50/(1+r)^3 = 0
        self.cash_flows = [-100, 30, 40, 50]
        
        self.npv_func = lambda r: sum(cf / ((1 + r) ** i) for i, cf in enumerate(self.cash_flows))
        
        # Derivative of NPV with respect to r for Newton-Raphson
        self.d_npv_func = lambda r: sum(-i * cf / ((1 + r) ** (i + 1)) for i, cf in enumerate(self.cash_flows))
        
        # Expected IRR is approximately 8.9238% (0.089238)
        self.expected_irr = 0.08896
        self.tolerance = 1e-5

    def test_bisection_irr(self):
        """Public Test: Verify Bisection Method can find IRR."""
        root, iterations = bisection_method(self.npv_func, a=0.0, b=1.0, tol=self.tolerance)
        self.assertAlmostEqual(root, self.expected_irr, places=4)
        self.assertGreater(iterations, 0)

    def test_newton_raphson_irr(self):
        """Public Test: Verify Newton-Raphson Method can find IRR."""
        root, iterations = newton_raphson(self.npv_func, self.d_npv_func, x0=0.1, tol=self.tolerance)
        self.assertAlmostEqual(root, self.expected_irr, places=4)
        self.assertGreater(iterations, 0)

    def test_bisection_invalid_bracket(self):
        """Public Test: Ensure Bisection raises ValueError if bracket is invalid."""
        with self.assertRaises(ValueError):
            # Both bounds yield a negative NPV, meaning no sign change
            bisection_method(self.npv_func, a=0.5, b=1.0)

class TestPublicBlackScholesIV(unittest.TestCase):
    
    def setUp(self):
        """
        Set up market parameters for a European Call Option.
        Target: Find the Implied Volatility (sigma) given a market price.
        """
        self.S = 100.0   # Current stock price
        self.K = 105.0   # Strike price
        self.T = 1.0     # Time to expiration (1 year)
        self.r = 0.05    # Risk-free interest rate (5%)
        
        # Observed market price of the call option
        self.market_price = 8.02
        
        # The true volatility used to generate this price is exactly 20% (0.20)
        self.expected_vol = 0.20
        self.tolerance = 1e-5

    def _bsm_cdf(self, x):
        """Standard normal cumulative distribution function using math.erf."""
        return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))

    def _bsm_pdf(self, x):
        """Standard normal probability density function."""
        return math.exp(-0.5 * x**2) / math.sqrt(2.0 * math.pi)

    def _bsm_call_price(self, sigma):
        """Computes the Black-Scholes-Merton European Call Option Price."""
        if sigma <= 0:
            return 0.0
        d1 = (math.log(self.S / self.K) + (self.r + 0.5 * sigma**2) * self.T) / (sigma * math.sqrt(self.T))
        d2 = d1 - sigma * math.sqrt(self.T)
        
        return self.S * self._bsm_cdf(d1) - self.K * math.exp(-self.r * self.T) * self._bsm_cdf(d2)

    def _bsm_vega(self, sigma):
        """Computes Option Vega (the derivative of price with respect to volatility)."""
        if sigma <= 0:
            return 0.0
        d1 = (math.log(self.S / self.K) + (self.r + 0.5 * sigma**2) * self.T) / (sigma * math.sqrt(self.T))
        return self.S * math.sqrt(self.T) * self._bsm_pdf(d1)

    def test_bisection_implied_volatility(self):
        """Public Test: Compute Implied Volatility using Bisection."""
        # Objective function: BSM_Price(sigma) - Market_Price = 0
        iv_objective = lambda sigma: self._bsm_call_price(sigma) - self.market_price
        
        # Volatility usually bounded realistically between 0.001 (0.1%) and 2.0 (200%)
        root, iterations = bisection_method(iv_objective, a=0.001, b=2.0, tol=self.tolerance)
        
        self.assertAlmostEqual(root, self.expected_vol, places=4)
        self.assertGreater(iterations, 0)

    def test_newton_raphson_implied_volatility(self):
        """Public Test: Compute Implied Volatility using Newton-Raphson (Vega as derivative)."""
        # Objective function and its derivative (Vega)
        iv_objective = lambda sigma: self._bsm_call_price(sigma) - self.market_price
        iv_derivative = lambda sigma: self._bsm_vega(sigma)
        
        # Initial guess of 25% volatility
        root, iterations = newton_raphson(iv_objective, iv_derivative, x0=0.25, tol=self.tolerance)
        
        self.assertAlmostEqual(root, self.expected_vol, places=4)
        self.assertGreater(iterations, 0)

if __name__ == '__main__':
    unittest.main()