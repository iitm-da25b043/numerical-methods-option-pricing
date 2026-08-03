import unittest
import math
from src.root_finding import bisection_method, newton_raphson

class TestHiddenFinancialApplications(unittest.TestCase):
    
    def test_bisection_bond_yield_to_maturity(self):
        """Hidden Test: YTM calculation for a zero-coupon bond."""
        # Price = FaceValue / (1 + y)^t -> Face = 1000, Price = 800, t = 4 years
        # Target: 800 - 1000 / (1 + y)^4 = 0  -> Expected y ≈ 5.7371% (0.057371)
        bond_func = lambda y: 800 - 1000 / ((1 + y) ** 4)
        
        root, _ = bisection_method(bond_func, a=0.0, b=0.2, tol=1e-6)
        self.assertAlmostEqual(root, 0.057371, places=5)

    def test_newton_implied_volatility(self):
        """Hidden Test: Newton-Raphson for Implied Volatility (Simplified option proxy)."""
        # A simplified pricing function mimicking option behavior relative to volatility (v)
        # Target: Pricing_Func(v) - Market_Price = 0
        market_price = 5.0
        option_func = lambda v: 10 * math.erf(v * 0.5) + 2.0 - market_price
        d_option_func = lambda v: 10 * (2 / math.sqrt(math.pi)) * math.exp(-(v * 0.5)**2) * 0.5
        
        # Expected root is approx 0.5449
        root, _ = newton_raphson(option_func, d_option_func, x0=0.3, tol=1e-6)
        self.assertAlmostEqual(root, 0.5449, places=4)

    def test_newton_zero_derivative_exception(self):
        """Hidden Test: Ensure Newton-Raphson catches zero division errors cleanly."""
        # f(x) = x^2 - 4 -> f'(x) = 2x. At x0 = 0, f'(0) = 0.
        func = lambda x: x**2 - 4
        dfunc = lambda x: 2*x
        
        with self.assertRaises(ZeroDivisionError):
            newton_raphson(func, dfunc, x0=0.0)

    def test_newton_non_convergence(self):
        """Hidden Test: Ensure Newton-Raphson raises RuntimeError if iterations deplete."""
        # Function with local minimum that loops or fails to converge quickly under low max_iter
        func = lambda x: x**4 - 2*x**2 + 2
        dfunc = lambda x: 4*x**3 - 4*x
        
        with self.assertRaises(RuntimeError):
            newton_raphson(func, dfunc, x0=0.5, max_iter=2)

class TestHiddenMertonModel(unittest.TestCase):
    
    def setUp(self):
        """
        Set up firm parameters for Merton's Structural Default Model.
        Target: Solve for the unobservable true asset value (V_a).
        """
        self.D = 60.0       # Face value of the company's debt
        self.T = 1.0        # Time to debt maturity (1 year)
        self.r = 0.05       # Risk-free interest rate (5%)
        self.sigma_a = 0.30 # Asset volatility (30%)
        
        # Current observed market value of the company's equity
        self.E_market = 45.4235
        
        # The true underlying asset value used to simulate this equity price is exactly 100.0
        self.expected_asset_value = 102.27362
        self.tolerance = 1e-5

    def _cdf_normal(self, x):
        """Standard normal cumulative distribution function."""
        return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))

    def _merton_equity_price(self, V_a):
        """Computes the modeled equity value given an asset value V_a."""
        if V_a <= 0:
            return 0.0
        
        d1 = (math.log(V_a / self.D) + (self.r + 0.5 * self.sigma_a**2) * self.T) / (self.sigma_a * math.sqrt(self.T))
        d2 = d1 - self.sigma_a * math.sqrt(self.T)
        
        return V_a * self._cdf_normal(d1) - self.D * math.exp(-self.r * self.T) * self._cdf_normal(d2)

    def _merton_equity_derivative(self, V_a):
        """
        The derivative of the equity price with respect to Asset Value (V_a).
        By option pricing duality, dE/dV_a is simply N(d1).
        """
        if V_a <= 0:
            return 0.0
        
        d1 = (math.log(V_a / self.D) + (self.r + 0.5 * self.sigma_a**2) * self.T) / (self.sigma_a * math.sqrt(self.T))
        return self._cdf_normal(d1)

    def test_bisection_merton_asset_value(self):
        """Hidden Test: Solve for firm asset value using Bisection."""
        objective_func = lambda V_a: self._merton_equity_price(V_a) - self.E_market
        
        # Lower bound can safely be equity value itself; upper bound a realistic ceiling
        root, _ = bisection_method(objective_func, a=self.E_market, b=300.0, tol=self.tolerance)
        
        self.assertAlmostEqual(root, self.expected_asset_value, places=4)

    def test_newton_merton_asset_value(self):
        """Hidden Test: Solve for firm asset value using Newton-Raphson."""
        objective_func = lambda V_a: self._merton_equity_price(V_a) - self.E_market
        derivative_func = lambda V_a: self._merton_equity_derivative(V_a)
        
        # Start with a conservative guess (e.g., Debt + Equity value combined)
        x0 = self.D + self.E_market
        root, _ = newton_raphson(objective_func, derivative_func, x0=x0, tol=self.tolerance)
        
        self.assertAlmostEqual(root, self.expected_asset_value, places=4)

if __name__ == '__main__':
    unittest.main()