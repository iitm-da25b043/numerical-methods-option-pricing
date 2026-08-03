import unittest
import numpy as np
from src.linear_equations import linear_solver, linalg_solver

class TestHiddenFinancialSystems(unittest.TestCase):

    def test_hidden_macroeconomic_leontief_3sector(self):
        """
        Hidden Example: 3-Sector Leontief Input-Output Economic Model.
        Verifies scalability and matrix properties under macro-financial structures.
        """
        # Technical coefficients matrix (Internal sector dependencies)
        # Columns/Rows: [Agriculture, Manufacturing, Services]
        M = np.array([
            [0.2, 0.3, 0.2],
            [0.4, 0.1, 0.2],
            [0.1, 0.3, 0.3]
        ])
        # Final consumer demand shift vector
        final_demand = np.array([50000, 70000, 30000])
        
        I = np.eye(3)
        I_minus_M = I - M
        
        calculated_output = linalg_solver(I_minus_M, final_demand)
        
        # Hidden identity check: Ensure equilibrium equation holds precisely: (I - M)x = d
        np.testing.assert_allclose(I_minus_M @ calculated_output, final_demand, rtol=1e-6)

    def test_hidden_arbitrage_replication_non_square_handling(self):
        """
        Hidden Test: Edge Case Validation
        Ensures algorithms handle dimension mismatches safely by raising ValueError.
        """
        # 3 economic states (rows), but only 2 traded tracking assets available (columns)
        A_non_square = np.array([
            [150.0, 1.05],
            [100.0, 1.05],
            [50.0,  1.05]
        ])
        derivative_payoffs = np.array([45.0, 0.0, 0.0])
        
        # Native unittest context manager for tracking expected exceptions
        with self.assertRaises(ValueError):
            linear_solver(A_non_square, derivative_payoffs)

if __name__ == '__main__':
    unittest.main()