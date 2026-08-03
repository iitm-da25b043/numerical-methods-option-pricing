import unittest
import numpy as np
from src.linear_equations import linear_solver, linalg_solver

class TestSimpleLinearEquations(unittest.TestCase):

    def test_public_simple_2d_system(self):
            """
            Public Test: A simple 2-variable system of linear equations.
            System:
            2x + 3y = 8
            5x -  y = 3
            Solution: x = 1, y = 2
            """
            # Coefficient Matrix A
            A = np.array([
                [2.0,  3.0],
                [5.0, -1.0]
            ])
            
            # Constants Vector b
            b = np.array([8.0, 3.0])
            
            # Expected intersection point
            expected = np.array([1.0, 2.0])
            
            calculated = linear_solver(A, b)
            
            # Verify the calculated array matches the expected solution
            np.testing.assert_allclose(calculated, expected, rtol=1e-5)

class TestPublicFinancialSystems(unittest.TestCase):

    def test_portfolio_immunization_2yr(self):
        """
        Public Example: Asset Liability Matching (ALM)
        Matches 2 years of cash obligations using two coupon-bearing bonds.
        """
        # Bond A pays $10 (Yr 1), $110 (Yr 2)
        # Bond B pays $105 (Yr 1), $0 (Yr 2)
        # Target liabilities to pay: $535 in Yr 1, $440 in Yr 2
        A = np.array([
            [10.0, 105.0],
            [110.0,   0.0]
        ])
        b = np.array([535.0, 440.0])
        
        # Expected portfolio: 4 units of Bond A, 4.71428571 units of Bond B
        expected = np.array([4.0, 4.71428571])
        calculated = linear_solver(A, b)
        
        # unittest-compatible NumPy assertion for array comparisons
        np.testing.assert_allclose(calculated, expected, rtol=1e-5)

    def test_corporate_cost_allocation_2dept(self):
        """
        Public Example: Reciprocal Support Cost Allocation
        IT spends $100k directly and consumes 10% of HR.
        HR spends $80k directly and consumes 20% of IT.
        """
        direct_costs = np.array([100000.0, 80000.0])
        allocation_matrix = np.array([
            [0.0, 0.1],  # IT consumes 10% of HR
            [0.2, 0.0]   # HR consumes 20% of IT
        ])
        
        # Setup structural framework: (I - M)
        I = np.eye(len(direct_costs))
        I_minus_M = I - allocation_matrix
        
        # Expected solutions: IT = $110,204.08, HR = $102,040.82
        expected = np.array([110204.0816, 102040.8163])
        calculated = linalg_solver(I_minus_M, direct_costs)
        
        np.testing.assert_allclose(calculated, expected, rtol=1e-4)

if __name__ == '__main__':
    unittest.main()