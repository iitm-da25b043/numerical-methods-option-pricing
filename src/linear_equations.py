import numpy as np

def linear_solver(A: np.ndarray, b: np.ndarray) -> np.ndarray:
    """
    Solves a deterministic, square system of linear equations Ax = b 
    using Gaussian Elimination with Partial Pivoting.
    
    Parameters:
    A (np.ndarray): An (N x N) coefficient matrix.
    b (np.ndarray): An (N,) vector of constants.
    
    Returns:
    np.ndarray: An (N,) solution vector x.
    
    Raises:
    ValueError: If matrix dimensions are invalid or if the matrix is singular.
    """
    # Ensure inputs are treated as floating-point arrays for division precision
    A_mat = np.array(A, dtype=float)
    b_vec = np.array(b, dtype=float)
    
    # 1. Structural and Dimensional Sanity Checks
    if A_mat.ndim != 2 or A_mat.shape[0] != A_mat.shape[1]:
        raise ValueError("Coefficient matrix A must be a square 2D array.")
    if b_vec.ndim != 1 or A_mat.shape[0] != b_vec.shape[0]:
        raise ValueError("Dimensions of matrix A and vector b must match.")
        
    n = A_mat.shape[0]
    
    # 2. Forward Elimination with Partial Pivoting
    for i in range(n):
        # Find the row with the largest absolute value in the current column (pivoting)
        pivot_row = i + np.argmax(np.abs(A_mat[i:, i]))
        
        # Check for singularity within a floating-point tolerance
        if np.isclose(A_mat[pivot_row, i], 0.0):
            raise ValueError("Matrix A is singular or near-singular; cannot solve uniquely.")
            
        # Swap rows in both A and b if a better pivot row is found
        if pivot_row != i:
            A_mat[[i, pivot_row]] = A_mat[[pivot_row, i]]
            b_vec[[i, pivot_row]] = b_vec[[pivot_row, i]]
            
        # Eliminate entries below the pivot element
        for j in range(i + 1, n):
            factor = A_mat[j, i] / A_mat[i, i]
            A_mat[j, i:] -= factor * A_mat[i, i:]
            b_vec[j] -= factor * b_vec[i]
            
    # 3. Back Substitution
    x = np.zeros(n)
    for i in range(n - 1, -1, -1):
        # Calculate value by subtracting already solved variables scaled by coefficients
        running_sum = np.dot(A_mat[i, i+1:], x[i+1:])
        x[i] = (b_vec[i] - running_sum) / A_mat[i, i]
        
    return x

def linalg_solver(A: np.ndarray, b: np.ndarray) -> np.ndarray:
    """
    Solves a deterministic, square system of linear equations Ax = b 
    using NumPy's built-in LAPACK-based linear solver.
    
    Parameters:
    A (np.ndarray): An (N x N) coefficient matrix representing the 
                   relationships or constraints of the system.
    b (np.ndarray): An (N,) vector containing the constants or targets.
    
    Returns:
    np.ndarray: An (N,) solution vector x that satisfies the system.
    
    Raises:
    ValueError: If matrix dimensions are invalid or mismatched.
    np.linalg.LinAlgError: If the matrix A is singular or not square,
                           preventing a unique solution.
    """
    # Ensure inputs are treated as floating-point arrays for numerical precision
    A_mat = np.array(A, dtype=float)
    b_vec = np.array(b, dtype=float)
    
    # Structural and dimensional sanity checks
    if A_mat.ndim != 2 or A_mat.shape[0] != A_mat.shape[1]:
        raise ValueError("Coefficient matrix A must be a square 2D array.")
    if b_vec.ndim != 1 or A_mat.shape[0] != b_vec.shape[0]:
        raise ValueError("Dimensions of matrix A and vector b must match.")
        
    # Wrapper around industry-standard LAPACK gesv routine
    return np.linalg.solve(A_mat, b_vec)