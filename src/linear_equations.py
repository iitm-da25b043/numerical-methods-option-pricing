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
    if A.ndim != 2 or A.shape[0] != A.shape[1]:
        raise ValueError("Coefficient matrix A must be a square 2D array.")

    if b.ndim != 1 or A.shape[0] != b.shape[0]:
        raise ValueError("Dimensions of matrix A and vector b must match.")

    A_arr = A.astype(np.float64, copy=True)
    b_arr = b.astype(np.float64, copy=True)
    n = A_arr.shape[0]

    for i in range(n):
        pivot_row = i + np.argmax(np.abs(A_arr[i:, i]))

        if np.abs(A_arr[pivot_row, i]) < 1e-12:
            raise ValueError("The matrix is singular or nearly singular.")

        if pivot_row != i:
            A_arr[[i, pivot_row]] = A_arr[[pivot_row, i]]
            b_arr[[i, pivot_row]] = b_arr[[pivot_row, i]]

        for j in range(i + 1, n):
            factor = A_arr[j, i] / A_arr[i, i]
            A_arr[j, i:] -= factor * A_arr[i, i:]
            b_arr[j] -= factor * b_arr[i]

    x = np.zeros(n)
    for i in range(n - 1, -1, -1):
        total = b_arr[i] - np.dot(A_arr[i, i + 1 :], x[i + 1 :])
        x[i] = total / A_arr[i, i]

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
    A_arr = np.asarray(A, dtype=np.float64)
    b_arr = np.asarray(b, dtype=np.float64)

    if A_arr.ndim != 2:
        raise np.linalg.LinAlgError("Matrix A must be 2-dimensional.")

    n_rows, n_cols = A_arr.shape
    if n_rows != n_cols:
        raise np.linalg.LinAlgError("Matrix A must be square.")

    if b_arr.ndim != 1 or b_arr.shape[0] != n_rows:
        raise ValueError("Dimensions of A and b do not match.")

    return np.linalg.solve(A_arr, b_arr)
