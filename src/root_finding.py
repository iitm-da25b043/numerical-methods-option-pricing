import math


def bisection_method(func, a, b, tol=1e-6, max_iter=100):
    """
    Finds a root of func(x) = 0 within the interval [a, b] using the Bisection Method.

    Parameters:
    - func: The target function (callable).
    - a, b: The initial interval boundaries where func(a) * func(b) < 0.
    - tol: Convergence tolerance.
    - max_iter: Maximum number of iterations.

    Returns:
    - float: The estimated root.
    - int: The number of iterations taken.

    Raises:
    - ValueError: If the initial interval does not bracket a root.
    """
    f_a = func(a)
    f_b = func(b)

    # Check if function has opposite signs at the boundaries
    if f_a * f_b > 0:
        raise ValueError

    # iterate in loop to find the root

    iterations = 0
    if f_a == 0:
        return a, 0
    if f_b == 0:
        return b, 0
    if f_b < f_a:
        func = lambda x, f=func: -f(x)
    while iterations < max_iter:

        iterations += 1
        temp = (a + b) / 2

        if func(temp) == 0:
            return temp, iterations

        if func(temp) < 0:
            a = temp
        else:
            b = temp

    # return the root and number of iterations

    return (a + b) / 2, iterations


def newton_raphson(func, dfunc, x0, tol=1e-6, max_iter=100):
    """
    Finds a root of func(x) = 0 using the Newton-Raphson Method.

    Parameters:
    - func: The target function (callable).
    - dfunc: The derivative of the target function (callable).
    - x0: Initial guess.
    - tol: Convergence tolerance.
    - max_iter: Maximum number of iterations.

    Returns:
    - float: The estimated root.
    - int: The number of iterations taken.

    Raises:
    - ZeroDivisionError: If the derivative becomes zero during iteration.
    - RuntimeError: If the maximum number of iterations is reached without convergence.
    """
    # start with initial guess
    x = x0
    iterations = 0
    if abs(func(x0)) < tol:
        return x0, 0
    if dfunc(x0) == 0:
        raise ZeroDivisionError

    while iterations < max_iter:
        iterations += 1

        # assign denominator
        denominator = dfunc(x)
        if denominator == 0:
            raise ZeroDivisionError
        # Handle the zero derivative edge case explicitly before dividing

        # Newton-Raphson update step

        temp = x0 - func(x0) / denominator
        if abs(func(temp)) < tol:
            return temp, iterations
        x0 = temp
        # Check convergence criterion and return root and no of iterations

        # update X value

    raise RuntimeError(
        f"Failed to converge within the maximum limit of {max_iter} iterations."
    )
