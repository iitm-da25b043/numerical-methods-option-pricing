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
    

    # iterate in loop to find the root 

    iterations = 0
    while iterations < max_iter:

        iterations += 1
        # Calculate midpoint safely to avoid potential overflow issues


        # Check for convergence or exact root


        # Narrow the bracket
    
    # return the root and number of iterations         
    
    return None, None 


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

    # iteration 

    while iterations < max_iter:
        iterations += 1

        # assign denominator
        denominator = dfunc(x)
        
        # Handle the zero derivative edge case explicitly before dividing
                    
        # Newton-Raphson update step
        
        
        # Check convergence criterion and return root and no of iterations 
        
        # update X value     
        
        
    raise RuntimeError(f"Failed to converge within the maximum limit of {max_iter} iterations.")