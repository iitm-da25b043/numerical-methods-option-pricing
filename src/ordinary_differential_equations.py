import numpy as np
from scipy.integrate import solve_ivp

def euler_solve(func, y0, t_span, dt, **kwargs):
    """
    Solves an ODE dy/dt = func(t, y, **kwargs) from scratch using Euler's Method.
    
    Parameters:
        func: The RHS function, signature func(t, y, **kwargs)
        y0: Initial condition (float)
        t_span: Tuple of (t_start, t_end)
        dt: Time step size
        **kwargs: Additional parameters to pass to func
        
    Returns:
        t_steps: Numpy array of time points
        y_steps: Numpy array of solved values
    """
    # set up start time, steps and y value
    t_start, t_end = t_span
    t_steps = None
    y_steps = None

    # set initial value
    
    # loop over time steps
    for i in range(len(t_steps) - 1):
        
        # Euler step: y_{n+1} = y_n + dt * f(t_n, y_n)
        pass
        
    return t_steps, y_steps

def scipy_solve(func, y0, t_span, **kwargs):
    """
    Solves an ODE dy/dt = func(t, y, **kwargs) using SciPy's solve_ivp (RK45).
    
    Returns:
        t_steps: Evaluated time points
        y_steps: Solved values at those time points
    """
    solution = None 
    # We pass args via a lambda or direct integration mapping
    # solve_ivp expects func(t, y) so we freeze the extra kwargs
    
    
    
    
    # solve_ivp returns y as a 2D array, we flatten it to 1D for consistency
    return solution.t, solution.y[0]