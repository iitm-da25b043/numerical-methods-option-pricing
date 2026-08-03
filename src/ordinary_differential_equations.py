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
    t_start, t_end = t_span
    t_steps = np.arange(t_start, t_end + dt, dt)
    y_steps = np.zeros(len(t_steps))
    
    y_steps[0] = y0
    
    for i in range(len(t_steps) - 1):
        t = t_steps[i]
        y = y_steps[i]
        # Euler step: y_{n+1} = y_n + dt * f(t_n, y_n)
        y_steps[i+1] = y + dt * func(t, y, **kwargs)
        
    return t_steps, y_steps

def scipy_solve(func, y0, t_span, **kwargs):
    """
    Solves an ODE dy/dt = func(t, y, **kwargs) using SciPy's solve_ivp (RK45).
    
    Returns:
        t_steps: Evaluated time points
        y_steps: Solved values at those time points
    """
    # We pass args via a lambda or direct integration mapping
    # solve_ivp expects func(t, y) so we freeze the extra kwargs
    ode_func = lambda t, y: func(t, y, **kwargs)
    
    solution = solve_ivp(ode_func, t_span, [y0], method='RK45')
    
    # solve_ivp returns y as a 2D array, we flatten it to 1D for consistency
    return solution.t, solution.y[0]