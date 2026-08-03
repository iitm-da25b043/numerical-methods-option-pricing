import numpy as np
from scipy.integrate import solve_ivp

def price_call_fdm_scratch(S_target, K, T, r, sigma, S_max, M, N):
    dt = T / N
    dS = S_max / M
    
    S_grid = np.linspace(0, S_max, M + 1)
    V = np.maximum(S_grid - K, 0) # Terminal condition at t = T
    
    # Preallocate an array to hold updates
    V_next = np.zeros_like(V)
    
    # Loop backward in time from step N-1 down to 0
    for j in range(N - 1, -1, -1):
        t_current = j * dt
        
        # Internal node updates
        for i in range(1, M):
            # Coefficients adjusted for backward-in-time propagation
            alpha = 0.5 * dt * (sigma**2 * i**2 - r * i)
            beta = 1.0 - dt * (sigma**2 * i**2 + r)
            gamma = 0.5 * dt * (sigma**2 * i**2 + r * i)
            
            V_next[i] = alpha * V[i-1] + beta * V[i] + gamma * V[i+1]
            
        # Apply boundary conditions
        V_next[0] = 0.0
        V_next[M] = S_max - K * np.exp(-r * (T - t_current))
        
        # Slide values to the current time step
        V = V_next.copy()
        
    return np.interp(S_target, S_grid, V)

def price_call_scipy(S_target, K, T, r, sigma, S_max, M):
    """
    Price a European Call option using the Method of Lines and scipy.integrate.solve_ivp.
    """
    dS = S_max / M
    S_grid = np.linspace(0, S_max, M + 1)
    
    # Initial condition at t = 0 (transformed to forward time tau = T - t)
    # At tau = 0 (maturity), V = max(S - K, 0)
    V_initial = np.maximum(S_grid - K, 0)
    
    def bsm_ode_system(tau, V):
        """Defines dV/dtau = RHS for internal grid points."""
        dVdtau = np.zeros_like(V)
        
        # Dirichlet Boundary Conditions
        dVdtau[0] = 0 
        # Boundary at S_max: dV/dtau matches the time derivative of analytical boundary
        dVdtau[M] = r * K * np.exp(-r * tau)
        
        # --- STUDENT CODE HERE ---
        # Central differences for internal nodes (1 to M-1)
        for i in range(1, M):
            S_i = S_grid[i]
            
            # Finite difference approximations for spatial derivatives
            dV_dS = (V[i+1] - V[i-1]) / (2 * dS)
            d2V_dS2 = (V[i+1] - 2 * V[i] + V[i-1]) / (dS**2)
            
            # Black-Scholes operator (Right hand side of dV/dtau)
            dVdtau[i] = 0.5 * (sigma**2) * (S_i**2) * d2V_dS2 + r * S_i * dV_dS - r * V[i]
        # --------------------------
        return dVdtau

    # Solve from tau = 0 to tau = T
    solution = solve_ivp(bsm_ode_system, [0, T], V_initial, method='RK45', t_eval=[T])
    V_final = solution.y[:, -1]
    
    return np.interp(S_target, S_grid, V_final)