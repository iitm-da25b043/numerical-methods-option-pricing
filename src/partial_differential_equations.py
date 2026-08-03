import numpy as np
from scipy.integrate import solve_ivp


def price_call_fdm_scratch(S_target, K, T, r, sigma, S_max, M, N):
    """Price a European Call Option using the Explicit Finite Difference Method from scratch.

    Mathematical Context:
    ---------------------
    The Black-Scholes PDE for a derivative $V(S, t)$ is given by:
        ∂V/∂t + 0.5 * σ² * S² * (∂²V/∂S²) + r * S * (∂V/∂S) - r * V = 0

    To solve this backward in time from expiry (t = T) to today (t = 0), we discretize:
        - Asset space: S ∈ [0, S_max] into M equal subintervals of size dS = S_max / M.
          Grid points are S_i = i * dS for i = 0, 1, ..., M.
        - Time domain: t ∈ [0, T] into N equal subintervals of size dt = T / N.
          Time steps are t_j = j * dt for j = 0, 1, ..., N.

    Spatial Discretization (Central Differences at time step j+1):
        ∂V/∂S   ≈ (V_{i+1}^{j+1} - V_{i-1}^{j+1}) / (2 * dS)
        ∂²V/∂S² ≈ (V_{i+1}^{j+1} - 2 * V_i^{j+1} + V_{i-1}^{j+1}) / (dS²)

    Time Discretization (Forward Difference in backward time):
        ∂V/∂t   ≈ (V_i^{j+1} - V_i^j) / dt

    Explicit Update Equation:
        Substituting the approximations yields the update formula for step j from step j+1:
            V_i^j = α_i * V_{i-1}^{j+1} + β_i * V_i^{j+1} + γ_i * V_{i+1}^{j+1}

        where:
            i   = index of asset price grid point (i = 1, 2, ..., M-1)
            α_i = 0.5 * dt * (σ² * i² - r * i)
            β_i = 1.0 - dt * (σ² * i² + r)
            γ_i = 0.5 * dt * (σ² * i² + r * i)

    Boundary and Terminal Conditions:
        1. Terminal Condition (at t = T, i.e., j = N):
           V_i^N = max(S_i - K, 0)   for all i.

        2. Boundary Condition at S = 0 (i = 0):
           V_0^j = 0   for all j.

        3. Boundary Condition at S = S_max (i = M):
           V_M^j = S_max - K * exp(-r * (T - t_j))   for all j.

    Student Instructions:
    --------------------
    1. Initialize the spatial grid `S_grid` from 0 to `S_max` with M+1 points.
    2. Set up initial option values `V` at maturity using the terminal payoff condition.
    3. Loop backward in time from j = N-1 down to 0:
       a. Compute internal grid values `V_next[1:M]` using coefficients α_i, β_i, and γ_i.
       b. Apply the boundary conditions at i = 0 and i = M for time step t_j = j * dt.
       c. Update `V` for the next backward iteration (`V = V_next.copy()`).
    4. Interpolate the computed `V` array at `S_target` using `np.interp`.

    Parameters:
    -----------
    S_target : float
        Current asset price at which to evaluate the option price.
    K : float
        Strike price.
    T : float
        Time to maturity in years.
    r : float
        Annualized risk-free interest rate.
    sigma : float
        Volatility of the underlying asset.
    S_max : float
        Upper limit of the spatial asset price grid (S_max >> K).
    M : int
        Number of spatial grid intervals (S_grid size is M + 1).
    N : int
        Number of temporal grid intervals (t_grid size is N + 1).

    Returns:
    --------
    float
        The estimated European Call Option price at S_target.
    """
    dt = T / N
    dS = S_max / M
    S_grid = np.linspace(0, S_max, M + 1)

    # 1. Terminal condition at t = T
    V = None
    V_next = None 

    # Loop backward in time from step N-1 down to 0
    for j in range(N - 1, -1, -1):
        t_current = None

        # Update internal nodes (1 to M-1)
        for i in range(1, M):
            alpha = None  
            beta = None
            gamma = None

            V_next[i] = None 

        # Apply Dirichlet boundary conditions
        V_next[0] = None 
        V_next[M] = None

        V = V_next.copy()
    # --------------------------

    return float(np.interp(S_target, S_grid, V))


def price_call_scipy(S_target, K, T, r, sigma, S_max, M):
    """Price a European Call Option using Method of Lines (MOL) and scipy.integrate.solve_ivp.

    Mathematical Context:
    ---------------------
    The Method of Lines (MOL) discretizes spatial derivatives using finite differences while
    leaving time continuous. This converts the Black-Scholes PDE into a system of coupled
    First-Order Ordinary Differential Equations (ODEs).

    Time-Transformation:
        Let τ = T - t be time-to-maturity (where τ = 0 is expiry and τ = T is today).
        The PDE transforms into an initial value problem (IVP) advancing forward in τ:
            ∂V/∂τ = 0.5 * σ² * S² * (∂²V/∂S²) + r * S * (∂V/∂S) - r * V

    Spatial Discretization at internal point S_i (where i = 1, ..., M-1):
        ∂V_i / ∂τ = RHS_i(τ, V)

        where:
            RHS_i = 0.5 * σ² * S_i² * [ (V_{i+1} - 2*V_i + V_{i-1}) / (dS²) ]
                  + r * S_i * [ (V_{i+1} - V_{i-1}) / (2 * dS) ]
                  - r * V_i

    Boundary and Initial Conditions in Forward Time (τ):
        1. Initial Condition at τ = 0 (Maturity):
           V_i(0) = max(S_i - K, 0)   for i = 0, ..., M.

        2. Boundary Condition at S = 0 (i = 0):
           dV_0 / dτ = 0   (since V_0(τ) = 0 for all τ)

        3. Boundary Condition at S = S_max (i = M):
           V_M(τ) = S_max - K * exp(-r * τ)
           Taking derivative with respect to τ yields:
           dV_M / dτ = r * K * exp(-r * τ)

    Student Instructions:
    --------------------
    1. Define `bsm_ode_system(tau, V)` which computes dV/dtau for the spatial vector V.
    2. Enforce the boundary derivatives at index 0 and M:
       - dV/dtau[0] = 0
       - dV/dtau[M] = r * K * exp(-r * tau)
    3. Loop through internal spatial nodes i = 1 to M-1 to calculate dV/dtau[i] using
       central difference formulas for (∂V/∂S) and (∂²V/∂S²).
    4. Call `solve_ivp` with `bsm_ode_system` from `tau = 0` to `tau = T`.
    5. Extract the solution vector at `tau = T` and interpolate at `S_target`.

    Parameters:
    -----------
    S_target : float
        Current asset price at which to evaluate the option price.
    K : float
        Strike price.
    T : float
        Time to maturity in years.
    r : float
        Annualized risk-free interest rate.
    sigma : float
        Volatility of the underlying asset.
    S_max : float
        Upper limit of the spatial asset price grid (S_max >> K).
    M : int
        Number of spatial grid intervals (S_grid size is M + 1).

    Returns:
    --------
    float
        The estimated European Call Option price at S_target.
    """
    dS = S_max / M
    S_grid = np.linspace(0, S_max, M + 1)

    # Initial condition at tau = 0 (Maturity)
    V_initial = np.maximum(S_grid - K, 0.0)

    def bsm_ode_system(tau, V):
        """Defines dV/dtau = RHS(tau, V) for all grid points."""
        dVdtau = np.zeros_like(V)

        # Boundary conditions derivatives
        dVdtau[0] = 0.0
        dVdtau[M] = r * K * np.exp(-r * tau)

        
        # Central finite differences for internal grid nodes (1 to M-1)
        for i in range(1, M):
            S_i = None 

            # Spatial derivative approximations
            dV_dS = None 
            d2V_dS2 = None 

            # Black-Scholes operator
            dVdtau[i] = None
        # --------------------------
        return dVdtau

    # Integrate the ODE system from tau = 0 to tau = T
    solution = solve_ivp(bsm_ode_system, [0, T], V_initial, method="RK45", t_eval=[T])
    V_final = solution.y[:, -1]

    return float(np.interp(S_target, S_grid, V_final))