import math
import random

# Exercise 1 : Monte Carlo Pi Estimator
class MonteCarloPiEstimator:

    def __init__(self, seed: int = None):
        self.seed = seed
        if self.seed is not None:
            random.seed(self.seed)

    def is_inside_circle(self, x: float, y: float) -> bool:
        return None

    def estimate(self, num_samples: int) -> float:
        if self.seed is not None:
            random.seed(self.seed)

        inside_count = 0
        for _ in range(num_samples):
            x = None
            y = None
            if self.is_inside_circle(x, y):
                pass

        return 4.0 * (inside_count / num_samples)


# Exercise 2: Generate asset paths for estimating pricing using Monte Carlo simulations
def generate_asset_paths(S0, mu, sigma, T, steps, paths):
    """
    Generates simulated stock price paths using Geometric Brownian Motion (GBM).
    
    Formula for each step:
    S_t = S_{t-1} * exp((mu - 0.5 * sigma^2) * dt + sigma * Z * sqrt(dt))
    where Z is a standard normal random variable (mean=0, std=1).
    
    Parameters:
    S0 (float): Initial stock price
    mu (float): Expected annual return (drift)
    sigma (float): Annual volatility
    T (float): Time to maturity in years
    steps (int): Number of time steps per path
    paths (int): Number of simulated paths
    
    Returns:
    list of lists: A 2D list of shape (paths, steps + 1) where each row 
                   is a simulated price path starting with S0.
    """
    dt = T / steps
    # Pre-calculating deterministic parts of the exponent for performance
    drift = (mu - 0.5 * sigma ** 2) * dt
    diffusion_scale = sigma * math.sqrt(dt)
    
    all_paths = []
    
    for _ in range(paths):
        # Every path begins at the initial asset price S0
        path = [S0]
        current_price = S0
        
        for _ in range(steps):
            # Generate a standard normal random variable Z ~ N(0, 1)
            Z = None 
            
            # Apply the log-normal asset step update
            current_price *= None 
            path.append(current_price)
            
        all_paths.append(path)
        
    return all_paths

# This function need not be changed. This does not have Monte Carlo calculation
def price_european_call(S0, K, r, sigma, T, paths, steps=100):
    """
    Prices a European Call Option using Monte Carlo simulation.
    
    A European call option gives the holder the right to buy a stock at strike K at time T.
    The payoff at maturity is max(S_T - K, 0). 
    The present value is the average payoff discounted back at the risk-free rate: exp(-r * T).
    
    Parameters:
    S0 (float): Initial stock price
    K (float): Strike price
    r (float): Risk-free interest rate (acts as mu in risk-neutral pricing)
    sigma (float): Volatility
    T (float): Time to maturity in years
    paths (int): Number of simulations
    
    Returns:
    float: Estimated option price
    """
    # Generate asset paths under the risk-neutral measure (where drift mu = risk-free rate r)
    simulated_paths = generate_asset_paths(
        S0=S0, 
        mu=r, 
        sigma=sigma, 
        T=T, 
        steps=steps, 
        paths=paths
    )
    
    total_payoff = 0.0
    
    for path in simulated_paths:
        # S_T is the final price at the terminal step of the path
        S_T = path[-1]
        
        # Call option payoff: max(S_T - K, 0)
        payoff = max(S_T - K, 0.0)
        total_payoff += payoff
        
    # Calculate expected value (average payoff across all scenarios)
    average_payoff = total_payoff / paths
    
    # Discount the expected payoff back to present value using continuous compounding
    option_price = math.exp(-r * T) * average_payoff
    
    return option_price