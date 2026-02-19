import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import norm
import time

class MonteCarloOptionPricer:
    """
    Monte Carlo Simulator for pricing European Call and Put options
    using Geometric Brownian Motion (GBM).
    """

    def __init__(self, S0, K, T, r, sigma, num_simulations=10000, num_steps=252):
        """
        Initialize the simulator parameters.

        Parameters:
        S0 (float): Initial stock price
        K (float): Strike price
        T (float): Time to maturity (in years)
        r (float): Risk-free interest rate (annualized)
        sigma (float): Volatility (annualized standard deviation)
        num_simulations (int): Number of Monte Carlo simulation paths
        num_steps (int): Number of time steps in the simulation (for path visualization)
        """
        self.S0 = S0
        self.K = K
        self.T = T
        self.r = r
        self.sigma = sigma
        self.num_simulations = num_simulations
        self.num_steps = num_steps
        self.dt = T / num_steps
        self.simulated_paths = None

    def simulate_paths(self):
        """
        Simulate future stock price paths using Geometric Brownian Motion.
        
        S_t = S_{t-1} * exp((r - 0.5 * sigma^2) * dt + sigma * sqrt(dt) * Z)
        """
        np.random.seed(42)  # For reproducibility

        # Initialize price matrix (rows=steps, cols=simulations)
        # We add 1 to num_steps to include the initial price at t=0
        self.simulated_paths = np.zeros((self.num_steps + 1, self.num_simulations))
        self.simulated_paths[0] = self.S0

        # Generate random shocks
        Z = np.random.standard_normal((self.num_steps, self.num_simulations))
        
        # Precompute constants for the GBM formula
        drift = (self.r - 0.5 * self.sigma**2) * self.dt
        diffusion = self.sigma * np.sqrt(self.dt)

        # Vectorized simulation loop
        for t in range(1, self.num_steps + 1):
            self.simulated_paths[t] = self.simulated_paths[t-1] * np.exp(drift + diffusion * Z[t-1])

    def price_option(self, option_type='call'):
        """
        Calculate the option price based on the simulated paths.

        Parameters:
        option_type (str): 'call' or 'put'

        Returns:
        float: Estimated option price
        float: Standard error of the estimate
        """
        if self.simulated_paths is None:
            self.simulate_paths()

        # Get the terminal prices (prices at maturity T)
        S_T = self.simulated_paths[-1]

        # Calculate payoffs
        if option_type.lower() == 'call':
            payoffs = np.maximum(S_T - self.K, 0)
        elif option_type.lower() == 'put':
            payoffs = np.maximum(self.K - S_T, 0)
        else:
            raise ValueError("option_type must be 'call' or 'put'")

        # Discount payoffs to present value
        discount_factor = np.exp(-self.r * self.T)
        present_values = payoffs * discount_factor

        # Calculate price and standard error
        price = np.mean(present_values)
        std_error = np.std(present_values) / np.sqrt(self.num_simulations)

        return price, std_error

    def black_scholes_price(self, option_type='call'):
        """
        Calculate the analytical Black-Scholes price for verification.
        """
        d1 = (np.log(self.S0 / self.K) + (self.r + 0.5 * self.sigma**2) * self.T) / (self.sigma * np.sqrt(self.T))
        d2 = d1 - self.sigma * np.sqrt(self.T)

        if option_type.lower() == 'call':
            price = self.S0 * norm.cdf(d1) - self.K * np.exp(-self.r * self.T) * norm.cdf(d2)
        elif option_type.lower() == 'put':
            price = self.K * np.exp(-self.r * self.T) * norm.cdf(-d2) - self.S0 * norm.cdf(-d1)
        else:
            raise ValueError("option_type must be 'call' or 'put'")
        
        return price

    def plot_paths(self, num_paths_to_plot=50, save_path='simulation_paths.png'):
        """
        Plot a subset of the simulated stock price paths and save to file.
        """
        if self.simulated_paths is None:
            self.simulate_paths()
        
        plt.figure(figsize=(10, 6))
        plt.plot(self.simulated_paths[:, :num_paths_to_plot])
        plt.title(f'Monte Carlo Simulation: {num_paths_to_plot} Stock Price Paths')
        plt.xlabel('Time Steps')
        plt.ylabel('Stock Price')
        plt.grid(True, alpha=0.3)
        plt.savefig(save_path)
        plt.close()
        print(f"Path simulation plot saved to {save_path}")

    def plot_convergence(self, option_type='call', save_path='convergence_plot.png'):
        """
        Plot the convergence of the Monte Carlo price estimate as the number of simulations increases.
        """
        if self.simulated_paths is None:
            self.simulate_paths()
            
        # transformative calculation for convergence
        S_T = self.simulated_paths[-1]
        if option_type.lower() == 'call':
            payoffs = np.maximum(S_T - self.K, 0)
        elif option_type.lower() == 'put':
            payoffs = np.maximum(self.K - S_T, 0)
            
        discount_factor = np.exp(-self.r * self.T)
        discounted_payoffs = payoffs * discount_factor
        
        # Calculate cumulative mean
        cumulative_prices = np.cumsum(discounted_payoffs) / np.arange(1, self.num_simulations + 1)
        
        analytical_price = self.black_scholes_price(option_type)
        
        plt.figure(figsize=(10, 6))
        plt.plot(cumulative_prices, label='Monte Carlo Estimate')
        plt.axhline(y=analytical_price, color='r', linestyle='--', label='Black-Scholes Price')
        plt.title(f'Monte Carlo Convergence: {option_type.title()} Option Price')
        plt.xlabel('Number of Simulations')
        plt.ylabel('Option Price')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.savefig(save_path)
        plt.close()
        print(f"Convergence plot saved to {save_path}")

# Example Usage
if __name__ == "__main__":
    # Parameters
    S0 = 100      # Initial stock price
    K = 100       # Strike price
    T = 1.0       # Time to maturity (1 year)
    r = 0.05      # Risk-free rate (5%)
    sigma = 0.2   # Volatility (20%)
    
    # Simulation settings
    num_sims = 10000
    num_steps = 252 # Daily steps

    print(f"--- Monte Carlo Option Pricing Simulator ---")
    print(f"Parameters: S0={S0}, K={K}, T={T}, r={r}, sigma={sigma}")
    print(f"Simulations: {num_sims}, Steps: {num_steps}\n")

    start_time = time.time()
    pricer = MonteCarloOptionPricer(S0, K, T, r, sigma, num_simulations=num_sims, num_steps=num_steps)
    
    # Run Simulation
    pricer.simulate_paths()
    
    # Calculate Prices
    mc_call_price, mc_call_se = pricer.price_option('call')
    mc_put_price, mc_put_se = pricer.price_option('put')
    
    # Analytical Prices (Black-Scholes)
    bs_call_price = pricer.black_scholes_price('call')
    bs_put_price = pricer.black_scholes_price('put')
    
    end_time = time.time()

    print(f"Call Option Price (Monte Carlo): {mc_call_price:.4f} +/- {mc_call_se:.4f}")
    print(f"Call Option Price (Black-Scholes): {bs_call_price:.4f}")
    print(f"Difference: {abs(mc_call_price - bs_call_price):.4f}\n")

    print(f"Put Option Price (Monte Carlo): {mc_put_price:.4f} +/- {mc_put_se:.4f}")
    print(f"Put Option Price (Black-Scholes): {bs_put_price:.4f}")
    print(f"Difference: {abs(mc_put_price - bs_put_price):.4f}")
    
    print(f"\nComputation Time: {end_time - start_time:.4f} seconds")

    # Generate plots
    pricer.plot_paths(save_path='simulation_paths.png')
    pricer.plot_convergence(option_type='call', save_path='call_convergence.png')
    pricer.plot_convergence(option_type='put', save_path='put_convergence.png')
