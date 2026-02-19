import yfinance as yf
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

def get_data(tickers, start_date='2020-01-01'):
    """
    Fetches historical adjusted close prices for the given tickers.
    """
    data = yf.download(tickers, start=start_date, progress=False)
    
    # Check if 'Adj Close' is in the top level of columns (MultiIndex)
    if isinstance(data.columns, pd.MultiIndex):
        if 'Adj Close' in data.columns.levels[0]:
            return data['Adj Close']
        elif 'Close' in data.columns.levels[0]:
            return data['Close']
    
    # If not MultiIndex or 'Adj Close' not found, try to access directly or return data
    if 'Adj Close' in data.columns:
        return data['Adj Close']
    elif 'Close' in data.columns:
        return data['Close']
        
    return data

def simulate_portfolios(data, num_portfolios=10000, risk_free_rate=0.02):
    """
    Simulates random portfolios to generate the Efficient Frontier.
    """
    log_returns = np.log(data / data.shift(1)).dropna()
    num_assets = len(data.columns)
    
    results = np.zeros((3, num_portfolios))
    weights_record = []

    # Pre-calculate mean returns and covariance matrix
    # Annualize them
    mean_returns = log_returns.mean()
    cov_matrix = log_returns.cov()

    for i in range(num_portfolios):
        weights = np.random.random(num_assets)
        weights /= np.sum(weights)
        weights_record.append(weights)
        
        # Annualized portfolio return
        portfolio_return = np.sum(weights * mean_returns) * 252
        
        # Annualized portfolio volatility
        portfolio_std_dev = np.sqrt(np.dot(weights.T, np.dot(cov_matrix * 252, weights)))
        
        # Sharpe Ratio
        results[0,i] = portfolio_return
        results[1,i] = portfolio_std_dev
        results[2,i] = (portfolio_return - risk_free_rate) / portfolio_std_dev

    return results, weights_record

def plot_efficient_frontier(results, max_sharpe_idx, min_vol_idx):
    """
    Plots the simulated portfolios, the Efficient Frontier, and highlights optimal portfolios.
    """
    plt.figure(figsize=(10, 6))
    plt.scatter(results[1,:], results[0,:], c=results[2,:], cmap='viridis', marker='o', s=10, alpha=0.3)
    plt.colorbar(label='Sharpe Ratio')
    plt.scatter(results[1,max_sharpe_idx], results[0,max_sharpe_idx], marker='*', color='r', s=500, label='Max Sharpe Ratio')
    plt.scatter(results[1,min_vol_idx], results[0,min_vol_idx], marker='*', color='b', s=500, label='Min Volatility')
    plt.title('Simulated Portfolio Optimization (Efficient Frontier)')
    plt.xlabel('Annualized Volatility')
    plt.ylabel('Annualized Return')
    plt.legend()
    plt.grid(True)
    plt.savefig('efficient_frontier.png')
    print("Efficient Frontier plot saved as 'efficient_frontier.png'")
    # plt.show() # Uncomment if running in an environment with display

def main():
    # Define tickers
    tickers = ['AAPL', 'MSFT', 'GOOG', 'AMZN', 'TSLA', 'JPM', 'JNJ', 'V']
    
    print(f"Fetching data for: {tickers}")
    data = get_data(tickers)
    
    if data.empty:
        print("No data fetched. Check your internet connection or ticker symbols.")
        return

    print("Simulating 10,000 portfolios...")
    results, weights_record = simulate_portfolios(data)
    
    # Locate the optimal portfolios
    max_sharpe_idx = np.argmax(results[2])
    min_vol_idx = np.argmin(results[1])

    max_sharpe_return = results[0, max_sharpe_idx]
    max_sharpe_std = results[1, max_sharpe_idx]
    max_sharpe_allocation = pd.DataFrame(weights_record[max_sharpe_idx], index=data.columns, columns=['allocation'])
    max_sharpe_allocation.allocation = [round(i*100, 2)for i in max_sharpe_allocation.allocation]
    
    min_vol_return = results[0, min_vol_idx]
    min_vol_std = results[1, min_vol_idx]
    min_vol_allocation = pd.DataFrame(weights_record[min_vol_idx], index=data.columns, columns=['allocation'])
    min_vol_allocation.allocation = [round(i*100, 2)for i in min_vol_allocation.allocation]

    print("-" * 40)
    print("Max Sharpe Ratio Portfolio Allocation\n")
    print(f"Annualized Return: {round(max_sharpe_return,2)}")
    print(f"Annualized Volatility: {round(max_sharpe_std, 2)}")
    print("\n")
    print(max_sharpe_allocation)
    print("-" * 40)
    print("Min Volatility Portfolio Allocation\n")
    print(f"Annualized Return: {round(min_vol_return,2)}")
    print(f"Annualized Volatility: {round(min_vol_std, 2)}")
    print("\n")
    print(min_vol_allocation)
    
    plot_efficient_frontier(results, max_sharpe_idx, min_vol_idx)

if __name__ == "__main__":
    main()
