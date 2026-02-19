import yfinance as yf
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from hmmlearn.hmm import GaussianHMM

def get_data(ticker='SPY', start_date='2000-01-01'):
    """
    Fetches historical data for a market index.
    """
    data = yf.download(ticker, start=start_date, progress=False)
    
    if isinstance(data.columns, pd.MultiIndex):
        if 'Adj Close' in data.columns.levels[0]:
            data = data['Adj Close']
        elif 'Close' in data.columns.levels[0]:
            data = data['Close']
    else:
        if 'Adj Close' in data.columns:
            data = data['Adj Close']
        elif 'Close' in data.columns:
            data = data['Close']

    # If data is a Series (single ticker), convert to DataFrame or keep as Series but ensure it's numeric
    if isinstance(data, pd.DataFrame):
        if len(data.columns) == 1:
            data = data.iloc[:, 0]
            
    return data

def fit_hmm(data, n_components=2):
    """
    Fits a Gaussian HMM to the returns data to identify market regimes.
    Assumes 2 components: Bull (Low Vol, High Return) and Bear (High Vol, Low/Neg Return).
    """
    # Calculate returns and reshaping for HMM
    returns = np.log(data / data.shift(1)).dropna()
    X = returns.values.reshape(-1, 1)

    # Fit HMM
    model = GaussianHMM(n_components=n_components, covariance_type="diag", n_iter=1000)
    model.fit(X)

    # Predict hidden states
    hidden_states = model.predict(X)
    
    # Analyze regimes to label them (0 or 1)
    # We expect the "Bear" state to have higher volatility (variance)
    # The "Bull" state to have lower volatility
    
    # Variances of each component
    # For covariance_type="diag" and 1 feature, covars_ is (n_components, n_features)
    # We just want the variance for each component
    variances = model.covars_.flatten()
    
    # Sort states by variance: Lower variance = Bull, Higher variance = Bear
    # If state 0 has lower variance, map 0->Bull, 1->Bear
    # If state 1 has lower variance, map 1->Bull, 0->Bear
    
    sorted_idx = np.argsort(variances)
    bull_state = sorted_idx[0]
    bear_state = sorted_idx[1]
    
    print(f"Bull State Index: {bull_state} (Variance: {variances[bull_state]:.6f})")
    print(f"Bear State Index: {bear_state} (Variance: {variances[bear_state]:.6f})")
    
    # Create a DataFrame for plotting
    df_regimes = pd.DataFrame(index=returns.index)
    df_regimes['Price'] = data.loc[returns.index]
    df_regimes['Return'] = returns
    df_regimes['State'] = hidden_states
    
    # Map raw states to readable labels
    df_regimes['Regime'] = np.where(df_regimes['State'] == bull_state, 'Bull', 'Bear')
    
    return df_regimes

def plot_regimes(df_regimes):
    """
    Plots the asset price colored by the detected market regime.
    """
    # Separate data for plotting
    bull_data = df_regimes[df_regimes['Regime'] == 'Bull']
    bear_data = df_regimes[df_regimes['Regime'] == 'Bear']
    
    plt.figure(figsize=(14, 7))
    plt.plot(df_regimes.index, df_regimes['Price'], color='gray', alpha=0.3, label='Price')
    
    # We scatter plot the points to show the regime colors
    # For a continuous line with changing colors, we can use iterating segments or scatter with s=1
    plt.scatter(bull_data.index, bull_data['Price'], s=10, c='green', label='Bull Regime', alpha=0.6)
    plt.scatter(bear_data.index, bear_data['Price'], s=10, c='red', label='Bear Regime', alpha=0.6)
    
    plt.title('Market Regime Detection (Gaussian HMM)')
    plt.xlabel('Date')
    plt.ylabel('Price')
    plt.legend()
    plt.grid(True)
    plt.savefig('market_regimes.png')
    print("Market Regimes plot saved as 'market_regimes.png'")
    # plt.show() # Uncomment if running in an environment with display

def main():
    ticker = '^GSPC' # S&P 500
    print(f"Fetching data for: {ticker}")
    data = get_data(ticker)
    
    if data.empty:
        print("No data fetched.")
        return

    print("Fitting HMM to detect market regimes...")
    try:
        df_regimes = fit_hmm(data)
    except Exception as e:
        print(f"Error fitting HMM: {e}")
        return

    print("Plotting results...")
    plot_regimes(df_regimes)
    
    print("\nRecent Regime Changes:")
    print(df_regimes.tail(10)[['Price', 'Regime']])

if __name__ == "__main__":
    main()
