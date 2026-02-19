import numpy as np
import pandas as pd

def label_regimes(df, method='sma_crossover'):
    """
    Generates ground truth labels for market regimes.
    0: Bear, 1: Bull
    """
    df = df.copy()
    
    if method == 'sma_crossover':
        # Simple Golden Cross / Death Cross rule
        # If Price > SMA(200) => Bull (1)
        # If Price < SMA(200) => Bear (0)
        # We use a shift to ensure we are predicting "next day" based on current state, 
        # but for training labels we usually want the concurrent state or look-forward return.
        # Here we define the regime of the *current* day.
        
        # Ensure SMA_200 exists
        if 'SMA_200' not in df.columns:
            # Calculate if missing (fallback)
            df['SMA_200'] = df['Adj Close'].rolling(window=200).mean()
        
        df['Regime'] = np.where(df['Adj Close'] > df['SMA_200'], 1, 0)
        
    elif method == 'forward_returns':
        # If next 20 days return is positive => Bull, else Bear
        lookahead = 20
        df['Future_Return'] = df['Adj Close'].shift(-lookahead) / df['Adj Close'] - 1
        df['Regime'] = np.where(df['Future_Return'] > 0, 1, 0)
        df.dropna(subset=['Future_Return'], inplace=True)
        
    return df['Regime']
