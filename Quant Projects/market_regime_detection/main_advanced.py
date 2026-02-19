import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from data_loader import fetch_data
from features import engineer_features
from labeler import label_regimes
from models import MarketRegimeModel
from sklearn.model_selection import train_test_split

def backtest_strategy(df, predictions):
    """
    Simple backtest: 
    - If Bull (1): Hold Asset
    - If Bear (0): Switch to Cash (0 return)
    """
    df['Pred_Regime'] = predictions
    df['Strategy_Return'] = df['Returns'] * df['Pred_Regime'].shift(1) # Shift 1 to avoid lookahead bias in execution
    df['Strategy_Return'].fillna(0, inplace=True)
    
    df['Buy_Hold_Cum'] = (1 + df['Returns']).cumprod()
    df['Strategy_Cum'] = (1 + df['Strategy_Return']).cumprod()
    
    return df

def plot_results(df):
    plt.figure(figsize=(14, 10))
    
    # Plot 1: Price and Regimes
    plt.subplot(2, 1, 1)
    plt.plot(df.index, df['Adj Close'], label='Price', color='black', alpha=0.6)
    
    # Highlight Bull regimes
    bull_dates = df[df['Pred_Regime'] == 1].index
    if len(bull_dates) > 0:
        plt.scatter(bull_dates, df.loc[bull_dates]['Adj Close'], color='green', s=1, label='Predicted Bull', alpha=0.5)
        
    bear_dates = df[df['Pred_Regime'] == 0].index
    if len(bear_dates) > 0:
        plt.scatter(bear_dates, df.loc[bear_dates]['Adj Close'], color='red', s=1, label='Predicted Bear', alpha=0.5)
        
    plt.title('Predicted Market Regimes')
    plt.legend()
    plt.grid(True)
    
    # Plot 2: Backtest Performance
    plt.subplot(2, 1, 2)
    plt.plot(df.index, df['Buy_Hold_Cum'], label='Buy & Hold', color='gray')
    plt.plot(df.index, df['Strategy_Cum'], label='Regime Strategy', color='blue')
    plt.title('Backtest Performance')
    plt.legend()
    plt.grid(True)
    
    plt.tight_layout()
    plt.savefig('advanced_regime_results.png')
    print("Results saved to 'advanced_regime_results.png'")

def main():
    ticker = '^GSPC' # S&P 500
    print(f"1. Fetching Data for {ticker}...")
    df = fetch_data(ticker, start_date='2000-01-01')
    
    print("2. Engineering Features...")
    df = engineer_features(df)
    
    print("3. Labeling Regimes (Ground Truth)...")
    df['Target'] = label_regimes(df, method='sma_crossover')
    
    # Drop NaNs created by labeling/features
    df.dropna(inplace=True)
    
    # Features & Target
    feature_cols = ['Vol_21', 'Vol_63', 'Dist_SMA_50', 'Dist_SMA_200', 'RSI', 'MACD', 'Drawdown']
    X = df[feature_cols].copy()
    y = df['Target'].copy()
    
    # Split Data (Time Series Split - no shuffle)
    # Train on first 80%, Test on last 20%
    train_size = int(len(df) * 0.8)
    X_train, X_test = X.iloc[:train_size], X.iloc[train_size:]
    y_train, y_test = y.iloc[:train_size], y.iloc[train_size:]
    
    print(f"Training on {len(X_train)} samples, Testing on {len(X_test)} samples.")
    
    # Train Models
    models_to_train = ['rf', 'lr', 'xgb']
    # LSTM disabled due to TensorFlow environment issues
    
    best_acc = 0
    best_model = None
    best_model_name = ""
    
    for m_name in models_to_train:
        print(f"\n--- Training {m_name.upper()} ---")
        try:
            model = MarketRegimeModel(m_name)
            model.train(X_train, y_train)
            metrics = model.evaluate(X_test, y_test)
            print(metrics)
            
            if metrics['Accuracy'] > best_acc:
                best_acc = metrics['Accuracy']
                best_model = model
                best_model_name = m_name
        except Exception as e:
            print(f"Failed to train {m_name}: {e}")
            
    # Visualize Best Model
    if best_model:
        print(f"\nBest Model: {best_model_name} with Accuracy {best_acc:.2f}")
        
        # Predict on ALL data for visualization
        # Note: This includes training data, but it's just for visualization of the regime distinctness
        # Ideally we only visualize test data or full OOS
        # Let's visualize the Test portion mainly + some context
        
        # We need to run predict on the full df to align with indices easily
        all_preds = best_model.predict(X)
        df_results = df.copy()
        df_results['Pred_Regime'] = all_preds
        
        # Run Backtest
        df_results = backtest_strategy(df_results, df_results['Pred_Regime'])
        
        # Plot
        plot_results(df_results)
        
        # Print Strategy metrics
        total_return_bh = df_results['Buy_Hold_Cum'].iloc[-1] - 1
        total_return_strat = df_results['Strategy_Cum'].iloc[-1] - 1
        print(f"\nBacktest Results (Full Period):")
        print(f"Buy & Hold Return: {total_return_bh*100:.2f}%")
        print(f"Strategy Return: {total_return_strat*100:.2f}%")

if __name__ == "__main__":
    main()
