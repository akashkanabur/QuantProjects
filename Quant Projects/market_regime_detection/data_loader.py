import yfinance as yf
import pandas as pd

def fetch_data(ticker='^NSEI', start_date='2010-01-01', end_date=None):
    """
    Fetches daily market data for a given ticker.
    """
    print(f"Fetching data for {ticker}...")
    data = yf.download(ticker, start=start_date, end=end_date, progress=False)
    
    # Handle MultiIndex columns if necessary (yfinance update)
    if isinstance(data.columns, pd.MultiIndex):
        # Flatten simple MultiIndex if possible or extract Close/Adj Close
        if 'Adj Close' in data.columns.levels[0]:
            # Reconstruct DataFrame with single level columns
            df = pd.DataFrame()
            df['Open'] = data['Open'][ticker] if ticker in data['Open'].columns else data['Open'].iloc[:,0]
            df['High'] = data['High'][ticker] if ticker in data['High'].columns else data['High'].iloc[:,0]
            df['Low'] = data['Low'][ticker] if ticker in data['Low'].columns else data['Low'].iloc[:,0]
            df['Close'] = data['Close'][ticker] if ticker in data['Close'].columns else data['Close'].iloc[:,0]
            df['Adj Close'] = data['Adj Close'][ticker] if ticker in data['Adj Close'].columns else data['Adj Close'].iloc[:,0]
            df['Volume'] = data['Volume'][ticker] if ticker in data['Volume'].columns else data['Volume'].iloc[:,0]
            data = df
    
    # Ensure typical columns exist
    if 'Adj Close' not in data.columns and 'Close' in data.columns:
        data['Adj Close'] = data['Close']
        
    return data
