import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from typing import Tuple, Optional, List

def create_enhanced_features(df, window_sizes=[5, 10, 20]):
    df_enhanced = df.copy()

    df_enhanced['Return'] = df_enhanced['Close'].pct_change(periods=1)

    # Price-based features
    df_enhanced['HL_Ratio'] = (df['High'] - df['Low']) / df['Close']
    df_enhanced['OC_Ratio'] = (df['Open'] - df['Close']) / df['Close']
    
    # Moving averages and ratios
    for window in window_sizes:
        df_enhanced[f'SMA_{window}'] = df['Close'].rolling(window).mean()
        df_enhanced[f'Price_SMA_{window}_Ratio'] = df['Close'] / df_enhanced[f'SMA_{window}']
    
    # Volatility features
    for window in [5, 10, 20]:
        df_enhanced[f'Volatility_{window}d'] = df['Close'].pct_change().rolling(window).std()
    
    # Volume features
    df_enhanced['Volume_SMA_10'] = df['Volume'].rolling(10).mean()
    df_enhanced['Volume_Ratio'] = df['Volume'] / df_enhanced['Volume_SMA_10']
    
    # RSI
    def calculate_rsi(prices, window=14):
        delta = prices.diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=window).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=window).mean()
        rs = gain / loss
        return 100 - (100 / (1 + rs))
    
    df_enhanced['RSI'] = calculate_rsi(df['Close'])
    
    # Lagged features
    for lag in [1, 2, 3]:
        df_enhanced[f'Return_lag_{lag}'] = df_enhanced['Return'].shift(lag)
    
    return df_enhanced


def create_enhanced_features_v2(df: pd.DataFrame, window_size: int = 21) -> pd.DataFrame:
    """
    Create enhanced technical features from OHLCV data.
    
    Args:
        df: DataFrame with columns Date, Open, High, Low, Close, Volume
        window_size: Size of rolling window for feature calculation
        
    Returns:
        DataFrame with enhanced features
    """
    df = df.copy()
    df = df.sort_values('Date').reset_index(drop=True)
    
    # Price-based features
    df['returns'] = df['Close'].pct_change()
    df['log_returns'] = np.log(df['Close'] / df['Close'].shift(1))
    df['high_low_range'] = (df['High'] - df['Low']) / df['Close']
    df['close_open_diff'] = (df['Close'] - df['Open']) / df['Open']
    
    # Volume features
    df['volume_change'] = df['Volume'].pct_change()
    df['volume_ma'] = df['Volume'].rolling(window=window_size).mean()
    df['volume_std'] = df['Volume'].rolling(window=window_size).std()
    df['volume_ratio'] = df['Volume'] / df['volume_ma']
    
    # Moving averages
    for period in [5, 10, 21, 50]:
        if period <= window_size:
            df[f'sma_{period}'] = df['Close'].rolling(window=period).mean()
            df[f'price_to_sma_{period}'] = df['Close'] / df[f'sma_{period}']
    
    # Exponential moving averages
    df['ema_12'] = df['Close'].ewm(span=12, adjust=False).mean()
    df['ema_26'] = df['Close'].ewm(span=26, adjust=False).mean()
    df['macd'] = df['ema_12'] - df['ema_26']
    df['macd_signal'] = df['macd'].ewm(span=9, adjust=False).mean()
    df['macd_diff'] = df['macd'] - df['macd_signal']
    
    # Volatility features
    df['returns_std'] = df['returns'].rolling(window=window_size).std()
    df['returns_std_5'] = df['returns'].rolling(window=5).std()
    df['volatility_ratio'] = df['returns_std_5'] / df['returns_std']
    
    # RSI (Relative Strength Index)
    delta = df['Close'].diff()
    gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
    rs = gain / loss
    df['rsi'] = 100 - (100 / (1 + rs))
    
    # Bollinger Bands
    df['bb_middle'] = df['Close'].rolling(window=20).mean()
    bb_std = df['Close'].rolling(window=20).std()
    df['bb_upper'] = df['bb_middle'] + (bb_std * 2)
    df['bb_lower'] = df['bb_middle'] - (bb_std * 2)
    df['bb_width'] = (df['bb_upper'] - df['bb_lower']) / df['bb_middle']
    df['bb_position'] = (df['Close'] - df['bb_lower']) / (df['bb_upper'] - df['bb_lower'])
    
    # Momentum indicators
    df['momentum'] = df['Close'] - df['Close'].shift(10)
    df['roc'] = ((df['Close'] - df['Close'].shift(10)) / df['Close'].shift(10)) * 100
    
    # Price channels
    df['high_max'] = df['High'].rolling(window=window_size).max()
    df['low_min'] = df['Low'].rolling(window=window_size).min()
    df['channel_position'] = (df['Close'] - df['low_min']) / (df['high_max'] - df['low_min'])
    
    # Trend features
    df['higher_high'] = (df['High'] > df['High'].shift(1)).astype(int)
    df['lower_low'] = (df['Low'] < df['Low'].shift(1)).astype(int)
    
    # Average True Range (ATR)
    high_low = df['High'] - df['Low']
    high_close = np.abs(df['High'] - df['Close'].shift())
    low_close = np.abs(df['Low'] - df['Close'].shift())
    true_range = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
    df['atr'] = true_range.rolling(window=14).mean()
    df['atr_percent'] = df['atr'] / df['Close']
    
    return df



def compute_target_return(df, predict_next_days):
    """
    Computes the future return over 'predict_next_days' period.
    Return_t = (Close_t+N / Close_t) - 1
    """
    df = df.copy()
    df["TargetReturn"] = df["Close"].pct_change(periods=predict_next_days).shift(-predict_next_days)
    return df

def create_feature_matrix(df, features_labels, target_col, window_size, predict_next_days):
    """
    Constructs (X, y) pairs for time series modeling.
    - X: sliding window of past features
    - y: return over next 'predict_next_days'
    """
    X, y, base_close = [], [], []
    for i in range(window_size, len(df) - predict_next_days):
        window = df.iloc[i - window_size:i][features_labels].values.flatten()
        future_return = df.iloc[i][target_col]  # This is already shifted properly
        base_price = df.iloc[i]["Close"]  # Close price at the time of prediction
        X.append(window)
        y.append(future_return)
        base_close.append(base_price)
    return np.array(X), np.array(y), np.array(base_close)

def clean_nan(X, y, base_price):
    """
    Remove rows with any NaNs
    """
    mask = ~np.isnan(X).any(axis=1) & ~np.isnan(y) & ~np.isnan(base_price)
    return X[mask], y[mask], base_price[mask]





def create_features_and_targets_forReturn(df, features_labels, target_label, window_size=10, target_shift=1):
    """
    target_shift=0 prediction target is not shifted, e.g. it is just next day after the window's last day
    target_shift=1 prediction target is shifted by 1 day, e.g. it is the day after the next day of the window
    """
    X = []  # features
    y = []  # targets
    for i in range(window_size, len(df) - target_shift):
        window = df.iloc[i - window_size:i].values.flatten()
        # target = df.iloc[i + target_shift][target_label]
        target = df.iloc[i][target_label]
        X.append(window)
        y.append(target)
    return np.array(X), np.array(y)

def create_features_and_targets(df, features_labels, target_label, window_size=10, target_shift=1):
    """
    target_shift=0 prediction target is not shifted, e.g. it is just next day after the window's last day
    target_shift=1 prediction target is shifted by 1 day, e.g. it is the day after the next day of the window
    """
    X = []  # features
    y = []  # targets
    for i in range(window_size, len(df) - target_shift):
        window = df.iloc[i - window_size:i]
        target = df.iloc[i + target_shift][target_label]
        feat = window[features_labels].values.flatten()
        X.append(feat)
        y.append(target)
    return np.array(X), np.array(y)

def create_features_and_targets_avg(df, features_labels, target_label, window_size=10, future_days=3, method="mean"):
    """
    future_days=1 is equivalent to create_features_and_targets with target_shift=1, so basically future_window will only 
    contain a single data point. Therefore, the function will effectively set the target to be the next day's features
    """
    X = []  # features
    y = []  # targets

    for i in range(window_size, len(df) - future_days):
        window = df.iloc[i - window_size:i]
        future_window = df.iloc[i:i + future_days][target_label]

        if method == "mean":
            target = future_window.mean()
        elif method == "median":
            target = future_window.median()
        else:
            raise ValueError("method must be either 'mean' or 'median'")

        feat = window[features_labels].values.flatten()
        X.append(feat)
        y.append(target)

    return np.array(X), np.array(y)



def train_val_test_split(X, y, test_size=0.15, val_fraction=0.15, simple=True, n_val_samples=3, random_state=None):
    """
    Split time-series data into train, validation, and test sets.

    Parameters:
    - X, y : numpy arrays
    - simple : if True, do simple chronological split
    - test_size : fraction of total data used for test
    - val_fraction : fraction of training data used for validation (ignored if simple=True)
    - n_val_samples : number of validation segments sampled along training timeline
    - random_state : seed for reproducibility

    Returns:
    - X_train, X_val, X_test, y_train, y_val, y_test
    """
    if simple:
        # Simple chronological split
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, shuffle=False)
        X_train, X_val, y_train, y_val = train_test_split(X_train, y_train, test_size=val_fraction, shuffle=False)
        return X_train, X_val, X_test, y_train, y_val, y_test

    # Advanced split: validation sampled from multiple parts of training
    n_samples = len(X)
    test_cut = int(n_samples * (1 - test_size))
    
    X_train_full = X[:test_cut]
    y_train_full = y[:test_cut]
    
    X_test = X[test_cut:]
    y_test = y[test_cut:]
    
    train_len = len(X_train_full)
    val_len = int(train_len * val_fraction / n_val_samples)  # length of each validation segment
    val_indices = []

    for i in range(n_val_samples):
        start = int(i * train_len / n_val_samples)
        end = start + val_len
        val_indices.extend(range(start, min(end, train_len)))
    
    val_indices = np.array(val_indices)
    train_indices = np.array([i for i in range(train_len) if i not in val_indices])
    
    X_train = X_train_full[train_indices]
    y_train = y_train_full[train_indices]
    
    X_val = X_train_full[val_indices]
    y_val = y_train_full[val_indices]
    
    return X_train, X_val, X_test, y_train, y_val, y_test


def train_val_test_split_v2(
    X: pd.DataFrame,
    y: np.ndarray,
    df_info: pd.DataFrame = None,
    test_size: float = 0.15,
    val_fraction: float = 0.15,
    simple: bool = True,
    n_val_samples: int = 3
) -> Tuple:
    """
    Split time series data into train, validation, and test sets.
    
    Args:
        X: Features DataFrame
        y: Target array
        df_info: Metadata DataFrame (optional)
        test_size: Fraction of data to use for test set (from the end)
        val_fraction: Total fraction of data to use for validation
        simple: If True, takes validation from end of remaining data after test split.
                If False, takes n_val_samples uniformly spaced across entire time.
        n_val_samples: Number of validation chunks when simple=False
        
    Returns:
        If df_info is None:
            X_train, X_val, X_test, y_train, y_val, y_test
        If df_info is provided:
            X_train, X_val, X_test, y_train, y_val, y_test, info_train, info_val, info_test
    """
    n_samples = len(X)
    
    if simple:
        # Simple split: test from end, val from end of remaining, train from beginning
        n_test = int(n_samples * test_size)
        n_val = int(n_samples * val_fraction)
        n_train = n_samples - n_test - n_val
        
        X_train = X.iloc[:n_train]
        X_val = X.iloc[n_train:n_train + n_val]
        X_test = X.iloc[n_train + n_val:]
        
        y_train = y[:n_train]
        y_val = y[n_train:n_train + n_val]
        y_test = y[n_train + n_val:]
        
        if df_info is not None:
            info_train = df_info.iloc[:n_train].reset_index(drop=True)
            info_val = df_info.iloc[n_train:n_train + n_val].reset_index(drop=True)
            info_test = df_info.iloc[n_train + n_val:].reset_index(drop=True)
        
        print("Simple Split:")
        print(f"  Train: {n_train} samples ({n_train/n_samples*100:.1f}%)")
        print(f"  Val:   {n_val} samples ({n_val/n_samples*100:.1f}%)")
        print(f"  Test:  {n_test} samples ({n_test/n_samples*100:.1f}%)")
        
    else:
        # Complex split: test from end, val uniformly distributed across time
        n_test = int(n_samples * test_size)
        total_val_size = int(n_samples * val_fraction)
        
        # Calculate samples per validation chunk
        samples_per_chunk = total_val_size // n_val_samples
        
        # Test set: from the end
        test_start = n_samples - n_test
        X_test = X.iloc[test_start:]
        y_test = y[test_start:]
        if df_info is not None:
            info_test = df_info.iloc[test_start:].reset_index(drop=True)
        
        # Available data for train and val (excluding test)
        available_samples = test_start
        
        # Calculate positions for n_val_samples uniformly spaced
        val_indices = []
        for i in range(n_val_samples):
            # Position each chunk uniformly across available data
            chunk_center = int((i + 0.5) * available_samples / n_val_samples)
            chunk_start = max(0, chunk_center - samples_per_chunk // 2)
            chunk_end = min(available_samples, chunk_start + samples_per_chunk)
            
            val_indices.extend(range(chunk_start, chunk_end))
        
        val_indices = sorted(set(val_indices))  # Remove duplicates and sort
        
        # Train indices: everything not in val or test
        train_indices = [i for i in range(available_samples) if i not in val_indices]
        
        # Create train and val sets
        X_train = X.iloc[train_indices].reset_index(drop=True)
        X_val = X.iloc[val_indices].reset_index(drop=True)
        
        y_train = y[train_indices]
        y_val = y[val_indices]
        
        if df_info is not None:
            info_train = df_info.iloc[train_indices].reset_index(drop=True)
            info_val = df_info.iloc[val_indices].reset_index(drop=True)
        
        print("Complex Split (Validation uniformly distributed):")
        print(f"  Train: {len(train_indices)} samples ({len(train_indices)/n_samples*100:.1f}%)")
        print(f"  Val:   {len(val_indices)} samples ({len(val_indices)/n_samples*100:.1f}%) - {n_val_samples} chunks")
        print(f"  Test:  {n_test} samples ({n_test/n_samples*100:.1f}%)")
        
        if df_info is not None:
            print(f"\n  Validation chunks time ranges:")
            # Find chunk boundaries
            chunk_ranges = []
            current_chunk = [val_indices[0]]
            for i in range(1, len(val_indices)):
                if val_indices[i] == val_indices[i-1] + 1:
                    current_chunk.append(val_indices[i])
                else:
                    chunk_ranges.append((current_chunk[0], current_chunk[-1]))
                    current_chunk = [val_indices[i]]
            chunk_ranges.append((current_chunk[0], current_chunk[-1]))
            
            for idx, (start, end) in enumerate(chunk_ranges, 1):
                start_date = df_info.iloc[start]['window_end_date']
                end_date = df_info.iloc[end]['window_end_date']
                print(f"    Chunk {idx}: {start_date} to {end_date} ({end-start+1} samples)")
    
    # Return with or without df_info
    if df_info is not None:
        return X_train, X_val, X_test, y_train, y_val, y_test, info_train, info_val, info_test
    else:
        return X_train, X_val, X_test, y_train, y_val, y_test







def get_available_features(df_enhanced: pd.DataFrame) -> List[str]:
    exclude_cols = ['Date', 'future_close', 'target_return']
    feature_cols = [col for col in df_enhanced.columns 
                    if col not in exclude_cols and df_enhanced[col].dtype in ['float64', 'int64']]
    return feature_cols


def create_windowed_dataset(
    df: pd.DataFrame,
    window_size: int = 21,
    predict_next_days: int = 2,
    selected_features: Optional[List[str]] = None
) -> Tuple[pd.DataFrame, np.ndarray, pd.DataFrame]:
    """
    Create windowed dataset for time series prediction.
    Returns flattened features as DataFrame instead of 3D array.
    
    Args:
        df: DataFrame with enhanced features (output from create_enhanced_features)
        window_size: Number of days to look back
        predict_next_days: Number of days ahead to predict
        selected_features: List of specific features to use. If None, uses all available features
        
    Returns:
        X: Features DataFrame with flattened windows (n_samples, window_size * n_features)
        y: Target array (n_samples,) - returns after predict_next_days
        df_info: DataFrame with metadata (date, actual close price, etc.)
    """
    df = df.copy()
    df = df.sort_values('Date').reset_index(drop=True)
    
    # Calculate future returns (target variable)
    df['future_close'] = df['Close'].shift(-predict_next_days)
    df['target_return'] = (df['future_close'] - df['Close']) / df['Close']
    
    # Select feature columns
    if selected_features is None:
        selected_features = get_available_features(df)
    else:
        # Validate that selected features exist
        available = get_available_features(df)
        invalid = [f for f in selected_features if f not in available]
        if invalid:
            raise ValueError(f"Invalid features: {invalid}. Available features: {available}")
    
    # Remove rows with NaN in features or target
    df_clean = df.dropna(subset=selected_features + ['target_return'])
    
    # Create windowed data
    X_list = []
    y_list = []
    info_list = []
    
    for i in range(window_size, len(df_clean)):
        # Get window of features - flatten to 1D
        window = df_clean.iloc[i-window_size:i][selected_features].values.flatten()
        
        # Get target (return after predict_next_days from the last day of window)
        target = df_clean.iloc[i-1]['target_return']
        
        # Store metadata including last_close for reconstruction
        info = {
            'date': df_clean.iloc[i-1]['Date'],
            'last_close': df_clean.iloc[i-1]['Close'],  # Close at window end
            'future_close': df_clean.iloc[i-1]['future_close'],  # Actual future close
            'target_return': target,
            'window_start_date': df_clean.iloc[i-window_size]['Date'],
            'window_end_date': df_clean.iloc[i]['Date']
        }
        
        X_list.append(window)
        y_list.append(target)
        info_list.append(info)
    
    # Create column names for flattened features
    column_names = []
    for t in range(window_size):
        for var in selected_features:
            column_names.append(f"{var}_{t}")
    
    X = pd.DataFrame(X_list, columns=column_names)
    y = np.array(y_list)
    df_info = pd.DataFrame(info_list)
    
    return X, y, df_info


def sanity_check_reconstruction(y_pred: np.ndarray, df_info: pd.DataFrame) -> pd.DataFrame:
    """
    Sanity check: Reconstruct closing prices from predicted returns and compare with actual.
    
    Args:
        y_pred: Predicted returns (can be actual returns for testing)
        df_info: Metadata DataFrame containing last_close and future_close
        
    Returns:
        DataFrame with reconstruction comparison
    """
    df_check = df_info.copy()
    
    # Reconstruct future closing price from return
    # future_close = last_close * (1 + return)
    df_check['reconstructed_close'] = df_check['last_close'] * (1 + y_pred)
    
    # Calculate difference
    df_check['difference'] = df_check['reconstructed_close'] - df_check['future_close']
    df_check['difference_pct'] = (df_check['difference'] / df_check['future_close']) * 100
    
    # Check if they match (allowing for floating point precision)
    df_check['matches'] = np.isclose(df_check['reconstructed_close'], 
                                    df_check['future_close'], 
                                    rtol=1e-9, atol=1e-9)
    
    print("=" * 60)
    print("SANITY CHECK: Price Reconstruction")
    print("=" * 60)
    print(f"Total samples: {len(df_check)}")
    print(f"Matches: {df_check['matches'].sum()}")
    print(f"Mismatches: {(~df_check['matches']).sum()}")
    print(f"Max absolute difference: {df_check['difference'].abs().max():.10f}")
    print(f"Max percentage difference: {df_check['difference_pct'].abs().max():.10f}%")
    
    if df_check['matches'].all():
        print("\n✓ PASS: All reconstructed prices match actual future prices!")
    else:
        print("\n✗ WARNING: Some reconstructed prices don't match!")
        print("\nSample mismatches:")
        print(df_check[~df_check['matches']].head())
    
    print("=" * 60)
    
    return df_check[['date', 'last_close', 'future_close', 'reconstructed_close', 
                    'difference', 'difference_pct', 'matches']]


def prepare_dataset(
    file_path: str,
    window_size: int = 21,
    predict_next_days: int = 2,
    selected_features: Optional[List[str]] = None,
    run_sanity_check: bool = True
) -> Tuple[pd.DataFrame, np.ndarray, pd.DataFrame, List[str]]:
    """
    Complete pipeline to prepare dataset from CSV file.
    
    Args:
        file_path: Path to CSV file with columns Date,Close,High,Low,Open,Volume
        window_size: Number of days to look back
        predict_next_days: Number of days ahead to predict
        selected_features: List of specific features to use. If None, uses all engineered features
        run_sanity_check: Whether to run sanity check on reconstruction
        
    Returns:
        X: Features DataFrame (n_samples, window_size * n_features)
        y: Target array (n_samples,) - returns after predict_next_days
        df_info: DataFrame with metadata
        feature_names: List of feature column names used
    """
    # Load data
    df = pd.read_csv(file_path)
    df['Date'] = pd.to_datetime(df['Date'])
    
    # Create enhanced features
    df_enhanced = create_enhanced_features(df)
    
    # Print available features if no selection made
    if selected_features is None:
        available_features = get_available_features(df_enhanced)
        print(f"No features selected. Using all {len(available_features)} available features.")
        print("\nAvailable features:")
        for i, feat in enumerate(available_features, 1):
            print(f"  {i}. {feat}")
        print()
    
    # Create windowed dataset
    X, y, df_info = create_windowed_dataset(
        df_enhanced,
        window_size=window_size,
        predict_next_days=predict_next_days,
        selected_features=selected_features
    )
    
    # Get feature names used
    feature_names = selected_features if selected_features else get_available_features(df_enhanced)
    
    print(f"Dataset prepared successfully!")
    print(f"X shape: {X.shape} (n_samples, window_size * n_features)")
    print(f"y shape: {y.shape}")
    print(f"Number of features: {len(feature_names)}")
    print(f"Window size: {window_size} days")
    print(f"Predicting returns {predict_next_days} days ahead")
    print(f"\nTarget statistics:")
    print(f"  Mean return: {y.mean():.4f} ({y.mean()*100:.2f}%)")
    print(f"  Std return: {y.std():.4f} ({y.std()*100:.2f}%)")
    print(f"  Min return: {y.min():.4f} ({y.min()*100:.2f}%)")
    print(f"  Max return: {y.max():.4f} ({y.max()*100:.2f}%)")
    
    # Run sanity check
    if run_sanity_check:
        print()
        sanity_check_reconstruction(y, df_info)
    
    return X, y, df_info, feature_names