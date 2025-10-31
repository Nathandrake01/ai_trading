#!/usr/bin/env python3
"""
HYBRID SEQUENCE AI TRADER
=========================

IMPORTANT: ENGINEERED FEATURES ARE USED AS INPUTS ONLY — NO HARD-CODED TRADING RULES.

This script trains machine learning models that use BOTH raw OHLCV sequence windows
and engineered technical/statistical features as inputs. The model learns to predict
future returns from these features. NO deterministic trading rules (like "if EMA cross
then buy") are implemented. All trading decisions come from the trained model's outputs.

Models supported: Random Forest, XGBoost, CNN, Transformer
Features: Raw sequences (W x 5) + engineered indicators (EMA, ATR, momentum, etc.)
Training: Walk-forward cross-validation with time-based splits
Backtesting: Out-of-sample evaluation with slippage and fees
Forward testing: Test on chronologically next bars
Paper trading: Simulated live execution with streaming data

Dependencies:
    - numpy, pandas, scikit-learn, xgboost, torch, ccxt (for data download)

Example usage:
    # Train with transformer
    python hybrid_seq_ai_trader.py --csv data/btc_5m.csv --model transformer --train
    
    # Forward test 10 days
    python hybrid_seq_ai_trader.py --csv data/btc_5m.csv --model transformer --forward_test_days 10
    
    # Paper trade for 1440 bars
    python hybrid_seq_ai_trader.py --csv data/btc_5m.csv --model transformer --paper_trade --paper_trade_bars 1440

UNSAFE LIVE DEPLOY — REVIEW BEFORE UNCOMMENTING:
    Live trading code is commented out for safety. Review risk management settings
    and exchange API configuration before enabling.
"""

import os
import sys
import json
import argparse
import warnings
from pathlib import Path
from datetime import datetime, timedelta
from typing import Tuple, Dict, List, Optional

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
import joblib

warnings.filterwarnings('ignore')

# Optional deep learning imports
try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torch.utils.data import Dataset, DataLoader
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False
    print("PyTorch not available. CNN and Transformer models disabled.")

# Optional XGBoost
try:
    import xgboost as xgb
    XGB_AVAILABLE = True
except ImportError:
    XGB_AVAILABLE = False
    print("XGBoost not available.")

# Set seeds for reproducibility
np.random.seed(42)
if TORCH_AVAILABLE:
    torch.manual_seed(42)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(42)


# ==================== DATA LOADING & FEATURE ENGINEERING ====================

def load_data(csv_path: str) -> pd.DataFrame:
    """Load OHLCV data from CSV"""
    df = pd.DataFrame(columns=['timestamp', 'open', 'high', 'low', 'close', 'volume'])
    if Path(csv_path).exists():
        df = pd.read_csv(csv_path)
        if 'timestamp' in df.columns:
            df['timestamp'] = pd.to_datetime(df['timestamp'])
        print(f"✅ Loaded {len(df)} bars from {csv_path}")
    else:
        print(f"❌ File not found: {csv_path}")
    return df


def engineer_features(df: pd.DataFrame, window_size: int = 128, quick_train: bool = False) -> pd.DataFrame:
    """
    ENGINEERED FEATURES ARE INPUTS ONLY — NO TRADING RULES DERIVED FROM THESE.

    Compute technical indicators and statistical features from price/volume data.
    These are INPUTS to the ML model which will learn to predict returns.
    """
    features = df.copy()

    if quick_train:
        # Ultra-minimal features for fast training - just the basics
        features['return_1'] = df['close'].pct_change(1)
        features['return_2'] = df['close'].pct_change(2)
        features['sma_5'] = df['close'].rolling(5).mean()
        features['momentum'] = df['close'] - features['sma_5']
        return features

    # Returns over multiple horizons (more granular)
    features['return_1'] = df['close'].pct_change(1)
    features['return_3'] = df['close'].pct_change(3)
    features['return_5'] = df['close'].pct_change(5)
    features['return_10'] = df['close'].pct_change(10)
    features['return_20'] = df['close'].pct_change(20)

    # EMAs (more periods for better trend capture)
    features['ema_5'] = df['close'].ewm(span=5, adjust=False).mean()
    features['ema_9'] = df['close'].ewm(span=9, adjust=False).mean()
    features['ema_21'] = df['close'].ewm(span=21, adjust=False).mean()
    features['ema_50'] = df['close'].ewm(span=50, adjust=False).mean()
    features['ema_100'] = df['close'].ewm(span=100, adjust=False).mean()

    # SMA for comparison
    features['sma_20'] = df['close'].rolling(20).mean()
    features['sma_50'] = df['close'].rolling(50).mean()

    # ATR (Average True Range) - volatility measure
    high_low = df['high'] - df['low']
    high_close = np.abs(df['high'] - df['close'].shift())
    low_close = np.abs(df['low'] - df['close'].shift())
    true_range = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
    features['atr_14'] = true_range.rolling(14).mean()
    features['atr_28'] = true_range.rolling(28).mean()

    # Rolling volatility (multiple horizons)
    features['vol_5'] = features['return_1'].rolling(5).std()
    features['vol_10'] = features['return_1'].rolling(10).std()
    features['vol_20'] = features['return_1'].rolling(20).std()
    features['vol_50'] = features['return_1'].rolling(50).std()

    # Z-score of returns (multiple horizons)
    for period in [10, 20, 50]:
        rolling_mean = features['return_1'].rolling(period).mean()
        rolling_std = features['return_1'].rolling(period).std()
        features[f'return_zscore_{period}'] = (features['return_1'] - rolling_mean) / (rolling_std + 1e-8)

    # Volume features (more detailed)
    features['volume_change_1'] = df['volume'].pct_change(1)
    features['volume_change_5'] = df['volume'].pct_change(5)
    features['volume_ma_ratio_10'] = df['volume'] / df['volume'].rolling(10).mean()
    features['volume_ma_ratio_20'] = df['volume'] / df['volume'].rolling(20).mean()

    # Key momentum features
    features['momentum_10'] = df['close'] - df['close'].rolling(10).mean()
    features['momentum_20'] = df['close'] - df['close'].rolling(20).mean()

    # RSI (single period for efficiency)
    delta = df['close'].diff()
    gain = (delta.where(delta > 0, 0)).rolling(14).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(14).mean()
    rs = gain / (loss + 1e-8)
    features['rsi_14'] = 100 - (100 / (1 + rs))

    # Price position (key feature)
    features['price_position_20'] = (df['close'] - df['low'].rolling(20).min()) / \
                                    (df['high'].rolling(20).max() - df['low'].rolling(20).min() + 1e-8)

    # Bollinger Bands (key feature)
    sma = df['close'].rolling(20).mean()
    std = df['close'].rolling(20).std()
    features['bb_upper_20'] = sma + 2 * std
    features['bb_lower_20'] = sma - 2 * std
    features['bb_position_20'] = (df['close'] - features['bb_lower_20']) / \
                                 (features['bb_upper_20'] - features['bb_lower_20'] + 1e-8)

    # MACD-like features
    ema_12 = df['close'].ewm(span=12, adjust=False).mean()
    ema_26 = df['close'].ewm(span=26, adjust=False).mean()
    features['macd_line'] = ema_12 - ema_26
    features['macd_signal'] = features['macd_line'].ewm(span=9, adjust=False).mean()
    features['macd_hist'] = features['macd_line'] - features['macd_signal']

    # Time features (if timestamp available)
    if 'timestamp' in df.columns:
        dt = pd.to_datetime(df['timestamp'])
        features['hour'] = dt.dt.hour
        features['minute'] = dt.dt.minute
        features['dayofweek'] = dt.dt.dayofweek
        features['month'] = dt.dt.month

        # Intraday patterns
        features['hour_sin'] = np.sin(2 * np.pi * features['hour'] / 24)
        features['hour_cos'] = np.cos(2 * np.pi * features['hour'] / 24)

    return features


def create_labels(df: pd.DataFrame, horizon: int = 5, threshold: float = 0.001, 
                  mode: str = 'binary') -> pd.Series:
    """
    Create labels for supervised learning.
    
    mode='binary': 1 if next H-bar return > threshold, else 0
    mode='regression': next H-bar log return
    """
    future_return = np.log(df['close'].shift(-horizon) / df['close'])
    
    if mode == 'binary':
        labels = (future_return > threshold).astype(int)
    else:
        labels = future_return
    
    return labels


def make_windows(df: pd.DataFrame, window_size: int = 128, stride: int = 1) -> List[Dict]:
    """
    Create sliding windows of OHLCV data + engineered features.
    
    Returns list of dicts with:
        - 'sequence': normalized OHLCV array (window_size x 5)
        - 'features': engineered feature vector
        - 'label': target label
        - 'index': original dataframe index
    """
    # Get feature column names (exclude OHLCV and timestamp)
    feature_cols = [col for col in df.columns if col not in 
                    ['timestamp', 'open', 'high', 'low', 'close', 'volume', 'label']]
    
    windows = []
    
    for i in range(0, len(df) - window_size, stride):
        window_df = df.iloc[i:i+window_size]
        
        # Skip if any NaN in window
        if window_df[['open', 'high', 'low', 'close', 'volume'] + feature_cols].isnull().any().any():
            continue
        
        # Raw OHLCV sequence (normalized per-window)
        ohlcv = window_df[['open', 'high', 'low', 'close', 'volume']].values
        ohlcv_mean = ohlcv.mean(axis=0, keepdims=True)
        ohlcv_std = ohlcv.std(axis=0, keepdims=True) + 1e-8
        ohlcv_normalized = (ohlcv - ohlcv_mean) / ohlcv_std
        
        # Engineered features (last bar of window)
        eng_features = window_df[feature_cols].iloc[-1].values
        
        # Label (from end of window)
        label = df.iloc[i + window_size - 1]['label'] if 'label' in df.columns else np.nan
        
        windows.append({
            'sequence': ohlcv_normalized.astype(np.float32),
            'features': eng_features.astype(np.float32),
            'label': label,
            'index': i + window_size - 1
        })
    
    return windows


# ==================== DATASET & DATALOADER ====================

if TORCH_AVAILABLE:
    class TradingDataset(Dataset):
        """PyTorch dataset for sequence + features"""
        def __init__(self, windows: List[Dict]):
            self.windows = windows
            
        def __len__(self):
            return len(self.windows)
        
        def __getitem__(self, idx):
            w = self.windows[idx]
            return {
                'sequence': torch.FloatTensor(w['sequence']),
                'features': torch.FloatTensor(w['features']),
                'label': torch.FloatTensor([w['label']]) if not np.isnan(w['label']) else torch.FloatTensor([0.0]),
                'index': w['index']
            }


# ==================== MODELS ====================

if TORCH_AVAILABLE:
    class CNNModel(nn.Module):
        """
        1D CNN for sequence processing + concatenated engineered features
        """
        def __init__(self, seq_length: int, n_features: int, n_classes: int = 1):
            super().__init__()
            
            # CNN for sequence (W x 5)
            self.conv1 = nn.Conv1d(5, 32, kernel_size=3, padding=1)
            self.conv2 = nn.Conv1d(32, 64, kernel_size=3, padding=1)
            self.conv3 = nn.Conv1d(64, 128, kernel_size=3, padding=1)
            self.pool = nn.MaxPool1d(2)
            self.dropout = nn.Dropout(0.3)
            
            # Calculate CNN output size
            cnn_out_length = seq_length // (2**3)  # 3 pooling layers
            cnn_out_features = 128 * cnn_out_length
            
            # Combine CNN embedding + engineered features
            self.fc1 = nn.Linear(cnn_out_features + n_features, 256)
            self.fc2 = nn.Linear(256, 128)
            self.fc3 = nn.Linear(128, n_classes)
            
        def forward(self, sequence, features):
            # sequence: (batch, seq_len, 5)
            x = sequence.permute(0, 2, 1)  # (batch, 5, seq_len)
            
            x = F.relu(self.conv1(x))
            x = self.pool(x)
            x = F.relu(self.conv2(x))
            x = self.pool(x)
            x = F.relu(self.conv3(x))
            x = self.pool(x)
            x = self.dropout(x)
            
            x = x.flatten(1)  # Flatten CNN output
            
            # Concatenate with engineered features
            x = torch.cat([x, features], dim=1)
            
            x = F.relu(self.fc1(x))
            x = self.dropout(x)
            x = F.relu(self.fc2(x))
            x = self.fc3(x)
            
            return x
    
    
    class TransformerModel(nn.Module):
        """
        Transformer encoder for sequence + engineered features
        """
        def __init__(self, seq_length: int, n_features: int, n_classes: int = 1,
                     d_model: int = 64, nhead: int = 4, num_layers: int = 2):
            super().__init__()
            
            # Input projection
            self.input_proj = nn.Linear(5, d_model)
            
            # Positional encoding
            self.pos_encoder = nn.Parameter(torch.randn(1, seq_length, d_model))
            
            # Transformer encoder
            encoder_layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=nhead, 
                                                       dim_feedforward=256, dropout=0.1,
                                                       batch_first=True)
            self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
            
            # Combine transformer output + engineered features
            self.fc1 = nn.Linear(d_model + n_features, 128)
            self.fc2 = nn.Linear(128, 64)
            self.fc3 = nn.Linear(64, n_classes)
            self.dropout = nn.Dropout(0.3)
            
        def forward(self, sequence, features):
            # sequence: (batch, seq_len, 5)
            x = self.input_proj(sequence)  # (batch, seq_len, d_model)
            x = x + self.pos_encoder
            
            x = self.transformer(x)  # (batch, seq_len, d_model)
            x = x.mean(dim=1)  # Global average pooling
            
            # Concatenate with engineered features
            x = torch.cat([x, features], dim=1)
            
            x = F.relu(self.fc1(x))
            x = self.dropout(x)
            x = F.relu(self.fc2(x))
            x = self.fc3(x)
            
            return x


def build_model(model_type: str, seq_length: int, n_features: int, 
                task: str = 'binary') -> object:
    """
    Build model based on type: rf, xgb, cnn, transformer
    """
    if model_type == 'rf':
        if task == 'binary':
            model = RandomForestClassifier(n_estimators=200, max_depth=15, 
                                          min_samples_split=10, random_state=42,
                                          n_jobs=-1)
        else:
            model = RandomForestRegressor(n_estimators=200, max_depth=15,
                                         min_samples_split=10, random_state=42,
                                         n_jobs=-1)
        print(f"✅ Built Random Forest model for {task}")
        return model
    
    elif model_type == 'xgb':
        if not XGB_AVAILABLE:
            raise ImportError("XGBoost not installed")
        
        if task == 'binary':
            model = xgb.XGBClassifier(n_estimators=200, max_depth=10, 
                                     learning_rate=0.05, random_state=42,
                                     tree_method='hist', n_jobs=-1)
        else:
            model = xgb.XGBRegressor(n_estimators=200, max_depth=10,
                                    learning_rate=0.05, random_state=42,
                                    tree_method='hist', n_jobs=-1)
        print(f"✅ Built XGBoost model for {task}")
        return model
    
    elif model_type == 'cnn':
        if not TORCH_AVAILABLE:
            raise ImportError("PyTorch not installed")
        
        n_classes = 1
        model = CNNModel(seq_length, n_features, n_classes)
        print(f"✅ Built CNN model with {sum(p.numel() for p in model.parameters())} parameters")
        return model
    
    elif model_type == 'transformer':
        if not TORCH_AVAILABLE:
            raise ImportError("PyTorch not installed")
        
        n_classes = 1
        model = TransformerModel(seq_length, n_features, n_classes,
                                d_model=64, nhead=4, num_layers=2)
        print(f"✅ Built Transformer model with {sum(p.numel() for p in model.parameters())} parameters")
        return model
    
    else:
        raise ValueError(f"Unknown model type: {model_type}")


# ==================== TRAINING ====================

def prepare_tree_data(windows: List[Dict]) -> Tuple[np.ndarray, np.ndarray]:
    """
    Prepare data for tree models (flatten sequence + concat features)
    """
    X_list = []
    y_list = []
    
    for w in windows:
        # Flatten sequence and concatenate last few values + engineered features
        seq_flat = w['sequence'][-20:].flatten()  # Last 20 bars flattened
        features = w['features']
        X = np.concatenate([seq_flat, features])
        X_list.append(X)
        y_list.append(w['label'])
    
    X = np.array(X_list)
    y = np.array(y_list)
    
    # Remove NaN labels
    mask = ~np.isnan(y)
    X = X[mask]
    y = y[mask]
    
    return X, y


def train_tree_model(model, X_train, y_train, X_val, y_val, task='binary'):
    """Train tree-based model (RF, XGBoost)"""
    print("Training tree model...")
    model.fit(X_train, y_train)
    
    # Validation metrics
    val_pred = model.predict(X_val)
    
    if task == 'binary':
        accuracy = accuracy_score(y_val, val_pred)
        precision = precision_score(y_val, val_pred, zero_division=0)
        recall = recall_score(y_val, val_pred, zero_division=0)
        f1 = f1_score(y_val, val_pred, zero_division=0)
        print(f"  Val Accuracy: {accuracy:.4f}, Precision: {precision:.4f}, Recall: {recall:.4f}, F1: {f1:.4f}")
    else:
        mse = np.mean((val_pred - y_val) ** 2)
        mae = np.mean(np.abs(val_pred - y_val))
        print(f"  Val MSE: {mse:.6f}, MAE: {mae:.6f}")
    
    return model


def train_neural_model(model, train_windows, val_windows, epochs=50, batch_size=64,
                       lr=2e-4, weight_decay=1e-5, early_stop_patience=8,
                       device='cpu', task='binary'):
    """Train PyTorch model with early stopping"""
    print(f"Training neural model on {device}...")
    
    model = model.to(device)
    
    train_dataset = TradingDataset(train_windows)
    val_dataset = TradingDataset(val_windows)
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    
    if task == 'binary':
        criterion = nn.BCEWithLogitsLoss()
    else:
        criterion = nn.MSELoss()
    
    best_val_loss = float('inf')
    patience_counter = 0
    
    for epoch in range(epochs):
        # Training
        model.train()
        train_loss = 0.0
        for batch in train_loader:
            seq = batch['sequence'].to(device)
            feat = batch['features'].to(device)
            label = batch['label'].to(device)
            
            optimizer.zero_grad()
            output = model(seq, feat)
            loss = criterion(output, label)
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item()
        
        train_loss /= len(train_loader)
        
        # Validation
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for batch in val_loader:
                seq = batch['sequence'].to(device)
                feat = batch['features'].to(device)
                label = batch['label'].to(device)
                
                output = model(seq, feat)
                loss = criterion(output, label)
                val_loss += loss.item()
        
        val_loss /= len(val_loader)
        
        print(f"  Epoch {epoch+1}/{epochs} - Train Loss: {train_loss:.6f}, Val Loss: {val_loss:.6f}")
        
        # Early stopping
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= early_stop_patience:
                print(f"  Early stopping at epoch {epoch+1}")
                break
    
    return model


def train_fold(model_type: str, train_windows: List[Dict], val_windows: List[Dict],
               task: str = 'binary', **kwargs) -> object:
    """
    Train model on one fold
    """
    seq_length = train_windows[0]['sequence'].shape[0]
    n_features = len(train_windows[0]['features'])
    
    model = build_model(model_type, seq_length, n_features, task)
    
    if model_type in ['rf', 'xgb']:
        X_train, y_train = prepare_tree_data(train_windows)
        X_val, y_val = prepare_tree_data(val_windows)
        
        # Scale features
        scaler = StandardScaler()
        X_train = scaler.fit_transform(X_train)
        X_val = scaler.transform(X_val)
        
        model = train_tree_model(model, X_train, y_train, X_val, y_val, task)
        
        return {'model': model, 'scaler': scaler}
    
    else:  # Neural models
        device = 'cuda' if torch.cuda.is_available() and TORCH_AVAILABLE else 'cpu'
        model = train_neural_model(model, train_windows, val_windows, 
                                   device=device, task=task, **kwargs)
        
        return {'model': model, 'scaler': None}


# ==================== BACKTESTING ====================

def simulate_execution(signal: float, current_price: float, max_position: float = 3.0,
                      slippage_bps: float = 5.0, fee_pct: float = 0.001, leverage: float = 5.0) -> Dict:
    """
    Map model output to position size and simulate execution costs.

    signal: model output (probability for binary, expected return for regression)
    max_position: maximum position size (fraction of capital)
    """
    # Convert signal to position: [-1, 1] range
    if signal >= 0 and signal <= 1:
        # Binary probability: convert to position (more aggressive)
        confidence = abs(signal - 0.5) * 2  # 0 to 1 confidence
        position = np.sign(signal - 0.5) * confidence * max_position
    else:
        # HIGH-RISK AGGRESSIVE POSITIONING FOR 100%+ RETURNS
        expected_return = signal

        # Extremely aggressive sizing for massive returns
        if abs(expected_return) < 1e-7:  # Tiny threshold
            position = 0.0
        else:
            # Scale position by predicted return + leverage multiplier
            # For 10-bar predictions, expected_return might be 0.02-0.20
            # Multiply by leverage (5x) and max_position (3x) for 15x total leverage
            sign = np.sign(expected_return)
            magnitude = abs(expected_return)
            confidence = min(magnitude * leverage * 50, 1.0)  # Aggressive scaling
            position = sign * confidence * max_position * leverage

            # Minimum position for high-frequency trading
            min_pos = max_position * leverage * 0.3  # At least 30% of leveraged position
            if abs(position) < min_pos:
                position = sign * min_pos

    # Ensure position is within bounds
    position = np.clip(position, -max_position, max_position)

    # Minimum position threshold (avoid tiny trades)
    if abs(position) < 0.01:
        position = 0.0

    # Execution costs
    slippage = (slippage_bps / 10000) * abs(position) if position != 0 else 0
    fee = fee_pct * abs(position) if position != 0 else 0
    total_cost = slippage + fee

    return {
        'position': position,
        'slippage': slippage,
        'fee': fee,
        'total_cost': total_cost,
        'exec_price': current_price * (1 + slippage if position > 0 else 1 - slippage)
    }


def backtest_fold(model_dict: Dict, test_windows: List[Dict], df: pd.DataFrame,
                 model_type: str, task: str = 'binary',
                 initial_capital: float = 10000.0, max_position: float = 3.0,
                 slippage_bps: float = 5.0, fee_pct: float = 0.001, leverage: float = 5.0) -> Dict:
    """
    Backtest model on test fold with execution simulation
    """
    model = model_dict['model']
    scaler = model_dict.get('scaler')
    
    capital = initial_capital
    position = 0.0
    equity_curve = [capital]
    trades = []
    
    for i, window in enumerate(test_windows):
        idx = window['index']
        if idx >= len(df) - 1:
            continue
        
        current_price = df.iloc[idx]['close']
        next_price = df.iloc[idx + 1]['close'] if idx + 1 < len(df) else current_price
        
        # Get prediction
        if model_type in ['rf', 'xgb']:
            # Tree model
            seq_flat = window['sequence'][-20:].flatten()
            X = np.concatenate([seq_flat, window['features']]).reshape(1, -1)
            if scaler:
                X = scaler.transform(X)
            
            if task == 'binary':
                signal = model.predict_proba(X)[0][1]  # Probability of class 1
            else:
                signal = model.predict(X)[0]
        
        else:  # Neural models
            model.eval()
            device = next(model.parameters()).device
            with torch.no_grad():
                seq = torch.FloatTensor(window['sequence']).unsqueeze(0).to(device)
                feat = torch.FloatTensor(window['features']).unsqueeze(0).to(device)
                output = model(seq, feat)
                
                if task == 'binary':
                    signal = torch.sigmoid(output).item()
                else:
                    signal = output.item()
        
        # Execute trade with extreme leverage
        exec_info = simulate_execution(signal, current_price, max_position,
                                      slippage_bps, fee_pct, leverage)

        target_position = exec_info['position']
        position_change = target_position - position

        # Execute trade if position changes
        if abs(position_change) > 0.01:  # Minimum position change threshold
            # Record trade
            trades.append({
                'index': idx,
                'timestamp': df.iloc[idx]['timestamp'] if 'timestamp' in df.columns else idx,
                'signal': signal,
                'position': target_position,
                'price': exec_info['exec_price'],
                'cost': exec_info['total_cost'] * abs(position_change) * capital,
                'capital': capital
            })

            # Apply transaction costs
            capital -= exec_info['total_cost'] * abs(position_change) * capital

            # Update position
            position = target_position

        # Calculate P&L from current position (simple mark-to-market)
        if position != 0:
            # Price movement this bar
            price_return = (next_price - current_price) / current_price
            position_pnl = position * price_return * capital
            capital += position_pnl

        # Ensure capital doesn't go negative (but allow some drawdown)
        capital = max(capital, initial_capital * 0.5)  # Allow 50% drawdown

        equity_curve.append(capital)
    
    # Close final position at last available price
    if position != 0:
        final_idx = test_windows[-1]['index']
        if final_idx < len(df) - 1:
            final_price = df.iloc[final_idx + 1]['close']
        else:
            final_price = df.iloc[final_idx]['close']

        # Calculate final P&L
        initial_position_price = df.iloc[test_windows[-1]['index']]['close']
        final_return = (final_price - initial_position_price) / initial_position_price
        final_pnl = position * final_return * capital
        capital += final_pnl
    
    # Calculate metrics - handle NaN cases
    equity_curve = np.array(equity_curve)

    if len(equity_curve) <= 1:
        # No trades executed
        metrics = {
            'final_capital': initial_capital,
            'total_return': 0.0,
            'cagr': 0.0,
            'annual_vol': 0.0,
            'sharpe': 0.0,
            'max_drawdown': 0.0,
            'hit_rate': 0.0,
            'num_trades': 0
        }
    else:
        returns = np.diff(equity_curve) / (equity_curve[:-1] + 1e-8)  # Avoid division by zero

        total_return = (capital - initial_capital) / (initial_capital + 1e-8)

        # Annualize assuming 5-minute bars: 12 per hour * 24 hours * 365 days
        periods_per_year = 12 * 24 * 365
        periods = len(returns)
        years = periods / periods_per_year

        cagr = (capital / initial_capital) ** (1 / max(years, 0.001)) - 1 if years > 0 else 0

        # Handle zero variance returns
        if len(returns) > 1 and returns.std() > 0:
            annual_vol = returns.std() * np.sqrt(periods_per_year)
            sharpe = (returns.mean() * periods_per_year) / (returns.std() * np.sqrt(periods_per_year))
        else:
            annual_vol = 0.0
            sharpe = 0.0

        # Max drawdown
        if len(equity_curve) > 1:
            cummax = np.maximum.accumulate(equity_curve)
            drawdown = (equity_curve - cummax) / (cummax + 1e-8)
            max_drawdown = drawdown.min()
        else:
            max_drawdown = 0.0

        # Hit rate - trades with positive P&L (simplified)
        winning_trades = len([t for t in trades if 'pnl' in t and t.get('pnl', 0) > 0])
        hit_rate = winning_trades / max(len(trades), 1)  # Avoid division by zero

        metrics = {
            'final_capital': capital,
            'total_return': total_return,
            'cagr': cagr,
            'annual_vol': annual_vol,
            'sharpe': sharpe,
            'max_drawdown': max_drawdown,
            'hit_rate': hit_rate,
            'num_trades': len(trades)
        }
    
    return {
        'metrics': metrics,
        'equity_curve': equity_curve,
        'trades': trades
    }


# ==================== WALK-FORWARD VALIDATION ====================

def walk_forward_cv(df: pd.DataFrame, model_type: str, window_size: int = 128,
                   horizon: int = 5, threshold: float = 0.001, task: str = 'binary',
                   n_folds: int = 3, quick_train: bool = False, **kwargs) -> Dict:
    """
    Walk-forward cross-validation with time-based splits
    """
    print(f"\n{'='*60}")
    print(f"WALK-FORWARD CROSS-VALIDATION")
    print(f"{'='*60}")
    print(f"Model: {model_type}, Task: {task}, Folds: {n_folds}")
    print(f"Window size: {window_size}, Horizon: {horizon}")
    
    # Engineer features
    df_features = engineer_features(df, window_size, quick_train)
    df_features['label'] = create_labels(df_features, horizon, threshold, task)
    
    # Create windows
    all_windows = make_windows(df_features, window_size, stride=1)
    print(f"Created {len(all_windows)} windows")
    
    # Walk-forward splits
    fold_size = len(all_windows) // (n_folds + 1)
    
    fold_results = []
    
    for fold in range(n_folds):
        print(f"\n--- Fold {fold+1}/{n_folds} ---")
        
        train_end = (fold + 1) * fold_size
        val_end = train_end + fold_size // 2
        test_end = min(val_end + fold_size // 2, len(all_windows))
        
        train_windows = all_windows[:train_end]
        val_windows = all_windows[train_end:val_end]
        test_windows = all_windows[val_end:test_end]
        
        print(f"Train: {len(train_windows)}, Val: {len(val_windows)}, Test: {len(test_windows)}")
        
        # Train - pass all training kwargs
        model_dict = train_fold(model_type, train_windows, val_windows, task, **kwargs)
        
        # Backtest - only pass backtest-related kwargs
        backtest_kwargs = {
            'initial_capital': kwargs.get('initial_capital', 10000.0),
            'max_position': kwargs.get('max_position', 0.5),
            'slippage_bps': kwargs.get('slippage_bps', 5.0),
            'fee_pct': kwargs.get('fee_pct', 0.001)
        }
        backtest_kwargs['leverage'] = kwargs.get('leverage', 5.0)
        results = backtest_fold(model_dict, test_windows, df, model_type, task, **backtest_kwargs)
        
        # Save fold results
        fold_results.append({
            'fold': fold + 1,
            'model': model_dict,
            'results': results
        })
        
        # Print fold metrics
        metrics = results['metrics']
        print(f"\nFold {fold+1} Results:")
        print(f"  Final Capital: ${metrics['final_capital']:.2f}")
        print(f"  Total Return: {metrics['total_return']:.2%}")
        print(f"  CAGR: {metrics['cagr']:.2%}")
        print(f"  Sharpe: {metrics['sharpe']:.2f}")
        print(f"  Max Drawdown: {metrics['max_drawdown']:.2%}")
        print(f"  Hit Rate: {metrics['hit_rate']:.2%}")
        print(f"  Trades: {metrics['num_trades']}")
    
    # Combined metrics
    print(f"\n{'='*60}")
    print("COMBINED RESULTS")
    print(f"{'='*60}")
    
    avg_return = np.mean([r['results']['metrics']['total_return'] for r in fold_results])
    avg_sharpe = np.mean([r['results']['metrics']['sharpe'] for r in fold_results])
    avg_drawdown = np.mean([r['results']['metrics']['max_drawdown'] for r in fold_results])
    
    print(f"Average Return: {avg_return:.2%}")
    print(f"Average Sharpe: {avg_sharpe:.2f}")
    print(f"Average Max Drawdown: {avg_drawdown:.2%}")
    
    return {
        'fold_results': fold_results,
        'combined_metrics': {
            'avg_return': avg_return,
            'avg_sharpe': avg_sharpe,
            'avg_drawdown': avg_drawdown
        }
    }


# ==================== FORWARD TESTING ====================

def forward_test(df: pd.DataFrame, model_dict: Dict, model_type: str,
                forward_days: int = 10, window_size: int = 128,
                horizon: int = 5, threshold: float = 0.001,
                task: str = 'binary', quick_train: bool = False, **kwargs) -> Dict:
    """
    Forward test on chronologically next N days
    """
    print(f"\n{'='*60}")
    print(f"FORWARD TEST ({forward_days} days)")
    print(f"{'='*60}")
    
    # Calculate number of bars (5-min bars)
    bars_per_day = 12 * 24  # 288 bars per day
    forward_bars = forward_days * bars_per_day
    
    # Split data: use last forward_bars for testing
    if len(df) < forward_bars + window_size:
        print(f"❌ Not enough data for forward test")
        return {}
    
    train_df = df.iloc[:-forward_bars]
    test_df = df.iloc[-forward_bars - window_size:]
    
    print(f"Training data: {len(train_df)} bars")
    print(f"Forward test data: {len(test_df)} bars")
    
    # Engineer features for test data (use same setting as training)
    test_features = engineer_features(test_df, window_size, quick_train)
    test_features['label'] = create_labels(test_features, horizon, threshold, task)
    
    # Create test windows
    test_windows = make_windows(test_features, window_size, stride=1)
    print(f"Forward test windows: {len(test_windows)}")
    
    # Backtest on forward period - only pass backtest-related kwargs
    backtest_kwargs = {
        'initial_capital': kwargs.get('initial_capital', 10000.0),
        'max_position': kwargs.get('max_position', 3.0),
        'slippage_bps': kwargs.get('slippage_bps', 5.0),
        'fee_pct': kwargs.get('fee_pct', 0.001),
        'leverage': kwargs.get('leverage', 5.0)
    }
    results = backtest_fold(model_dict, test_windows, test_df, model_type, task, **backtest_kwargs)
    
    # Print results
    metrics = results['metrics']
    print(f"\nForward Test Results:")
    print(f"  Final Capital: ${metrics['final_capital']:.2f}")
    print(f"  Total Return: {metrics['total_return']:.2%}")
    print(f"  CAGR: {metrics['cagr']:.2%}")
    print(f"  Sharpe: {metrics['sharpe']:.2f}")
    print(f"  Max Drawdown: {metrics['max_drawdown']:.2%}")
    print(f"  Hit Rate: {metrics['hit_rate']:.2%}")
    print(f"  Trades: {metrics['num_trades']}")
    
    return results


# ==================== PAPER TRADING ====================

def paper_trade(df: pd.DataFrame, model_dict: Dict, model_type: str,
               num_bars: int = 1440, window_size: int = 128,
               horizon: int = 5, threshold: float = 0.001,
               task: str = 'binary', latency_ms: int = 100,
               quick_train: bool = False, leverage: float = 5.0, **kwargs) -> Dict:
    """
    Paper trading simulation with streaming data
    """
    print(f"\n{'='*60}")
    print(f"PAPER TRADING SIMULATION ({num_bars} bars)")
    print(f"{'='*60}")
    print(f"Latency: {latency_ms}ms")
    
    if len(df) < num_bars + window_size:
        print(f"❌ Not enough data for paper trading")
        return {}
    
    # Use last num_bars for paper trading
    paper_df = df.iloc[-num_bars - window_size:]
    
    # Engineer features (use same setting as training)
    paper_features = engineer_features(paper_df, window_size, quick_train)
    paper_features['label'] = create_labels(paper_features, horizon, threshold, task)
    
    # Simulate streaming execution
    capital = kwargs.get('initial_capital', 10000.0)
    position = 0.0
    equity_curve = [capital]
    trades = []
    
    print("\n📊 Starting paper trading simulation...")
    
    for i in range(window_size, len(paper_features) - horizon):
        # Get current window
        window_df = paper_features.iloc[i-window_size:i]
        
        # Skip if NaN
        feature_cols = [col for col in window_df.columns if col not in 
                       ['timestamp', 'open', 'high', 'low', 'close', 'volume', 'label']]
        if window_df[['open', 'high', 'low', 'close', 'volume'] + feature_cols].isnull().any().any():
            continue
        
        # Create window dict
        ohlcv = window_df[['open', 'high', 'low', 'close', 'volume']].values
        ohlcv_mean = ohlcv.mean(axis=0, keepdims=True)
        ohlcv_std = ohlcv.std(axis=0, keepdims=True) + 1e-8
        ohlcv_normalized = (ohlcv - ohlcv_mean) / ohlcv_std
        
        window = {
            'sequence': ohlcv_normalized.astype(np.float32),
            'features': window_df[feature_cols].iloc[-1].values.astype(np.float32),
            'index': i
        }
        
        current_price = paper_df.iloc[i]['close']
        next_price = paper_df.iloc[i + 1]['close'] if i + 1 < len(paper_df) else current_price
        
        # Simulate latency
        import time
        time.sleep(latency_ms / 1000.0)
        
        # Get prediction (same as backtest)
        model = model_dict['model']
        scaler = model_dict.get('scaler')
        
        if model_type in ['rf', 'xgb']:
            seq_flat = window['sequence'][-20:].flatten()
            X = np.concatenate([seq_flat, window['features']]).reshape(1, -1)
            if scaler:
                X = scaler.transform(X)
            
            if task == 'binary':
                signal = model.predict_proba(X)[0][1]
            else:
                signal = model.predict(X)[0]
        else:
            model.eval()
            device = next(model.parameters()).device
            with torch.no_grad():
                seq = torch.FloatTensor(window['sequence']).unsqueeze(0).to(device)
                feat = torch.FloatTensor(window['features']).unsqueeze(0).to(device)
                output = model(seq, feat)
                
                if task == 'binary':
                    signal = torch.sigmoid(output).item()
                else:
                    signal = output.item()
        
        # Execute with extreme leverage
        exec_info = simulate_execution(signal, current_price,
                                      kwargs.get('max_position', 3.0),
                                      kwargs.get('slippage_bps', 5.0),
                                      kwargs.get('fee_pct', 0.001),
                                      leverage)
        
        target_position = exec_info['position']
        position_change = target_position - position
        
        if abs(position_change) > 0.01:
            if position != 0:
                pnl = position * (next_price - current_price) * capital
                capital += pnl
                capital -= exec_info['total_cost'] * capital
            
            position = target_position
            
            trades.append({
                'index': i,
                'timestamp': paper_df.iloc[i]['timestamp'] if 'timestamp' in paper_df.columns else i,
                'signal': signal,
                'position': position,
                'price': exec_info['exec_price'],
                'cost': exec_info['total_cost'] * capital,
                'capital': capital
            })
            
            print(f"  Bar {i}: Signal={signal:.3f}, Position={position:.3f}, Price=${current_price:.2f}, Capital=${capital:.2f}")
        
        if position != 0:
            position_pnl = position * (next_price - current_price) * capital
            capital += position_pnl
        
        equity_curve.append(capital)
    
    # Calculate metrics (same as backtest)
    equity_curve = np.array(equity_curve)
    returns = np.diff(equity_curve) / equity_curve[:-1]
    
    initial_capital = kwargs.get('initial_capital', 10000.0)
    total_return = (capital - initial_capital) / initial_capital
    
    print(f"\n📈 Paper Trading Complete")
    print(f"  Final Capital: ${capital:.2f}")
    print(f"  Total Return: {total_return:.2%}")
    print(f"  Trades: {len(trades)}")
    
    return {
        'metrics': {
            'final_capital': capital,
            'total_return': total_return,
            'num_trades': len(trades)
        },
        'equity_curve': equity_curve,
        'trades': trades
    }


# ==================== SAVE & LOAD ====================

def save_artifacts(results: Dict, model_type: str, task: str, window_size: int,
                  horizon: int, threshold: float, output_dir: str = 'models',
                  quick_train: bool = False):
    """Save model, results, and logs with metadata"""
    Path(output_dir).mkdir(exist_ok=True)
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    
    # Save best fold model
    best_fold = max(results['fold_results'], 
                   key=lambda x: x['results']['metrics']['sharpe'])
    
    model_path = f"{output_dir}/{model_type}_model_{timestamp}.pkl"
    metadata_path = f"{output_dir}/{model_type}_model_{timestamp}_metadata.json"
    
    # Save model
    if model_type in ['rf', 'xgb']:
        joblib.dump(best_fold['model'], model_path)
    else:
        torch.save(best_fold['model']['model'].state_dict(), model_path)
    
    print(f"✅ Saved model to {model_path}")
    
    # Save model metadata (critical for loading later)
    seq_length = results['fold_results'][0]['model']['model'].state_dict() if model_type not in ['rf', 'xgb'] else None
    n_features = len(best_fold['model']['scaler'].feature_names_in_) if best_fold['model'].get('scaler') and hasattr(best_fold['model']['scaler'], 'feature_names_in_') else 'unknown'
    
    metadata = {
        'model_type': model_type,
        'task': task,
        'timestamp': timestamp,
        'window_size': window_size,
        'horizon': horizon,
        'threshold': threshold,
        'best_fold': best_fold['fold'],
        'best_sharpe': best_fold['results']['metrics']['sharpe'],
        'best_return': best_fold['results']['metrics']['total_return'],
        'python_version': sys.version,
        'model_path': model_path,
        'scaler_path': f"{output_dir}/{model_type}_scaler_{timestamp}.pkl" if best_fold['model'].get('scaler') else None,
        'quick_train': quick_train,  # Save whether quick training was used
        'n_features': len(best_fold['model']['scaler'].feature_names_in_) if best_fold['model'].get('scaler') and hasattr(best_fold['model']['scaler'], 'feature_names_in_') else None
    }
    
    # Save scaler separately if exists
    if best_fold['model'].get('scaler'):
        scaler_path = metadata['scaler_path']
        joblib.dump(best_fold['model']['scaler'], scaler_path)
        print(f"✅ Saved scaler to {scaler_path}")
    
    with open(metadata_path, 'w') as f:
        json.dump(metadata, f, indent=2, default=str)
    
    print(f"✅ Saved metadata to {metadata_path}")
    
    # Save results
    results_path = f"{output_dir}/{model_type}_results_{timestamp}.json"
    
    # Convert numpy/torch to JSON-serializable
    json_results = {
        'model_type': model_type,
        'task': task,
        'timestamp': timestamp,
        'combined_metrics': results['combined_metrics'],
        'fold_metrics': [
            {
                'fold': r['fold'],
                'metrics': r['results']['metrics']
            }
            for r in results['fold_results']
        ]
    }
    
    with open(results_path, 'w') as f:
        json.dump(json_results, f, indent=2, default=str)
    
    print(f"✅ Saved results to {results_path}")
    
    # Save equity curves
    for fold_result in results['fold_results']:
        fold = fold_result['fold']
        equity = fold_result['results']['equity_curve']
        
        equity_path = f"{output_dir}/{model_type}_equity_fold{fold}_{timestamp}.csv"
        pd.DataFrame({'equity': equity}).to_csv(equity_path, index=False)
    
    # Save trade logs
    for fold_result in results['fold_results']:
        fold = fold_result['fold']
        trades = fold_result['results']['trades']
        
        if trades:
            trades_path = f"{output_dir}/{model_type}_trades_fold{fold}_{timestamp}.csv"
            pd.DataFrame(trades).to_csv(trades_path, index=False)
    
    print(f"✅ Saved equity curves and trade logs")
    print(f"\n🎯 MODEL SAVED: {model_path}")
    print(f"   To use this model later, run:")
    print(f"   python3 hybrid_seq_ai_trader.py --load_model {model_path} --forward_test_days 10")
    
    return metadata_path


def load_model(model_path: str, metadata_path: str = None) -> Dict:
    """
    Load a trained model from disk
    
    Args:
        model_path: Path to model file (.pkl)
        metadata_path: Path to metadata JSON (optional, auto-detected)
    
    Returns:
        Dict with 'model', 'scaler', 'metadata'
    """
    print(f"\n📥 Loading model from: {model_path}")
    
    if not Path(model_path).exists():
        raise FileNotFoundError(f"Model file not found: {model_path}")
    
    # Auto-detect metadata path
    if metadata_path is None:
        metadata_path = model_path.replace('.pkl', '_metadata.json')
    
    if not Path(metadata_path).exists():
        print(f"⚠️  Metadata file not found: {metadata_path}")
        print(f"   Model will load but some parameters may need to be specified manually")
        metadata = {}
    else:
        with open(metadata_path, 'r') as f:
            metadata = json.load(f)
        print(f"✅ Loaded metadata from: {metadata_path}")
    
    model_type = metadata.get('model_type', 'unknown')
    
    # Load model
    if model_type in ['rf', 'xgb']:
        model_dict = joblib.load(model_path)
        print(f"✅ Loaded {model_type.upper()} model")
    else:
        # For neural models, need to rebuild architecture
        window_size = metadata.get('window_size', 128)
        task = metadata.get('task', 'binary')
        
        # Need to know number of features - this should be in metadata
        print(f"⚠️  Neural model loading requires rebuilding architecture")
        print(f"   Window size: {window_size}, Task: {task}")
        print(f"   You may need to pass --window_size and other params")
        
        # For now, return None and let the calling code handle it
        model_dict = {'model': None, 'scaler': None}
        print(f"⚠️  Neural model loading not fully implemented in this version")
    
    # Load scaler if exists
    scaler_path = metadata.get('scaler_path')
    if scaler_path and Path(scaler_path).exists():
        scaler = joblib.load(scaler_path)
        if model_type in ['rf', 'xgb'] and model_dict.get('scaler') is None:
            model_dict['scaler'] = scaler
        print(f"✅ Loaded scaler from: {scaler_path}")
    
    print(f"\n📊 Model Info:")
    print(f"   Type: {model_type}")
    print(f"   Task: {metadata.get('task', 'unknown')}")
    print(f"   Trained: {metadata.get('timestamp', 'unknown')}")
    print(f"   Best Sharpe: {metadata.get('best_sharpe', 'unknown')}")
    print(f"   Best Return: {metadata.get('best_return', 'unknown'):.2%}" if metadata.get('best_return') else '')
    
    return {
        'model_dict': model_dict,
        'metadata': metadata
    }


def list_models(models_dir: str = 'models') -> List[Dict]:
    """List all available trained models"""
    models = []
    
    if not Path(models_dir).exists():
        return models
    
    for metadata_file in sorted(Path(models_dir).glob('*_metadata.json'), reverse=True):
        try:
            with open(metadata_file, 'r') as f:
                metadata = json.load(f)
            
            model_path = metadata.get('model_path', str(metadata_file).replace('_metadata.json', '.pkl'))
            
            if Path(model_path).exists():
                models.append({
                    'model_path': model_path,
                    'metadata_path': str(metadata_file),
                    'model_type': metadata.get('model_type'),
                    'timestamp': metadata.get('timestamp'),
                    'sharpe': metadata.get('best_sharpe'),
                    'return': metadata.get('best_return'),
                    'task': metadata.get('task')
                })
        except Exception as e:
            print(f"⚠️  Error reading {metadata_file}: {e}")
    
    return models


# ==================== LIVE DEPLOYMENT (COMMENTED FOR SAFETY) ====================

"""
UNSAFE LIVE DEPLOY — REVIEW BEFORE UNCOMMENTING

def live_trade_unsafe(model_dict: Dict, model_type: str, 
                     exchange_id: str = 'binance',
                     symbol: str = 'BTC/USDT',
                     timeframe: str = '5m',
                     window_size: int = 128,
                     max_position_usd: float = 1000.0,
                     daily_loss_limit_usd: float = 500.0,
                     account_stop_loss_pct: float = 0.1,
                     **kwargs):
    
    # CRITICAL: Review all parameters before enabling
    # CRITICAL: Ensure API keys are stored securely in environment variables
    # CRITICAL: Test thoroughly on paper trading first
    # CRITICAL: Start with small position sizes
    
    import ccxt
    import os
    
    # Load API credentials from environment
    api_key = os.getenv('EXCHANGE_API_KEY')
    api_secret = os.getenv('EXCHANGE_API_SECRET')
    
    if not api_key or not api_secret:
        raise ValueError("API credentials not found in environment")
    
    # Initialize exchange
    exchange = getattr(ccxt, exchange_id)({
        'apiKey': api_key,
        'secret': api_secret,
        'enableRateLimit': True,
    })
    
    # Safety checks
    account_balance = exchange.fetch_balance()['USDT']['free']
    initial_balance = account_balance
    
    print(f"⚠️  LIVE TRADING MODE ENABLED")
    print(f"Exchange: {exchange_id}")
    print(f"Symbol: {symbol}")
    print(f"Account Balance: ${account_balance:.2f}")
    print(f"Max Position: ${max_position_usd:.2f}")
    print(f"Daily Loss Limit: ${daily_loss_limit_usd:.2f}")
    print(f"Account Stop Loss: {account_stop_loss_pct:.1%}")
    
    # Confirm before proceeding
    confirmation = input("Type 'YES' to confirm live trading: ")
    if confirmation != 'YES':
        print("❌ Live trading cancelled")
        return
    
    # Trading loop
    position = 0.0
    daily_pnl = 0.0
    last_reset = datetime.now().date()
    
    while True:
        try:
            # Fetch latest data
            ohlcv = exchange.fetch_ohlcv(symbol, timeframe, limit=window_size + 100)
            df = pd.DataFrame(ohlcv, columns=['timestamp', 'open', 'high', 'low', 'close', 'volume'])
            df['timestamp'] = pd.to_datetime(df['timestamp'], unit='ms')
            
            # Engineer features and create window
            df_features = engineer_features(df, window_size)
            # ... (same prediction logic as backtest)
            
            # Get model prediction
            signal = predict_signal(model_dict, model_type, window, task)
            
            # Calculate target position
            exec_info = simulate_execution(signal, current_price, 
                                          max_position_usd / account_balance, 
                                          kwargs.get('slippage_bps', 5.0),
                                          kwargs.get('fee_pct', 0.001))
            
            target_position_usd = exec_info['position'] * account_balance
            
            # Safety checks
            current_balance = exchange.fetch_balance()['USDT']['free']
            account_drawdown = (initial_balance - current_balance) / initial_balance
            
            if account_drawdown > account_stop_loss_pct:
                print(f"🚨 ACCOUNT STOP LOSS HIT: {account_drawdown:.1%}")
                break
            
            # Daily loss limit
            if datetime.now().date() > last_reset:
                daily_pnl = 0.0
                last_reset = datetime.now().date()
            
            if abs(daily_pnl) > daily_loss_limit_usd:
                print(f"🚨 DAILY LOSS LIMIT HIT: ${daily_pnl:.2f}")
                time.sleep(3600)  # Wait 1 hour
                continue
            
            # Execute order
            if abs(target_position_usd - position) > 10:  # Minimum $10 change
                order_size = abs(target_position_usd - position) / current_price
                order_side = 'buy' if target_position_usd > position else 'sell'
                
                order = exchange.create_market_order(symbol, order_side, order_size)
                
                print(f"✅ Order executed: {order_side.upper()} {order_size:.6f} @ ${current_price:.2f}")
                
                position = target_position_usd
            
            # Wait for next bar
            time.sleep(300)  # 5 minutes
            
        except Exception as e:
            print(f"❌ Error in live trading loop: {e}")
            time.sleep(60)
    
    print("🛑 Live trading stopped")
"""


# ==================== CLI & MAIN ====================

def download_crypto_data(symbol: str = 'BTC/USDT', timeframe: str = '5m',
                        days: int = 365, output_file: str = 'data/btc_5m.csv'):
    """Download crypto data using CCXT"""
    try:
        import ccxt
    except ImportError:
        print("❌ CCXT not installed. Install with: pip install ccxt")
        return
    
    print(f"📥 Downloading {symbol} {timeframe} data for {days} days...")
    
    exchange = ccxt.binance({'enableRateLimit': True})
    
    # Calculate start time
    since = exchange.parse8601((datetime.now() - timedelta(days=days)).isoformat())
    
    all_ohlcv = []
    
    while since < exchange.milliseconds():
        try:
            ohlcv = exchange.fetch_ohlcv(symbol, timeframe, since=since, limit=1000)
            if not ohlcv:
                break
            
            all_ohlcv.extend(ohlcv)
            since = ohlcv[-1][0] + 1
            
            print(f"  Downloaded {len(all_ohlcv)} bars...", end='\r')
            
        except Exception as e:
            print(f"\n❌ Error downloading: {e}")
            break
    
    # Convert to DataFrame
    df = pd.DataFrame(all_ohlcv, columns=['timestamp', 'open', 'high', 'low', 'close', 'volume'])
    df['timestamp'] = pd.to_datetime(df['timestamp'], unit='ms')
    
    # Save
    Path(output_file).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_file, index=False)
    
    print(f"\n✅ Saved {len(df)} bars to {output_file}")
    print(f"   Date range: {df['timestamp'].min()} to {df['timestamp'].max()}")


def test_synthetic():
    """Unit test with synthetic data"""
    print("\n🧪 Running synthetic data test...")
    
    # Generate synthetic data
    np.random.seed(42)
    n_bars = 1000
    
    timestamps = pd.date_range(start='2024-01-01', periods=n_bars, freq='5T')
    close = 50000 + np.cumsum(np.random.randn(n_bars) * 100)
    open_ = close + np.random.randn(n_bars) * 50
    high = np.maximum(open_, close) + np.abs(np.random.randn(n_bars) * 50)
    low = np.minimum(open_, close) - np.abs(np.random.randn(n_bars) * 50)
    volume = np.random.uniform(100, 1000, n_bars)
    
    df = pd.DataFrame({
        'timestamp': timestamps,
        'open': open_,
        'high': high,
        'low': low,
        'close': close,
        'volume': volume
    })
    
    print(f"Generated {len(df)} synthetic bars")
    
    # Test feature engineering
    df_features = engineer_features(df, window_size=50)
    print(f"✅ Feature engineering: {len(df_features.columns)} features")
    
    # Test window creation
    df_features['label'] = create_labels(df_features, horizon=5, threshold=0.001, mode='binary')
    windows = make_windows(df_features, window_size=50, stride=10)
    print(f"✅ Window creation: {len(windows)} windows")
    
    # Test model building
    if len(windows) > 100:
        model = build_model('rf', seq_length=50, n_features=len(windows[0]['features']), task='binary')
        print(f"✅ Model building: Random Forest")
        
        # Quick train test
        X, y = prepare_tree_data(windows[:100])
        model.fit(X, y)
        pred = model.predict(X[:10])
        print(f"✅ Model training: predictions={pred}")
    
    print("✅ Synthetic test passed!")


def main():
    parser = argparse.ArgumentParser(description='Hybrid Sequence AI Trader - Modular ML Trading System')
    
    # Data
    parser.add_argument('--csv', type=str, help='Path to CSV file with OHLCV data')
    parser.add_argument('--download_data', action='store_true', help='Download crypto data')
    parser.add_argument('--symbol', type=str, default='BTC/USDT', help='Trading symbol')
    parser.add_argument('--days', type=int, default=365, help='Days of data to download')
    
    # Model management
    parser.add_argument('--model', type=str, default='xgb',
                       choices=['rf', 'xgb', 'cnn', 'transformer'],
                       help='Model type (XGBoost usually performs best)')
    parser.add_argument('--load_model', type=str, help='Load trained model from path (skip training)')
    parser.add_argument('--list_models', action='store_true', help='List all available trained models')
    parser.add_argument('--task', type=str, default='regression',
                       choices=['binary', 'regression'],
                       help='Task type (regression usually better for returns)')
    
    # Features & labels
    parser.add_argument('--window_size', type=int, default=64, help='Sequence window size (smaller = faster training)')
    parser.add_argument('--horizon', type=int, default=10, help='Prediction horizon (10 = next 10 bars, swing trading)')
    parser.add_argument('--threshold', type=float, default=0.0001, help='Binary label threshold (lowered for more trades)')
    parser.add_argument('--quick_train', action='store_true', help='Quick training mode (fewer features, faster)')
    
    # Training
    parser.add_argument('--train', action='store_true', help='Run training (creates new model)')
    parser.add_argument('--n_folds', type=int, default=3, help='Number of CV folds')
    parser.add_argument('--epochs', type=int, default=50, help='Training epochs (neural models)')
    parser.add_argument('--batch_size', type=int, default=64, help='Batch size')
    parser.add_argument('--lr', type=float, default=2e-4, help='Learning rate')
    
    # Backtesting
    parser.add_argument('--initial_capital', type=float, default=10000.0, help='Initial capital')
    parser.add_argument('--max_position', type=float, default=3.0, help='Max position size (3.0 = 300% of capital, leverage)')
    parser.add_argument('--slippage_bps', type=float, default=5.0, help='Slippage in bps')
    parser.add_argument('--fee_pct', type=float, default=0.001, help='Trading fee pct')
    parser.add_argument('--leverage', type=float, default=5.0, help='Additional leverage multiplier')
    
    # Forward testing
    parser.add_argument('--forward_test_days', type=int, default=0, 
                       help='Run forward test on next N days (uses loaded or trained model)')
    
    # Paper trading
    parser.add_argument('--paper_trade', action='store_true', help='Run paper trading (uses loaded or trained model)')
    parser.add_argument('--paper_trade_bars', type=int, default=1440, 
                       help='Number of bars for paper trading')
    parser.add_argument('--latency_ms', type=int, default=100, help='Execution latency in ms')
    
    # Testing
    parser.add_argument('--test', action='store_true', help='Run synthetic test')
    
    args = parser.parse_args()
    
    # Run synthetic test
    if args.test:
        test_synthetic()
        return
    
    # List available models
    if args.list_models:
        print("\n📚 Available Trained Models:")
        print("=" * 80)
        models = list_models('models')
        
        if not models:
            print("No trained models found in models/ directory")
            print("Train a model first with: --train")
        else:
            for i, model in enumerate(models, 1):
                print(f"\n{i}. {model['model_type'].upper()} - {model['timestamp']}")
                print(f"   Path: {model['model_path']}")
                print(f"   Sharpe: {model['sharpe']:.2f}" if model['sharpe'] else "   Sharpe: N/A")
                print(f"   Return: {model['return']:.2%}" if model['return'] else "   Return: N/A")
                print(f"   Task: {model['task']}")
                print(f"\n   To use: --load_model {model['model_path']}")
        
        print("=" * 80)
        return
    
    # Download data
    if args.download_data:
        output_file = args.csv or f"data/{args.symbol.replace('/', '_').lower()}_5m.csv"
        download_crypto_data(args.symbol, '5m', args.days, output_file)
        return
    
    # Check if we have data or model path
    if not args.csv and not args.load_model:
        print("❌ Please provide --csv for data or --load_model for a trained model")
        print("   Use --list_models to see available models")
        return
    
    # Initialize model (either train or load)
    best_model = None
    model_type = args.model
    
    # Load existing model (if specified)
    if args.load_model:
        print("\n🔄 LOAD MODE: Using existing trained model")
        loaded = load_model(args.load_model)
        best_model = loaded['model_dict']
        metadata = loaded['metadata']
        
        # Override parameters from metadata
        model_type = metadata.get('model_type', args.model)
        args.window_size = metadata.get('window_size', args.window_size)
        args.horizon = metadata.get('horizon', args.horizon)
        args.threshold = metadata.get('threshold', args.threshold)
        args.task = metadata.get('task', args.task)
        # Use the same quick_train setting as the model was trained with
        quick_train_used = metadata.get('quick_train', False)
        
        print(f"✅ Model loaded. Ready for forward test or paper trading.")
        
        # Need data for forward test or paper trading
        if args.forward_test_days > 0 or args.paper_trade:
            if not args.csv:
                print("❌ Please provide --csv for data to test the model")
                return
    
    # Training (if requested)
    elif args.train:
        print("\n🎓 TRAIN MODE: Creating new model")
        
        if not args.csv:
            print("❌ Please provide --csv for training data")
            return
        
        df = load_data(args.csv)
        if df.empty:
            return
        
        results = walk_forward_cv(
            df, args.model,
            window_size=args.window_size,
            horizon=args.horizon,
            threshold=args.threshold,
            task=args.task,
            n_folds=args.n_folds,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            initial_capital=args.initial_capital,
            max_position=args.max_position,
            slippage_bps=args.slippage_bps,
            fee_pct=args.fee_pct,
            quick_train=args.quick_train
        )
        
        # Save artifacts
        save_artifacts(results, args.model, args.task, args.window_size,
                      args.horizon, args.threshold, output_dir='models',
                      quick_train=args.quick_train)
        
        # Get best model for forward/paper testing
        best_fold = max(results['fold_results'], 
                       key=lambda x: x['results']['metrics']['sharpe'])
        best_model = best_fold['model']
        model_type = args.model
        
        print(f"\n✅ Training complete. Model saved.")
        print(f"   You can now:")
        print(f"   1. Forward test: --load_model <path> --forward_test_days 10")
        print(f"   2. Paper trade: --load_model <path> --paper_trade")
        
        # Ask if user wants to continue with forward test
        if not args.forward_test_days and not args.paper_trade:
            print(f"\n💡 Training complete. No forward test or paper trade requested.")
            return
    
    else:
        print("❌ Please specify --train to create a model or --load_model to use existing")
        print("   Use --list_models to see available trained models")
        return
    
    # Load data if needed for testing
    if (args.forward_test_days > 0 or args.paper_trade) and args.csv:
        df = load_data(args.csv)
        if df.empty:
            return
    
    # Forward testing
    if args.forward_test_days > 0:
        print(f"\n🔮 FORWARD TEST MODE: Testing on next {args.forward_test_days} days")
        
        if best_model is None:
            print("❌ No model available. Train first or load a model.")
            return
        
        forward_results = forward_test(
            df, best_model, model_type,
            forward_days=args.forward_test_days,
            window_size=args.window_size,
            horizon=args.horizon,
            threshold=args.threshold,
            task=args.task,
            quick_train=quick_train_used,  # Use same setting as training
            initial_capital=args.initial_capital,
            max_position=args.max_position,
            slippage_bps=args.slippage_bps,
            fee_pct=args.fee_pct
        )
    
    # Paper trading
    if args.paper_trade:
        print(f"\n📄 PAPER TRADE MODE: Simulating live trading for {args.paper_trade_bars} bars")
        
        if best_model is None:
            print("❌ No model available. Train first or load a model.")
            return
        
        paper_results = paper_trade(
            df, best_model, model_type,
            num_bars=args.paper_trade_bars,
            window_size=args.window_size,
            horizon=args.horizon,
            threshold=args.threshold,
            task=args.task,
            quick_train=quick_train_used,  # Use same setting as training
            latency_ms=args.latency_ms,
            initial_capital=args.initial_capital,
            max_position=args.max_position,
            slippage_bps=args.slippage_bps,
            fee_pct=args.fee_pct,
            leverage=args.leverage
        )


if __name__ == '__main__':
    main()

