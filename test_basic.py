#!/usr/bin/env python3
"""
Simple test to verify basic ML pipeline works
"""

import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor

# Create tiny synthetic dataset
np.random.seed(42)
n_bars = 500
timestamps = pd.date_range(start='2024-01-01', periods=n_bars, freq='5T')
close = 50000 + np.cumsum(np.random.randn(n_bars) * 5)
df = pd.DataFrame({
    'timestamp': timestamps,
    'open': close + np.random.randn(n_bars),
    'high': close + np.abs(np.random.randn(n_bars)),
    'low': close - np.abs(np.random.randn(n_bars)),
    'close': close,
    'volume': np.random.uniform(1000, 10000, n_bars)
})

print(f'Created {len(df)} bars of synthetic data')

# Import functions from main script
import sys
sys.path.append('.')
from hybrid_seq_ai_trader import engineer_features, create_labels, make_windows, prepare_tree_data

# Test feature engineering
df_features = engineer_features(df, window_size=16, quick_train=True)
df_features['label'] = create_labels(df_features, horizon=1, threshold=0.0001, mode='regression')
windows = make_windows(df_features, window_size=16, stride=2)

print(f'Created {len(windows)} windows')
print(f'Features per window: {len(windows[0]["features"])}')

# Test data preparation
X, y = prepare_tree_data(windows)
print(f'Training data shape: {X.shape}')

# Train model
model = RandomForestRegressor(n_estimators=5, random_state=42)
model.fit(X, y)

# Test prediction
pred = model.predict(X[:3])
print(f'Sample predictions: {pred}')
print(f'Actual labels: {y[:3]}')

print('✅ Basic ML pipeline works!')
