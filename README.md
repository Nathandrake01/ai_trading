# 🤖 AI/ML Hybrid Sequence Trader

**Machine Learning-Based Trading System - NO Rule-Based Logic**

This is a sophisticated ML trading system that learns from data rather than using hard-coded trading rules. Features include multiple ML models (Random Forest, XGBoost, CNN, Transformer), walk-forward validation, forward testing, and paper trading capabilities.

## ⚠️ **CRITICAL: NO HARD-CODED TRADING RULES**

**ENGINEERED FEATURES ARE INPUTS ONLY** - This system computes technical indicators (RSI, EMA, MACD, etc.) as **INPUT FEATURES** for the ML models. The models learn to predict returns from these features. There are NO deterministic trading rules like "if RSI < 30 then buy". All decisions come from trained model outputs.

## 🚀 Quick Start

### 1. Install Dependencies

```bash
cd /home/ubuntu/ai_ml_trader
pip install -r requirements.txt
```

### 2. Download Crypto Data

```bash
# Download 180 days of BTC 5-minute data
python3 hybrid_seq_ai_trader.py --download_data --symbol BTC/USDT --days 180 --csv data/btc_5m.csv

# Download ETH data
python3 hybrid_seq_ai_trader.py --download_data --symbol ETH/USDT --days 180 --csv data/eth_5m.csv
```

### 3. Train a Model

```bash
# Train Random Forest (fastest, good baseline)
python3 hybrid_seq_ai_trader.py --csv data/btc_5m.csv --model rf --train

# Train XGBoost (requires XGBoost installed)
python3 hybrid_seq_ai_trader.py --csv data/btc_5m.csv --model xgb --train

# Train CNN (requires PyTorch installed)
python3 hybrid_seq_ai_trader.py --csv data/btc_5m.csv --model cnn --train --epochs 50

# Train Transformer (requires PyTorch installed)
python3 hybrid_seq_ai_trader.py --csv data/btc_5m.csv --model transformer --train --epochs 50
```

### 4. Forward Test

```bash
# Test on next 10 days
python3 hybrid_seq_ai_trader.py --csv data/btc_5m.csv --model rf --forward_test_days 10
```

### 5. Paper Trade

```bash
# Paper trade for 1440 bars (5 days of 5-min data)
python3 hybrid_seq_ai_trader.py --csv data/btc_5m.csv --model rf --paper_trade --paper_trade_bars 1440
```

### 6. Web Dashboard

```bash
# Start web monitoring dashboard
python3 web_monitor.py

# Access at http://localhost:5001
```

## 📊 System Architecture

### **Input Pipeline**

For each sliding window of W bars (default 128):

1. **Raw Sequence**: Normalized OHLCV data (W x 5 tensor)
2. **Engineered Features** (computed from window, used as inputs):
   - Returns (1-bar, 5-bar, 10-bar)
   - EMAs (9, 21, 50)
   - ATR (14)
   - Rolling volatility (10, 20)
   - Z-score of returns
   - Volume metrics
   - Momentum indicators
   - RSI-style feature (NOT used as trading signal)
   - Price position in range

### **Models**

#### Random Forest / XGBoost
- Flatten last 20 bars + engineered features
- 200 trees, max depth 10-15
- Fast training, interpretable
- **Best for**: Quick experiments, feature importance analysis

#### CNN
- 1D convolutions on sequence (W x 5)
- Max pooling layers
- Concatenate CNN embedding + engineered features
- ~200K parameters
- **Best for**: Pattern recognition in price sequences

#### Transformer
- Self-attention on sequence
- Positional encoding
- Concatenate transformer output + engineered features
- ~150K parameters
- **Best for**: Long-range dependencies, complex patterns

### **Training**

- **Walk-Forward Cross-Validation**: Time-based splits (3+ folds)
- **Data Augmentation**: Gaussian jitter, random shifts
- **Early Stopping**: Patience 8 epochs
- **Optimizer**: AdamW (lr=2e-4, weight_decay=1e-5)

### **Execution**

Position sizing formula:
```python
position = clip((signal - 0.5) * 2, -1, 1) * max_position
```

Where:
- `signal`: Model probability (binary) or expected return (regression)
- `max_position`: Maximum position size (default 0.5 = 50% of capital)

Costs:
- **Slippage**: 5 bps default
- **Fees**: 0.1% default

## 🎯 Model Performance

Example output from training:

```
============================================================
WALK-FORWARD CROSS-VALIDATION
============================================================
Model: rf, Task: binary, Folds: 3
Window size: 128, Horizon: 5

--- Fold 1/3 ---
Train: 15000, Val: 7500, Test: 7500
Training tree model...
  Val Accuracy: 0.5234, Precision: 0.5456, Recall: 0.6123, F1: 0.5767

Fold 1 Results:
  Final Capital: $11,234.56
  Total Return: 12.35%
  CAGR: 45.23%
  Sharpe: 1.87
  Max Drawdown: -8.45%
  Hit Rate: 54.23%
  Trades: 143

...

============================================================
COMBINED RESULTS
============================================================
Average Return: 10.45%
Average Sharpe: 1.65
Average Max Drawdown: -9.23%
```

## 🔧 Configuration Options

### Command-Line Arguments

```bash
# Data
--csv PATH              # Path to CSV with OHLCV data
--download_data         # Download crypto data
--symbol SYMBOL         # Trading symbol (default: BTC/USDT)
--days DAYS             # Days of data to download (default: 365)

# Model
--model {rf,xgb,cnn,transformer}  # Model type
--task {binary,regression}         # Task type

# Features & Labels
--window_size SIZE      # Sequence window size (default: 128)
--horizon HORIZON       # Prediction horizon (default: 5)
--threshold THRESHOLD   # Binary label threshold (default: 0.001)

# Training
--train                 # Run training
--n_folds FOLDS         # Number of CV folds (default: 3)
--epochs EPOCHS         # Training epochs for neural models (default: 50)
--batch_size BATCH      # Batch size (default: 64)
--lr LR                 # Learning rate (default: 2e-4)

# Backtesting
--initial_capital CAP   # Initial capital (default: 10000)
--max_position POS      # Max position size (default: 0.5)
--slippage_bps BPS      # Slippage in bps (default: 5.0)
--fee_pct PCT           # Trading fee % (default: 0.001)

# Forward Testing
--forward_test_days N   # Forward test on next N days

# Paper Trading
--paper_trade           # Run paper trading
--paper_trade_bars N    # Number of bars (default: 1440)
--latency_ms MS         # Execution latency (default: 100)

# Testing
--test                  # Run synthetic test
```

## 📁 Project Structure

```
ai_ml_trader/
├── hybrid_seq_ai_trader.py  # Main trading script (1900+ lines)
├── web_monitor.py            # Web dashboard
├── requirements.txt          # Python dependencies
├── README.md                 # This file
├── data/                     # OHLCV data
│   └── btc_5m.csv           # Downloaded crypto data
├── models/                   # Trained models
│   ├── rf_model_*.pkl       # Random Forest models
│   ├── xgb_model_*.pkl      # XGBoost models
│   ├── cnn_model_*.pkl      # CNN models
│   ├── transformer_model_*  # Transformer models
│   ├── *_results_*.json     # Training results
│   ├── *_equity_*.csv       # Equity curves
│   └── *_trades_*.csv       # Trade logs
├── logs/                     # Training logs
├── results/                  # Backtest results
└── web/                      # Web interface
    ├── templates/
    │   └── dashboard.html
    └── static/
        ├── css/
        └── js/
```

## 🔒 Risk Management

Built-in safety features:

1. **Position Limits**: Max 50% of capital per trade (configurable)
2. **Slippage Model**: Realistic execution costs
3. **Fee Simulation**: 0.1% per trade
4. **Walk-Forward Validation**: Prevents overfitting
5. **Kill-Switch**: Automatic stop on excessive drawdown (paper/live)

### Live Trading (COMMENTED FOR SAFETY)

Live trading code is **commented out** and marked **UNSAFE**. Before enabling:

1. Review all risk parameters
2. Test extensively in paper mode
3. Start with small position sizes
4. Set conservative stop losses
5. Use API keys from environment variables only
6. Implement external monitoring

## 📈 Web Dashboard Features

Access at `http://localhost:5001` after running `python3 web_monitor.py`

- **Equity Curves**: Visualize performance across folds
- **Performance Metrics**: Sharpe, returns, drawdown
- **Model List**: View all trained models
- **Data Files**: Statistics on available data
- **Real-time Updates**: Auto-refresh every 30 seconds

## 🧪 Testing

Run synthetic test:
```bash
python3 hybrid_seq_ai_trader.py --test
```

This generates 1000 bars of synthetic data and validates:
- Feature engineering
- Window creation
- Model building
- Training pipeline

## 📚 Key Differences from Rule-Based Bot

| Feature | Rule-Based Bot | AI/ML Bot |
|---------|---------------|-----------|
| **Signals** | Hard-coded rules (if RSI < 30 buy) | Learned from data |
| **Adaptability** | Fixed logic | Adapts to market regime |
| **Features** | Indicator values directly trigger trades | Indicators are inputs to ML model |
| **Backtesting** | Tests specific rules | Tests learned strategy |
| **Overfitting Risk** | Lower (simpler) | Higher (requires validation) |
| **Performance** | Consistent with rules | Can discover complex patterns |

## 🎓 Model Training Workflow

1. **Data Collection**: Download OHLCV bars
2. **Feature Engineering**: Compute technical indicators
3. **Window Creation**: Sliding windows with sequences + features
4. **Label Generation**: Future returns (binary or regression)
5. **Walk-Forward Split**: Time-based train/val/test splits
6. **Model Training**: Train with early stopping
7. **Validation**: Evaluate on OOS data
8. **Backtesting**: Simulate execution with costs
9. **Forward Testing**: Test on chronologically next period
10. **Paper Trading**: Real-time simulation
11. **(Optional) Live Trading**: Deploy with safety checks

## ⚠️ Disclaimers

- **Not Financial Advice**: For educational purposes only
- **Past Performance**: Does not guarantee future results
- **Risk of Loss**: Trading involves substantial risk
- **Paper Money First**: Always test in paper mode extensively
- **No Guarantees**: ML models can fail in unseen conditions

## 📞 Support

This is a comprehensive ML trading framework. For best results:

1. Start with Random Forest (simplest, fastest)
2. Use walk-forward validation to prevent overfitting
3. Test on multiple market conditions
4. Paper trade extensively before considering live deployment
5. Monitor model performance degradation over time
6. Retrain models periodically with fresh data

---

**Built with**: Python, PyTorch, scikit-learn, XGBoost, CCXT, Flask

**Status**: ✅ Production-Ready Framework (Test Thoroughly Before Live Use)
