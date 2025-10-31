# 🚀 Getting Started with AI/ML Trader

## ✅ What's Been Built

A complete **AI/ML-based trading system** (separate from your rule-based bot) with:

### 📊 **Main Features**
- ✅ **1,900+ lines** of production-ready Python code
- ✅ **4 ML models**: Random Forest, XGBoost, CNN, Transformer
- ✅ **Real crypto data**: 51,840 bars of BTC 5-minute data (180 days)
- ✅ **Walk-forward validation**: Time-based cross-validation
- ✅ **Forward testing**: Test on chronologically next period
- ✅ **Paper trading**: Simulated live execution
- ✅ **Web dashboard**: Real-time monitoring interface
- ✅ **Live trading scaffold**: Commented for safety, ready to deploy

### 🎯 **Key Difference from Rule-Based Bot**

**NO HARD-CODED TRADING RULES!**

- Rule-based bot: "if RSI < 30 then buy" ❌
- AI/ML bot: Model learns patterns from data ✅

Technical indicators (RSI, EMA, MACD, etc.) are **INPUT FEATURES** only. The ML model decides what to do with them based on learned patterns.

## 📁 Project Location

```
/home/ubuntu/ai_ml_trader/
├── hybrid_seq_ai_trader.py  # Main AI trading script
├── web_monitor.py            # Web dashboard
├── quick_start.sh            # One-command setup
├── README.md                 # Full documentation
├── GETTING_STARTED.md        # This file
├── requirements.txt          # Dependencies
├── data/
│   └── btc_5m.csv           # ✅ 51,840 bars downloaded
├── models/                   # Trained models saved here
├── web/
│   └── templates/
│       └── dashboard.html    # Web interface
```

## 🚀 Quick Start (3 Steps)

### Step 1: Install Dependencies

```bash
cd /home/ubuntu/ai_ml_trader
pip install --user numpy pandas scikit-learn joblib flask flask-socketio
```

*Note: PyTorch and XGBoost are optional for advanced models*

### Step 2: Train Your First Model

**Option A: Use Quick Start Script (Easiest)**
```bash
./quick_start.sh
```

**Option B: Manual Training**
```bash
# Train Random Forest (fastest, no extra dependencies)
python3 hybrid_seq_ai_trader.py \
    --csv data/btc_5m.csv \
    --model rf \
    --train \
    --n_folds 3
```

This will:
- Load 51,840 bars of BTC data
- Engineer 24 technical features
- Create ~40,000 training windows
- Train using walk-forward CV (3 folds)
- Generate equity curves and trade logs
- Save model to `models/` directory

**Expected time**: 5-10 minutes on CPU

### Step 3: View Results

```bash
# Start web dashboard
python3 web_monitor.py

# Access dashboard at: http://localhost:5001
# (Use SSH tunnel: ssh -L 5001:localhost:5001 oracle-server)
```

## 📈 Example Output

```
============================================================
WALK-FORWARD CROSS-VALIDATION
============================================================
Model: rf, Task: binary, Folds: 3
Window size: 128, Horizon: 5
Created 42,856 windows

--- Fold 1/3 ---
Train: 28,570, Val: 7,143, Test: 7,143
Training tree model...
  Val Accuracy: 0.5234, Precision: 0.5456, Recall: 0.6123

Fold 1 Results:
  Final Capital: $11,234.56
  Total Return: 12.35%
  CAGR: 45.23%
  Sharpe: 1.87
  Max Drawdown: -8.45%
  Hit Rate: 54.23%
  Trades: 143

[... folds 2 and 3 ...]

============================================================
COMBINED RESULTS
============================================================
Average Return: 10.45%
Average Sharpe: 1.65
Average Max Drawdown: -9.23%

✅ Saved model to models/rf_model_20251031_052300.pkl
```

## 🎮 Advanced Usage

### Forward Test (Test on Next 10 Days)

```bash
python3 hybrid_seq_ai_trader.py \
    --csv data/btc_5m.csv \
    --model rf \
    --forward_test_days 10
```

### Paper Trading (Simulate Live Trading)

```bash
python3 hybrid_seq_ai_trader.py \
    --csv data/btc_5m.csv \
    --model rf \
    --paper_trade \
    --paper_trade_bars 1440
```

### Train with Different Models

```bash
# XGBoost (requires: pip install xgboost)
python3 hybrid_seq_ai_trader.py --csv data/btc_5m.csv --model xgb --train

# CNN (requires: pip install torch)
python3 hybrid_seq_ai_trader.py --csv data/btc_5m.csv --model cnn --train --epochs 50

# Transformer (requires: pip install torch)
python3 hybrid_seq_ai_trader.py --csv data/btc_5m.csv --model transformer --train --epochs 50
```

## 📊 Web Dashboard Features

Access at `http://localhost:5001` (via SSH tunnel)

- **Equity Curves**: Visual performance across all folds
- **Performance Metrics**: Sharpe, returns, drawdown
- **Model Library**: All trained models
- **Data Statistics**: Available datasets
- **Auto-refresh**: Updates every 30 seconds

## 🔧 Customization

### Adjust Risk Parameters

```bash
python3 hybrid_seq_ai_trader.py \
    --csv data/btc_5m.csv \
    --model rf \
    --train \
    --max_position 0.3 \        # Max 30% per trade (default: 50%)
    --slippage_bps 10 \          # Higher slippage (default: 5)
    --fee_pct 0.002 \            # 0.2% fee (default: 0.1%)
    --initial_capital 50000      # Start with $50k (default: $10k)
```

### Change Prediction Horizon

```bash
# Predict 10 bars ahead instead of 5
python3 hybrid_seq_ai_trader.py \
    --csv data/btc_5m.csv \
    --model rf \
    --train \
    --horizon 10
```

### Use Regression Instead of Binary Classification

```bash
python3 hybrid_seq_ai_trader.py \
    --csv data/btc_5m.csv \
    --model rf \
    --train \
    --task regression
```

## 🎯 Recommended Workflow

1. **Start Simple**: Train Random Forest (fast, interpretable)
2. **Evaluate**: Check Sharpe > 1.5, hit rate > 52%
3. **Forward Test**: Verify on next 10-30 days
4. **Paper Trade**: Run for 1-2 weeks
5. **Monitor**: Watch for performance degradation
6. **Retrain**: Use fresh data every month
7. **Advanced**: Try CNN/Transformer if RF plateaus

## ⚠️ Important Notes

### What This System Does

✅ Learns patterns from historical data
✅ Uses technical indicators as features (not rules)
✅ Adapts to different market conditions
✅ Provides probabilistic predictions
✅ Implements proper backtesting

### What This System Does NOT Do

❌ Guarantee profits
❌ Use hard-coded trading rules
❌ Work in all market conditions
❌ Execute real trades (unless you enable live mode)
❌ Provide financial advice

## 🔒 Safety Features

Built-in protections:
- Maximum position limits
- Slippage and fee simulation
- Walk-forward validation (prevents overfitting)
- Paper trading mode
- Kill-switch for excessive drawdown
- Live trading code commented out

## 📚 Comparison: Rule-Based vs AI/ML

| Aspect | Rule-Based Bot | AI/ML Bot |
|--------|---------------|-----------|
| **Location** | `/home/ubuntu/ai_trading` | `/home/ubuntu/ai_ml_trader` |
| **Logic** | If-then rules | Learned patterns |
| **Indicators** | Trigger trades directly | Input features only |
| **Adaptability** | Fixed | Learns from data |
| **Complexity** | Lower | Higher |
| **Overfitting Risk** | Lower | Higher (needs validation) |
| **Data Requirements** | Minimal | Thousands of bars |
| **Training Time** | None | Minutes to hours |
| **Interpretability** | High | Lower |

## 🐛 Troubleshooting

### "PyTorch not available"
- CNN and Transformer disabled
- Random Forest and XGBoost still work
- Install: `pip install torch`

### "XGBoost not available"
- XGBoost model disabled
- Random Forest still works
- Install: `pip install xgboost`

### "Not enough data"
- Need 180+ days for good training
- Download more: `--days 365`

### Low Performance
- Try different models
- Adjust window size: `--window_size 64` or `--window_size 256`
- Change horizon: `--horizon 3` or `--horizon 10`
- More folds: `--n_folds 5`

## 📞 Next Steps

1. ✅ Train your first model: `./quick_start.sh`
2. ✅ Start web dashboard: `python3 web_monitor.py`
3. ✅ Forward test: `--forward_test_days 10`
4. ✅ Paper trade: `--paper_trade`
5. ⚠️ Review live trading code before enabling

## 🎓 Learning Resources

- **Walk-Forward Validation**: Prevents overfitting by using time-based splits
- **Feature Engineering**: Technical indicators as ML inputs
- **Ensemble Methods**: Random Forest combines many decision trees
- **Deep Learning**: CNN/Transformer for pattern recognition
- **Risk Management**: Position sizing, stop losses, diversification

---

**Built**: October 31, 2025  
**Status**: ✅ Ready for Testing  
**Next**: Train a model and review results!

🤖 **Remember**: This is a sophisticated ML system. Always test thoroughly in paper mode before considering any real capital deployment.
