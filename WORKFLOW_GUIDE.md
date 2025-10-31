# 🔄 Modular Workflow Guide

## Architecture: Separate Train, Test, Deploy

The system is now **fully modular**. You can:
1. **Train once** → Save model
2. **Load and test** → No retraining needed
3. **Load and deploy** → Use saved model for live trading

This prevents wasting hours on retraining when you just want to test or deploy.

---

## 📊 **Workflow 1: Train → Save → Test Later**

### **Step 1: Train Model (Takes 5-30 minutes)**

```bash
cd /home/ubuntu/ai_ml_trader

# Train Random Forest
python3 hybrid_seq_ai_trader.py \
    --csv data/btc_5m.csv \
    --model rf \
    --train

# Train XGBoost
python3 hybrid_seq_ai_trader.py \
    --csv data/btc_5m.csv \
    --model xgb \
    --train

# Train CNN (takes longer)
python3 hybrid_seq_ai_trader.py \
    --csv data/btc_5m.csv \
    --model cnn \
    --train \
    --epochs 30
```

**Output**:
```
✅ Saved model to models/rf_model_20251031_055230.pkl
✅ Saved metadata to models/rf_model_20251031_055230_metadata.json
✅ Saved scaler to models/rf_scaler_20251031_055230.pkl

🎯 MODEL SAVED: models/rf_model_20251031_055230.pkl
   To use this model later, run:
   python3 hybrid_seq_ai_trader.py --load_model models/rf_model_20251031_055230.pkl --forward_test_days 10
```

### **Step 2: List Available Models**

```bash
python3 hybrid_seq_ai_trader.py --list_models
```

**Output**:
```
📚 Available Trained Models:
================================================================================

1. RF - 20251031_055230
   Path: models/rf_model_20251031_055230.pkl
   Sharpe: 1.87
   Return: 12.35%
   Task: binary

   To use: --load_model models/rf_model_20251031_055230.pkl

2. XGB - 20251031_042156
   Path: models/xgb_model_20251031_042156.pkl
   Sharpe: 2.14
   Return: 15.42%
   Task: binary

   To use: --load_model models/xgb_model_20251031_042156.pkl
```

### **Step 3: Forward Test (Using Saved Model)**

```bash
# Test on next 10 days - NO RETRAINING!
python3 hybrid_seq_ai_trader.py \
    --load_model models/rf_model_20251031_055230.pkl \
    --csv data/btc_5m.csv \
    --forward_test_days 10
```

**What happens**:
- ✅ Loads saved model (instant)
- ✅ Loads metadata (window_size, horizon, etc.)
- ✅ Runs forward test on next 10 days
- ✅ Shows results
- ❌ NO training - saves hours!

### **Step 4: Paper Trade (Using Saved Model)**

```bash
# Paper trade for 1440 bars (5 days) - NO RETRAINING!
python3 hybrid_seq_ai_trader.py \
    --load_model models/rf_model_20251031_055230.pkl \
    --csv data/btc_5m.csv \
    --paper_trade \
    --paper_trade_bars 1440
```

---

## 🎯 **Workflow 2: Train → Immediate Test**

If you want to train AND test in one go:

```bash
# Train and forward test together
python3 hybrid_seq_ai_trader.py \
    --csv data/btc_5m.csv \
    --model rf \
    --train \
    --forward_test_days 10
```

This will:
1. Train the model
2. Save it
3. Immediately forward test
4. You can still load it later for more testing

---

## 🔄 **Workflow 3: Production Cycle (100 Days Later)**

### **Scenario**: You trained a model 100 days ago. Results are good. Now you want to:
1. Retrain with fresh data
2. Test on latest period
3. Deploy if results are still good

```bash
# Day 1: Train model
python3 hybrid_seq_ai_trader.py \
    --csv data/btc_5m.csv \
    --model xgb \
    --train

# Model saved: models/xgb_model_20251031_120000.pkl

# Day 30: Forward test on new data
python3 hybrid_seq_ai_trader.py \
    --load_model models/xgb_model_20251031_120000.pkl \
    --csv data/btc_5m.csv \
    --forward_test_days 10

# Results good? Paper trade
python3 hybrid_seq_ai_trader.py \
    --load_model models/xgb_model_20251031_120000.pkl \
    --csv data/btc_5m.csv \
    --paper_trade \
    --paper_trade_bars 2880

# Day 100: Download fresh data and retrain
python3 hybrid_seq_ai_trader.py \
    --download_data \
    --symbol BTC/USDT \
    --days 180 \
    --csv data/btc_5m_fresh.csv

python3 hybrid_seq_ai_trader.py \
    --csv data/btc_5m_fresh.csv \
    --model xgb \
    --train

# Compare old vs new model
python3 hybrid_seq_ai_trader.py --list_models
```

---

## 💡 **Workflow 4: Compare Multiple Models**

Train different models and compare:

```bash
# Train all models
python3 hybrid_seq_ai_trader.py --csv data/btc_5m.csv --model rf --train
python3 hybrid_seq_ai_trader.py --csv data/btc_5m.csv --model xgb --train
python3 hybrid_seq_ai_trader.py --csv data/btc_5m.csv --model cnn --train --epochs 30

# List and compare
python3 hybrid_seq_ai_trader.py --list_models

# Test best one on forward period
python3 hybrid_seq_ai_trader.py \
    --load_model models/xgb_model_20251031_120000.pkl \
    --csv data/btc_5m.csv \
    --forward_test_days 10
```

---

## 🚨 **Workflow 5: Crash Recovery**

### **Problem**: Training takes 2 hours. You start forward test. Program crashes. Do you lose everything?

**Answer**: NO! Models are saved after training.

```bash
# Training runs for 2 hours...
python3 hybrid_seq_ai_trader.py --csv data/btc_5m.csv --model transformer --train --epochs 50

# ✅ Model saved: models/transformer_model_20251031_140000.pkl

# Start forward test
python3 hybrid_seq_ai_trader.py \
    --load_model models/transformer_model_20251031_140000.pkl \
    --csv data/btc_5m.csv \
    --forward_test_days 10

# 💥 CRASH! (power outage, Ctrl+C, whatever)

# No problem - just reload and continue
python3 hybrid_seq_ai_trader.py \
    --load_model models/transformer_model_20251031_140000.pkl \
    --csv data/btc_5m.csv \
    --forward_test_days 10

# ✅ Works! No retraining needed!
```

---

## 📁 **What Gets Saved**

After training, you get:

```
models/
├── rf_model_20251031_055230.pkl              # Model weights
├── rf_model_20251031_055230_metadata.json    # Training parameters
├── rf_scaler_20251031_055230.pkl             # Feature scaler
├── rf_results_20251031_055230.json           # Training results
├── rf_equity_fold1_20251031_055230.csv       # Equity curves
├── rf_equity_fold2_20251031_055230.csv
├── rf_equity_fold3_20251031_055230.csv
├── rf_trades_fold1_20251031_055230.csv       # Trade logs
├── rf_trades_fold2_20251031_055230.csv
└── rf_trades_fold3_20251031_055230.csv
```

**Key files**:
- `.pkl` → The trained model (load this to use it)
- `_metadata.json` → Parameters (window_size, horizon, etc.)
- `_scaler.pkl` → Feature normalization (auto-loaded with model)

---

## 🎯 **Best Practices**

### **1. Separate Training from Testing**

```bash
# ❌ BAD: Train every time you want to test
python3 hybrid_seq_ai_trader.py --csv data/btc_5m.csv --model xgb --train --forward_test_days 10
python3 hybrid_seq_ai_trader.py --csv data/btc_5m.csv --model xgb --train --paper_trade

# ✅ GOOD: Train once, test many times
python3 hybrid_seq_ai_trader.py --csv data/btc_5m.csv --model xgb --train
python3 hybrid_seq_ai_trader.py --load_model models/xgb_model_*.pkl --csv data/btc_5m.csv --forward_test_days 10
python3 hybrid_seq_ai_trader.py --load_model models/xgb_model_*.pkl --csv data/btc_5m.csv --forward_test_days 30
python3 hybrid_seq_ai_trader.py --load_model models/xgb_model_*.pkl --csv data/btc_5m.csv --paper_trade
```

### **2. Version Your Models**

Models are automatically timestamped. Keep track of what worked:

```bash
# Good model? Rename it
mv models/xgb_model_20251031_055230.pkl models/xgb_model_best_v1.pkl
mv models/xgb_model_20251031_055230_metadata.json models/xgb_model_best_v1_metadata.json
mv models/xgb_scaler_20251031_055230.pkl models/xgb_scaler_best_v1.pkl
```

### **3. Retrain Periodically**

Models degrade over time. Retrain monthly:

```bash
# Set up monthly cron job
0 0 1 * * cd /home/ubuntu/ai_ml_trader && python3 hybrid_seq_ai_trader.py --csv data/btc_5m.csv --model xgb --train
```

### **4. Test Before Deploy**

```bash
# Never go live without testing!
python3 hybrid_seq_ai_trader.py --load_model models/xgb_model.pkl --csv data/btc_5m.csv --forward_test_days 10
# Check Sharpe > 1.5? Good!

python3 hybrid_seq_ai_trader.py --load_model models/xgb_model.pkl --csv data/btc_5m.csv --paper_trade --paper_trade_bars 2880
# Still good after 10 days? Deploy!
```

---

## 🔍 **Troubleshooting**

### **"Model file not found"**

```bash
# List available models
python3 hybrid_seq_ai_trader.py --list_models

# Use exact path from list
python3 hybrid_seq_ai_trader.py --load_model models/rf_model_20251031_055230.pkl --csv data/btc_5m.csv --forward_test_days 10
```

### **"Metadata file not found"**

The system auto-detects metadata. If it's missing, you'll need to specify parameters:

```bash
python3 hybrid_seq_ai_trader.py \
    --load_model models/rf_model.pkl \
    --csv data/btc_5m.csv \
    --window_size 128 \
    --horizon 5 \
    --threshold 0.001 \
    --forward_test_days 10
```

### **"Need to retrain after 100 days?"**

Check model performance degradation:

```bash
# Forward test on recent period
python3 hybrid_seq_ai_trader.py \
    --load_model models/old_model.pkl \
    --csv data/btc_5m_latest.csv \
    --forward_test_days 30

# If Sharpe < 1.0 or negative returns → Retrain!
python3 hybrid_seq_ai_trader.py \
    --csv data/btc_5m_latest.csv \
    --model xgb \
    --train
```

---

## 📊 **Summary: New vs Old Workflow**

### **❌ OLD (Monolithic)**
```bash
# Every test requires full retraining (hours wasted!)
python3 hybrid_seq_ai_trader.py --train --forward_test_days 10
python3 hybrid_seq_ai_trader.py --train --paper_trade  # Retrain again!
```

### **✅ NEW (Modular)**
```bash
# Train once
python3 hybrid_seq_ai_trader.py --train
# ✅ Model saved

# Test anytime (no retraining!)
python3 hybrid_seq_ai_trader.py --load_model <path> --forward_test_days 10
python3 hybrid_seq_ai_trader.py --load_model <path> --forward_test_days 30
python3 hybrid_seq_ai_trader.py --load_model <path> --paper_trade

# Crash? Just reload and continue!
python3 hybrid_seq_ai_trader.py --load_model <path> --paper_trade
```

---

## 🚀 **Quick Reference**

| Task | Command |
|------|---------|
| **List models** | `--list_models` |
| **Train new model** | `--csv <data> --model rf --train` |
| **Load model** | `--load_model <path>` |
| **Forward test** | `--load_model <path> --csv <data> --forward_test_days 10` |
| **Paper trade** | `--load_model <path> --csv <data> --paper_trade` |
| **Train + test** | `--csv <data> --model rf --train --forward_test_days 10` |

---

**You now have a fully modular ML trading system!** Train once, test many times, deploy when ready. No more wasting hours on unnecessary retraining! 🎉

