#!/bin/bash
# Quick Start Script for AI/ML Trader

echo "🤖 AI/ML TRADER - QUICK START"
echo "=============================="
echo ""

# Check if data exists
if [ ! -f "data/btc_5m.csv" ]; then
    echo "📥 Downloading BTC data (this may take 2-3 minutes)..."
    python3 hybrid_seq_ai_trader.py --download_data --symbol BTC/USDT --days 180 --csv data/btc_5m.csv
else
    echo "✅ BTC data already downloaded"
fi

echo ""
echo "🎯 Training Random Forest model (fastest option)..."
echo ""

# Train Random Forest model
python3 hybrid_seq_ai_trader.py \
    --csv data/btc_5m.csv \
    --model rf \
    --train \
    --window_size 128 \
    --horizon 5 \
    --n_folds 3 \
    --initial_capital 10000 \
    --max_position 0.5

echo ""
echo "=============================="
echo "✅ Training Complete!"
echo ""
echo "Next steps:"
echo "1. View results in models/ directory"
echo "2. Run forward test: python3 hybrid_seq_ai_trader.py --csv data/btc_5m.csv --model rf --forward_test_days 10"
echo "3. Start web dashboard: python3 web_monitor.py"
echo ""

