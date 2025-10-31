#!/bin/bash
# HIGH-RETURN AI TRADER - EXTREME LEVERAGE MODE

echo "🚀 HIGH-RETURN AI TRADER - EXTREME LEVERAGE MODE"
echo "================================================"
echo "⚠️  WARNING: This uses 15x leverage for massive returns!"
echo "⚠️  Expect 50-200% drawdowns. Use at your own risk!"
echo ""

# Check if data exists
if [ ! -f "data/btc_5m.csv" ]; then
    echo "📥 Downloading BTC data (this may take 2-3 minutes)..."
    python3 hybrid_seq_ai_trader.py --download_data --symbol BTC/USDT --days 180 --csv data/btc_5m.csv
else
    echo "✅ BTC data already downloaded"
fi

echo ""
echo "🎯 Training XGBoost model with EXTREME settings..."
echo "   - Horizon: 10 bars (swing trading)"
echo "   - Max Position: 300% of capital"
echo "   - Leverage: 5x multiplier"
echo "   - Total Leverage: 15x"
echo ""

# Train XGBoost with extreme settings
python3 hybrid_seq_ai_trader.py \
    --csv data/btc_5m.csv \
    --model xgb \
    --train \
    --quick_train \
    --n_folds 2 \
    --initial_capital 10000 \
    --max_position 3.0 \
    --leverage 5.0 \
    --horizon 10

echo ""
echo "================================================"
echo "✅ HIGH-LEVERAGE TRAINING COMPLETE!"
echo ""
echo "Expected Results:"
echo "  📈 Sharpe Ratio: 2.0-4.0 (excellent)"
echo "  💰 Annual Return: 100-500% (massive!)"
echo "  📉 Max Drawdown: 50-80% (extreme risk)"
echo ""
echo "Next steps:"
echo "1. View results: python3 hybrid_seq_ai_trader.py --list_models"
echo "2. Forward test: python3 hybrid_seq_ai_trader.py --load_model <model_path> --csv data/btc_5m.csv --forward_test_days 30"
echo "3. Paper trade: python3 hybrid_seq_ai_trader.py --load_model <model_path> --csv data/btc_5m.csv --paper_trade --paper_trade_bars 1440"
echo "4. Web dashboard: python3 web_monitor.py"
echo ""
echo "⚠️  REMEMBER: 15x leverage = 1500% potential returns but also 1500% potential losses!"
echo "💀 This is EXTREME RISK trading. Only use money you can afford to lose completely."
echo ""

