#!/usr/bin/env python3
"""
Web Interface for AI ML Trader Monitoring
Real-time dashboard for training progress, backtest results, and live trading
"""

import os
import sys
import json
import glob
from pathlib import Path
from datetime import datetime
from flask import Flask, render_template, jsonify, send_file
import pandas as pd
import numpy as np

app = Flask(__name__, template_folder='web/templates', static_folder='web/static')

# Directories
MODELS_DIR = 'models'
LOGS_DIR = 'logs'
RESULTS_DIR = 'results'
DATA_DIR = 'data'


@app.route('/')
def index():
    """Main dashboard"""
    return render_template('dashboard.html')


@app.route('/api/models')
def get_models():
    """Get list of trained models"""
    models = []
    
    if Path(MODELS_DIR).exists():
        for model_file in Path(MODELS_DIR).glob('*.pkl'):
            stats = model_file.stat()
            models.append({
                'name': model_file.name,
                'size': stats.st_size,
                'modified': datetime.fromtimestamp(stats.st_mtime).isoformat()
            })
    
    return jsonify({'models': models})


@app.route('/api/results')
def get_results():
    """Get latest training results"""
    results = []
    
    if Path(MODELS_DIR).exists():
        for result_file in sorted(Path(MODELS_DIR).glob('*_results_*.json'), reverse=True)[:10]:
            try:
                with open(result_file, 'r') as f:
                    data = json.load(f)
                    results.append(data)
            except Exception as e:
                print(f"Error loading {result_file}: {e}")
    
    return jsonify({'results': results})


@app.route('/api/equity_curve/<model_name>')
def get_equity_curve(model_name):
    """Get equity curve for a model"""
    equity_files = list(Path(MODELS_DIR).glob(f'*{model_name}*_equity_*.csv'))
    
    if not equity_files:
        return jsonify({'error': 'No equity curve found'}), 404
    
    # Load all folds
    folds_data = []
    for equity_file in sorted(equity_files):
        df = pd.read_csv(equity_file)
        fold_num = str(equity_file).split('fold')[-1].split('_')[0]
        folds_data.append({
            'fold': int(fold_num) if fold_num.isdigit() else 0,
            'equity': df['equity'].tolist()
        })
    
    return jsonify({'equity_curves': folds_data})


@app.route('/api/trades/<model_name>')
def get_trades(model_name):
    """Get trade history for a model"""
    trade_files = list(Path(MODELS_DIR).glob(f'*{model_name}*_trades_*.csv'))
    
    if not trade_files:
        return jsonify({'error': 'No trades found'}), 404
    
    # Load most recent
    latest_file = sorted(trade_files, reverse=True)[0]
    df = pd.read_csv(latest_file)
    
    trades = df.to_dict('records')
    
    return jsonify({'trades': trades})


@app.route('/api/data_stats')
def get_data_stats():
    """Get statistics about available data"""
    stats = []
    
    if Path(DATA_DIR).exists():
        for data_file in Path(DATA_DIR).glob('*.csv'):
            try:
                df = pd.read_csv(data_file, nrows=1)
                row_count = sum(1 for _ in open(data_file)) - 1
                
                stats.append({
                    'filename': data_file.name,
                    'rows': row_count,
                    'columns': list(df.columns),
                    'size_mb': data_file.stat().st_size / (1024 * 1024)
                })
            except Exception as e:
                print(f"Error reading {data_file}: {e}")
    
    return jsonify({'data_files': stats})


@app.route('/api/training_status')
def get_training_status():
    """Get current training status (check for lock files or logs)"""
    # Check if training is running by looking for recent log updates
    status = {
        'is_training': False,
        'last_activity': None,
        'current_epoch': None
    }
    
    # This is a simple implementation - enhance as needed
    return jsonify(status)


if __name__ == '__main__':
    print("🚀 Starting AI ML Trader Web Monitor...")
    print("📊 Dashboard available at: http://localhost:5001")
    
    app.run(host='0.0.0.0', port=5001, debug=False)

