#!/usr/bin/env python3
"""
Training script for cryptocurrency trading using HRM
"""

import torch
import numpy as np
import pandas as pd
import sys
import os
from typing import List, Dict
import matplotlib.pyplot as plt
from datetime import datetime

# Add the current directory to Python path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from crypto_trading_adapter import CryptoHRMTrader, create_sample_crypto_data
# Uncomment the line below to enable W&B logging
# from wandb_integration import CryptoHRMWandbLogger


def train_crypto_hrm(
    trader: CryptoHRMTrader,
    training_data: List[Dict],
    num_epochs: int = 50,
    learning_rate: float = 1e-4,
    batch_size: int = 4
):
    """Train the HRM model for cryptocurrency trading"""
    
    print(f"🚀 Starting crypto trading training...")
    print(f"Training samples: {len(training_data)}")
    print(f"Epochs: {num_epochs}")
    print(f"Batch size: {batch_size}")
    print(f"Learning rate: {learning_rate}")
    
    # Setup optimizer
    optimizer = torch.optim.AdamW(trader.model.parameters(), lr=learning_rate, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=num_epochs)
    
    # Training loop
    trader.model.train()
    losses = []
    
    for epoch in range(num_epochs):
        epoch_losses = []
        num_batches = 0
        
        # Shuffle training data
        np.random.shuffle(training_data)
        
        # Process in batches
        for i in range(0, len(training_data), batch_size):
            batch_data = training_data[i:i+batch_size]
            
            if len(batch_data) == batch_size:  # Only use complete batches
                loss = trader.train_step(batch_data, optimizer)
                epoch_losses.append(loss)
                num_batches += 1
        
        # Calculate average loss
        avg_loss = np.mean(epoch_losses) if epoch_losses else 0.0
        losses.append(avg_loss)
        
        # Update learning rate
        scheduler.step()
        
        # Print progress
        if (epoch + 1) % 10 == 0 or epoch == 0:
            print(f"Epoch {epoch+1:3d}/{num_epochs} | Loss: {avg_loss:.4f} | LR: {scheduler.get_last_lr()[0]:.6f}")
    
    print("✅ Training completed!")
    return losses


def evaluate_trading_performance(
    trader: CryptoHRMTrader,
    test_data: List[Dict],
    initial_balance: float = 10000.0
):
    """Evaluate trading performance on test data"""
    
    print(f"\n📊 Evaluating trading performance...")
    
    balance = initial_balance
    position = 0.0  # Current position size
    trades = []
    portfolio_values = []
    
    trader.model.eval()
    
    for i, sample in enumerate(test_data):
        # Get model prediction
        action_token = trader.predict_action(sample['inputs'])
        action = trader.decode_action(action_token)
        
        # Get market data
        current_price = sample['metadata']['price']
        future_return = sample['metadata']['future_return']
        
        # Execute trading logic
        trade_size = balance * 0.1  # Risk 10% per trade
        
        if action in ['buy_strong', 'buy_weak'] and position <= 0:
            # Buy signal
            shares_to_buy = trade_size / current_price
            position += shares_to_buy
            balance -= trade_size
            trades.append({
                'timestamp': sample['metadata']['timestamp'],
                'action': 'BUY',
                'price': current_price,
                'size': shares_to_buy,
                'balance': balance
            })
        
        elif action in ['sell_strong', 'sell_weak'] and position > 0:
            # Sell signal
            sell_value = position * current_price
            balance += sell_value
            trades.append({
                'timestamp': sample['metadata']['timestamp'],
                'action': 'SELL',
                'price': current_price,
                'size': position,
                'balance': balance
            })
            position = 0
        
        # Calculate portfolio value
        portfolio_value = balance + (position * current_price)
        portfolio_values.append(portfolio_value)
    
    # Final portfolio value
    final_value = portfolio_values[-1] if portfolio_values else initial_balance
    total_return = (final_value - initial_balance) / initial_balance * 100
    
    print(f"Initial Balance: ${initial_balance:,.2f}")
    print(f"Final Portfolio Value: ${final_value:,.2f}")
    print(f"Total Return: {total_return:.2f}%")
    print(f"Number of Trades: {len(trades)}")
    
    # Calculate some basic metrics
    if len(portfolio_values) > 1:
        returns = np.diff(portfolio_values) / portfolio_values[:-1]
        sharpe_ratio = np.mean(returns) / np.std(returns) * np.sqrt(252) if np.std(returns) > 0 else 0
        max_drawdown = np.max(np.maximum.accumulate(portfolio_values) - portfolio_values) / np.max(portfolio_values) * 100
        
        print(f"Sharpe Ratio: {sharpe_ratio:.2f}")
        print(f"Max Drawdown: {max_drawdown:.2f}%")
    
    return {
        'final_value': final_value,
        'total_return': total_return,
        'trades': trades,
        'portfolio_values': portfolio_values
    }


def plot_training_results(losses: List[float], portfolio_values: List[float]):
    """Plot training loss and portfolio performance"""
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))
    
    # Plot training loss
    ax1.plot(losses)
    ax1.set_title('Training Loss')
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Loss')
    ax1.grid(True)
    
    # Plot portfolio value
    ax2.plot(portfolio_values)
    ax2.set_title('Portfolio Value Over Time')
    ax2.set_xlabel('Time Steps')
    ax2.set_ylabel('Portfolio Value ($)')
    ax2.grid(True)
    
    plt.tight_layout()
    plt.savefig('HRM/crypto_training_results.png', dpi=150, bbox_inches='tight')
    print("📈 Results saved to crypto_training_results.png")


def main():
    """Main training and evaluation pipeline"""
    
    print("🔥 HRM Cryptocurrency Trading Training")
    print("=" * 50)
    
    # Create sample cryptocurrency data
    print("📊 Generating sample cryptocurrency data...")
    crypto_data = create_sample_crypto_data(800)  # 800 days of data
    print(f"✓ Generated {len(crypto_data)} days of market data")
    
    # Initialize trader with smaller config for CPU training
    print("\n🤖 Initializing HRM Crypto Trader...")
    config = {
        'batch_size': 2,  # Small batch for CPU
        'seq_len': 32,    # Shorter sequences for faster training
        'puzzle_emb_ndim': 64,
        'num_puzzle_identifiers': 3,
        'vocab_size': 64,
        'H_cycles': 1,    # Reduced for CPU
        'L_cycles': 1,    # Reduced for CPU
        'H_layers': 2,
        'L_layers': 2,
        'hidden_size': 128,  # Smaller for CPU
        'expansion': 2.0,
        'num_heads': 4,   # Fewer heads for CPU
        'pos_encodings': 'rope',
        'halt_max_steps': 4,
        'halt_exploration_prob': 0.1,
        'forward_dtype': 'float32'
    }
    
    trader = CryptoHRMTrader(config)
    
    # Prepare training data
    print("\n📈 Preparing training sequences...")
    all_sequences = trader.prepare_training_data(crypto_data)
    print(f"✓ Created {len(all_sequences)} training sequences")
    
    # Split data
    split_idx = int(0.8 * len(all_sequences))
    train_sequences = all_sequences[:split_idx]
    test_sequences = all_sequences[split_idx:]
    
    print(f"Training sequences: {len(train_sequences)}")
    print(f"Test sequences: {len(test_sequences)}")
    
    # Train the model
    print("\n🎯 Training HRM for cryptocurrency trading...")
    losses = train_crypto_hrm(
        trader=trader,
        training_data=train_sequences,
        num_epochs=30,  # Reduced for CPU training
        learning_rate=5e-4,
        batch_size=config['batch_size']
    )
    
    # Evaluate performance
    print("\n📊 Evaluating trading performance...")
    results = evaluate_trading_performance(trader, test_sequences)
    
    # Plot results
    try:
        plot_training_results(losses, results['portfolio_values'])
    except Exception as e:
        print(f"Could not create plots: {e}")
    
    # Save model
    model_path = 'HRM/crypto_hrm_model.pth'
    torch.save({
        'model_state_dict': trader.model.state_dict(),
        'config': trader.config.model_dump(),
        'vocab': trader.vocab.__dict__,
        'final_performance': results
    }, model_path)
    print(f"💾 Model saved to {model_path}")
    
    print("\n🎉 Crypto HRM training completed!")
    print("\nNext steps:")
    print("1. Connect to real crypto exchange APIs (Binance, Coinbase)")
    print("2. Implement live trading with risk management")
    print("3. Add more sophisticated features (order book, sentiment)")
    print("4. Backtest on historical data")
    print("5. Deploy for paper trading first!")


if __name__ == "__main__":
    main()