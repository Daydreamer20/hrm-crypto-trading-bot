#!/usr/bin/env python3
"""
Cryptocurrency Trading Adapter for HRM (Hierarchical Reasoning Model)

This module adapts the HRM model for cryptocurrency trading by:
1. Converting market data into sequences the model can understand
2. Creating trading-specific puzzle embeddings
3. Implementing trading decision logic
4. Providing data preprocessing for crypto markets
"""

import torch
import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional
import sys
import os

# Add the current directory to Python path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from utils.functions import load_model_class
from models.hrm.hrm_act_v1 import HierarchicalReasoningModel_ACTV1Config
from smart_money_concepts import SmartMoneyConcepts


class CryptoTradingVocabulary:
    """Vocabulary for encoding cryptocurrency trading data"""
    
    def __init__(self):
        # Special tokens
        self.PAD_TOKEN = 0
        self.START_TOKEN = 1
        self.END_TOKEN = 2
        self.UNKNOWN_TOKEN = 3
        
        # Price movement tokens (4-23)
        self.PRICE_TOKENS = {
            'price_up_strong': 4,    # >5% increase
            'price_up_med': 5,       # 2-5% increase  
            'price_up_weak': 6,      # 0.5-2% increase
            'price_up_tiny': 7,      # 0-0.5% increase
            'price_down_tiny': 8,    # 0-0.5% decrease
            'price_down_weak': 9,    # 0.5-2% decrease
            'price_down_med': 10,    # 2-5% decrease
            'price_down_strong': 11, # >5% decrease
        }
        
        # Volume tokens (24-31)
        self.VOLUME_TOKENS = {
            'volume_very_high': 12,  # >2 std above mean
            'volume_high': 13,       # 1-2 std above mean
            'volume_normal': 14,     # within 1 std
            'volume_low': 15,        # 1-2 std below mean
            'volume_very_low': 16,   # >2 std below mean
        }
        
        # Technical indicator tokens (32-63)
        self.INDICATOR_TOKENS = {
            'rsi_oversold': 17,      # RSI < 30
            'rsi_neutral': 18,       # 30 <= RSI <= 70
            'rsi_overbought': 19,    # RSI > 70
            'macd_bullish': 20,      # MACD > signal
            'macd_bearish': 21,      # MACD < signal
            'bb_upper': 22,          # Price near upper Bollinger Band
            'bb_middle': 23,         # Price near middle BB
            'bb_lower': 24,          # Price near lower BB
            # Smart Money Concepts tokens
            'smc_bullish_ob': 25,    # Bullish Order Block
            'smc_bearish_ob': 26,    # Bearish Order Block
            'smc_bullish_bos': 27,   # Bullish Break of Structure
            'smc_bearish_bos': 28,   # Bearish Break of Structure
            'smc_bullish_choch': 29, # Bullish Change of Character
            'smc_bearish_choch': 30, # Bearish Change of Character
            'smc_swing_high': 31,    # Swing High detected
            'smc_swing_low': 32,     # Swing Low detected
        }
        
        # Market condition tokens (64-95)
        self.MARKET_TOKENS = {
            'trend_strong_up': 33,   # Strong uptrend
            'trend_weak_up': 34,     # Weak uptrend
            'trend_sideways': 35,    # Sideways market
            'trend_weak_down': 36,   # Weak downtrend
            'trend_strong_down': 37, # Strong downtrend
            'volatility_high': 38,   # High volatility period
            'volatility_low': 39,    # Low volatility period
            'smc_trend_bullish': 40, # SMC Bullish trend
            'smc_trend_bearish': 41, # SMC Bearish trend
            'smc_trend_neutral': 42, # SMC Neutral trend
        }
        
        # Action tokens (96-127)
        self.ACTION_TOKENS = {
            'buy_strong': 43,        # Strong buy signal
            'buy_weak': 44,          # Weak buy signal
            'hold': 45,              # Hold position
            'sell_weak': 46,         # Weak sell signal
            'sell_strong': 47,       # Strong sell signal
            'stop_loss': 48,         # Stop loss trigger
            'take_profit': 49,       # Take profit trigger
        }
        
        self.vocab_size = 80  # Total vocabulary size (expanded for SMC)
        
    def encode_price_change(self, pct_change: float) -> int:
        """Encode price percentage change into token"""
        if pct_change > 5.0:
            return self.PRICE_TOKENS['price_up_strong']
        elif pct_change > 2.0:
            return self.PRICE_TOKENS['price_up_med']
        elif pct_change > 0.5:
            return self.PRICE_TOKENS['price_up_weak']
        elif pct_change > 0:
            return self.PRICE_TOKENS['price_up_tiny']
        elif pct_change > -0.5:
            return self.PRICE_TOKENS['price_down_tiny']
        elif pct_change > -2.0:
            return self.PRICE_TOKENS['price_down_weak']
        elif pct_change > -5.0:
            return self.PRICE_TOKENS['price_down_med']
        else:
            return self.PRICE_TOKENS['price_down_strong']
    
    def encode_volume(self, volume_zscore: float) -> int:
        """Encode volume z-score into token"""
        if volume_zscore > 2.0:
            return self.VOLUME_TOKENS['volume_very_high']
        elif volume_zscore > 1.0:
            return self.VOLUME_TOKENS['volume_high']
        elif volume_zscore > -1.0:
            return self.VOLUME_TOKENS['volume_normal']
        elif volume_zscore > -2.0:
            return self.VOLUME_TOKENS['volume_low']
        else:
            return self.VOLUME_TOKENS['volume_very_low']


class CryptoDataProcessor:
    """Process cryptocurrency market data for HRM training"""
    
    def __init__(self, vocab: CryptoTradingVocabulary):
        self.vocab = vocab
        self.smc = SmartMoneyConcepts(
            swing_length=6,
            lookback_period=25,
            volume_threshold=1.8,
            max_order_blocks=4
        )
        
    def calculate_technical_indicators(self, df: pd.DataFrame) -> pd.DataFrame:
        """Calculate technical indicators including Smart Money Concepts"""
        df = df.copy()
        
        # Traditional Technical Indicators
        # RSI calculation (epsilon avoids division-by-zero when no losses in window)
        delta = df['close'].diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
        rs = gain / loss.replace(0, np.nan)
        df['rsi'] = 100 - (100 / (1 + rs))
        df['rsi'] = df['rsi'].fillna(50.0)  # neutral when undefined
        
        # MACD calculation
        exp1 = df['close'].ewm(span=12).mean()
        exp2 = df['close'].ewm(span=26).mean()
        df['macd'] = exp1 - exp2
        df['macd_signal'] = df['macd'].ewm(span=9).mean()
        
        # Bollinger Bands
        df['bb_middle'] = df['close'].rolling(window=20).mean()
        bb_std = df['close'].rolling(window=20).std()
        df['bb_upper'] = df['bb_middle'] + (bb_std * 2)
        df['bb_lower'] = df['bb_middle'] - (bb_std * 2)
        
        # Volume z-score (guard against flat-volume windows)
        df['volume_mean'] = df['volume'].rolling(window=20).mean()
        df['volume_std'] = df['volume'].rolling(window=20).std()
        df['volume_zscore'] = (df['volume'] - df['volume_mean']) / df['volume_std'].replace(0, np.nan)
        df['volume_zscore'] = df['volume_zscore'].fillna(0.0)
        
        # Price change percentage
        df['price_change_pct'] = df['close'].pct_change() * 100
        
        # Smart Money Concepts Indicators
        print("Calculating Smart Money Concepts indicators...")
        try:
            # Reset SMC state for new analysis
            self.smc.reset_state()
            
            # Calculate all SMC indicators
            df = self.smc.calculate_all_indicators(df)
            print(f"✓ SMC indicators calculated successfully")
            
        except Exception as e:
            print(f"⚠️  Error calculating SMC indicators: {e}")
            # Add default SMC columns if calculation fails
            smc_columns = [
                'swing_high', 'swing_low', 'trend', 'bullish_ob', 'bearish_ob',
                'bullish_bos', 'bearish_bos', 'bullish_choch', 'bearish_choch',
                'market_structure_bullish', 'market_structure_bearish', 'market_structure_neutral'
            ]
            for col in smc_columns:
                if col not in df.columns:
                    df[col] = False if 'bullish' in col or 'bearish' in col or col == 'trend' else np.nan
        
        return df
    
    def create_trading_sequence(self, df: pd.DataFrame, seq_len: int = 64) -> List[Dict]:
        """Convert market data into trading sequences for HRM"""
        sequences = []
        
        for i in range(seq_len, len(df)):
            # Get sequence window
            window = df.iloc[i-seq_len:i]
            
            # Create input sequence
            input_tokens = []
            
            for _, row in window.iterrows():
                # Add price change token
                if not pd.isna(row['price_change_pct']):
                    input_tokens.append(self.vocab.encode_price_change(row['price_change_pct']))
                
                # Add volume token
                if not pd.isna(row['volume_zscore']):
                    input_tokens.append(self.vocab.encode_volume(row['volume_zscore']))
                
                # Add RSI token
                if not pd.isna(row['rsi']):
                    if row['rsi'] < 30:
                        input_tokens.append(self.vocab.INDICATOR_TOKENS['rsi_oversold'])
                    elif row['rsi'] > 70:
                        input_tokens.append(self.vocab.INDICATOR_TOKENS['rsi_overbought'])
                    else:
                        input_tokens.append(self.vocab.INDICATOR_TOKENS['rsi_neutral'])
                
                # Add MACD token
                if not pd.isna(row['macd']) and not pd.isna(row['macd_signal']):
                    if row['macd'] > row['macd_signal']:
                        input_tokens.append(self.vocab.INDICATOR_TOKENS['macd_bullish'])
                    else:
                        input_tokens.append(self.vocab.INDICATOR_TOKENS['macd_bearish'])
                
                # Add Smart Money Concepts tokens
                if hasattr(row, 'bullish_ob') and row['bullish_ob']:
                    input_tokens.append(self.vocab.INDICATOR_TOKENS['smc_bullish_ob'])
                
                if hasattr(row, 'bearish_ob') and row['bearish_ob']:
                    input_tokens.append(self.vocab.INDICATOR_TOKENS['smc_bearish_ob'])
                
                if hasattr(row, 'bullish_bos') and row['bullish_bos']:
                    input_tokens.append(self.vocab.INDICATOR_TOKENS['smc_bullish_bos'])
                
                if hasattr(row, 'bearish_bos') and row['bearish_bos']:
                    input_tokens.append(self.vocab.INDICATOR_TOKENS['smc_bearish_bos'])
                
                if hasattr(row, 'bullish_choch') and row['bullish_choch']:
                    input_tokens.append(self.vocab.INDICATOR_TOKENS['smc_bullish_choch'])
                
                if hasattr(row, 'bearish_choch') and row['bearish_choch']:
                    input_tokens.append(self.vocab.INDICATOR_TOKENS['smc_bearish_choch'])
                
                if hasattr(row, 'swing_high') and not pd.isna(row['swing_high']):
                    input_tokens.append(self.vocab.INDICATOR_TOKENS['smc_swing_high'])
                
                if hasattr(row, 'swing_low') and not pd.isna(row['swing_low']):
                    input_tokens.append(self.vocab.INDICATOR_TOKENS['smc_swing_low'])
                
                # Add SMC trend token
                if hasattr(row, 'trend'):
                    if row['trend'] == 'bullish':
                        input_tokens.append(self.vocab.MARKET_TOKENS['smc_trend_bullish'])
                    elif row['trend'] == 'bearish':
                        input_tokens.append(self.vocab.MARKET_TOKENS['smc_trend_bearish'])
                    else:
                        input_tokens.append(self.vocab.MARKET_TOKENS['smc_trend_neutral'])
            
            # Pad or truncate to fixed length
            if len(input_tokens) > seq_len:
                input_tokens = input_tokens[:seq_len]
            else:
                input_tokens.extend([self.vocab.PAD_TOKEN] * (seq_len - len(input_tokens)))
            
            # Create target (next period action)
            current_row = df.iloc[i]
            future_return = current_row['price_change_pct'] if not pd.isna(current_row['price_change_pct']) else 0
            
            # Simple trading logic for targets
            if future_return > 2.0:
                target_action = self.vocab.ACTION_TOKENS['buy_strong']
            elif future_return > 0.5:
                target_action = self.vocab.ACTION_TOKENS['buy_weak']
            elif future_return < -2.0:
                target_action = self.vocab.ACTION_TOKENS['sell_strong']
            elif future_return < -0.5:
                target_action = self.vocab.ACTION_TOKENS['sell_weak']
            else:
                target_action = self.vocab.ACTION_TOKENS['hold']
            
            # Create target sequence (simplified - just repeat the action)
            target_tokens = [target_action] * seq_len
            
            sequences.append({
                'inputs': torch.tensor(input_tokens, dtype=torch.long),
                'targets': torch.tensor(target_tokens, dtype=torch.long),
                'puzzle_identifiers': torch.tensor(0, dtype=torch.long),  # Single puzzle type for now
                'metadata': {
                    'timestamp': current_row.name,
                    'price': current_row['close'],
                    'future_return': future_return
                }
            })
        
        return sequences


class CryptoHRMTrader:
    """Main class for cryptocurrency trading using HRM"""
    
    def __init__(self, model_config: Optional[Dict] = None):
        self.vocab = CryptoTradingVocabulary()
        self.data_processor = CryptoDataProcessor(self.vocab)
        
        # Default model configuration for crypto trading
        if model_config is None:
            model_config = {
                'batch_size': 4,
                'seq_len': 64,
                'puzzle_emb_ndim': 128,
                'num_puzzle_identifiers': 5,  # Different market conditions
                'vocab_size': self.vocab.vocab_size,
                'H_cycles': 2,
                'L_cycles': 2,
                'H_layers': 3,
                'L_layers': 3,
                'hidden_size': 256,
                'expansion': 2.0,
                'num_heads': 8,
                'pos_encodings': 'rope',
                'halt_max_steps': 8,
                'halt_exploration_prob': 0.1,
                'forward_dtype': 'float32'
            }
        
        self.config = HierarchicalReasoningModel_ACTV1Config(**model_config)
        
        # Load model
        HRMClass = load_model_class("hrm.hrm_act_v1@HierarchicalReasoningModel_ACTV1")
        self.model = HRMClass(self.config.model_dump())
        
        print(f"Crypto HRM Trader initialized with {sum(p.numel() for p in self.model.parameters())} parameters")
    
    def prepare_training_data(self, market_data: pd.DataFrame) -> List[Dict]:
        """Prepare market data for training"""
        # Calculate technical indicators
        processed_data = self.data_processor.calculate_technical_indicators(market_data)
        
        # Create trading sequences
        sequences = self.data_processor.create_trading_sequence(
            processed_data, 
            seq_len=self.config.seq_len
        )
        
        return sequences
    
    def train_step(self, batch_data: List[Dict], optimizer: torch.optim.Optimizer) -> float:
        """Single training step"""
        if len(batch_data) < self.config.batch_size:
            return 0.0
        
        # Prepare batch
        batch = {
            'inputs': torch.stack([item['inputs'] for item in batch_data]),
            'targets': torch.stack([item['targets'] for item in batch_data]),
            'puzzle_identifiers': torch.stack([item['puzzle_identifiers'] for item in batch_data])
        }
        
        # Forward pass
        optimizer.zero_grad()
        
        # Initialize carry
        carry = self.model.initial_carry(batch)
        
        # Forward through model
        new_carry, outputs = self.model(carry, batch)
        
        # Calculate loss
        if isinstance(outputs, dict) and 'logits' in outputs:
            logits = outputs['logits']
            targets = batch['targets']
            loss = torch.nn.functional.cross_entropy(
                logits.reshape(-1, logits.size(-1)),
                targets.reshape(-1),
                ignore_index=self.vocab.PAD_TOKEN
            )
        else:
            loss = torch.tensor(0.0, requires_grad=True)
        
        # Backward pass with gradient clipping to stabilise training on
        # volatile sequences (crypto price shocks produce huge gradients).
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
        optimizer.step()

        return loss.item()
    
    def predict_action(self, market_sequence: torch.Tensor) -> int:
        """Predict trading action for a market sequence."""
        token, _ = self.predict_action_with_confidence(market_sequence)
        return token

    def predict_action_with_confidence(
        self, market_sequence: torch.Tensor
    ) -> Tuple[int, float]:
        """Return (action_token, confidence) where confidence is the softmax
        probability mass on the argmax action. This replaces the hard-coded
        0.75 placeholder previously used by the FastAPI /predict endpoint.
        """
        self.model.eval()

        with torch.no_grad():
            batch = {
                'inputs': market_sequence.unsqueeze(0),
                'targets': torch.zeros_like(market_sequence).unsqueeze(0),
                'puzzle_identifiers': torch.tensor([0]),
            }
            carry = self.model.initial_carry(batch)
            new_carry, outputs = self.model(carry, batch)

            if isinstance(outputs, dict) and 'logits' in outputs:
                logits = outputs['logits'][0, -1]  # [vocab_size]
                # Restrict argmax to valid action tokens so the model cannot
                # "predict" a price/volume token as an action.
                action_token_ids = list(self.vocab.ACTION_TOKENS.values())
                action_logits = logits[action_token_ids]
                probs = torch.softmax(action_logits, dim=-1)
                idx = int(torch.argmax(probs).item())
                return action_token_ids[idx], float(probs[idx].item())

        return self.vocab.ACTION_TOKENS['hold'], 0.0
    
    def decode_action(self, action_token: int) -> str:
        """Decode action token to human-readable action"""
        for action_name, token_id in self.vocab.ACTION_TOKENS.items():
            if token_id == action_token:
                return action_name
        return 'unknown'


def create_sample_crypto_data(num_days: int = 1000) -> pd.DataFrame:
    """Create sample cryptocurrency data for testing"""
    np.random.seed(42)
    
    # Generate synthetic price data with realistic patterns
    dates = pd.date_range(start='2023-01-01', periods=num_days, freq='D')
    
    # Random walk with trend and volatility clustering
    returns = np.random.normal(0.001, 0.02, num_days)  # Daily returns
    returns[100:200] += 0.005  # Bull market period
    returns[500:600] -= 0.003  # Bear market period
    
    # Add volatility clustering
    volatility = np.abs(returns)
    for i in range(1, len(volatility)):
        volatility[i] = 0.7 * volatility[i-1] + 0.3 * volatility[i]
    
    returns = returns * (1 + volatility)
    
    # Generate prices
    prices = 100 * np.exp(np.cumsum(returns))
    
    # Generate volume (correlated with volatility)
    base_volume = 1000000
    volume = base_volume * (1 + volatility * 5) * np.random.lognormal(0, 0.3, num_days)
    
    # Create OHLC data
    df = pd.DataFrame({
        'timestamp': dates,
        'open': prices * np.random.uniform(0.995, 1.005, num_days),
        'high': prices * np.random.uniform(1.0, 1.02, num_days),
        'low': prices * np.random.uniform(0.98, 1.0, num_days),
        'close': prices,
        'volume': volume
    })
    
    df.set_index('timestamp', inplace=True)
    return df


if __name__ == "__main__":
    print("🚀 Cryptocurrency Trading Adapter for HRM")
    print("=" * 50)
    
    # Create sample data
    print("Creating sample cryptocurrency data...")
    crypto_data = create_sample_crypto_data(500)
    print(f"✓ Created {len(crypto_data)} days of sample data")
    
    # Initialize trader
    print("\nInitializing Crypto HRM Trader...")
    trader = CryptoHRMTrader()
    
    # Prepare training data
    print("Preparing training data...")
    training_sequences = trader.prepare_training_data(crypto_data)
    print(f"✓ Created {len(training_sequences)} training sequences")
    
    # Show sample sequence
    if training_sequences:
        sample = training_sequences[0]
        print(f"\nSample sequence:")
        print(f"  Input tokens: {sample['inputs'][:10]}...")
        print(f"  Target action: {trader.decode_action(sample['targets'][0].item())}")
        print(f"  Future return: {sample['metadata']['future_return']:.2f}%")
    
    print("\n🎯 Crypto HRM Trader is ready!")
    print("Next steps:")
    print("1. Load real cryptocurrency data (e.g., from Binance API)")
    print("2. Train the model using trader.train_step()")
    print("3. Use trader.predict_action() for live trading")
    print("4. Implement risk management and position sizing")