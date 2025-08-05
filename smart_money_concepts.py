#!/usr/bin/env python3
"""
Smart Money Concepts Indicator - Python Implementation
Converted from Pinescript for HRM cryptocurrency trading

This module implements the Smart Money Concepts indicator including:
- Market Structure Detection (BOS/CHoCH)
- Order Blocks Detection
- Swing Highs/Lows
- Volume Analysis
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Tuple, Optional
# import talib  # Optional - not required for core functionality


class SmartMoneyConcepts:
    """Smart Money Concepts indicator implementation"""
    
    def __init__(self, 
                 swing_length: int = 6,
                 lookback_period: int = 25,
                 volume_threshold: float = 1.8,
                 max_order_blocks: int = 4):
        
        self.swing_length = swing_length
        self.lookback_period = lookback_period
        self.volume_threshold = volume_threshold
        self.max_order_blocks = max_order_blocks
        
        # State variables
        self.last_high = None
        self.last_low = None
        self.last_high_bar = None
        self.last_low_bar = None
        self.trend_bullish = False
        self.trend_defined = False
        
        # Swing tracking
        self.sh1 = None  # Most recent swing high
        self.sh2 = None  # Previous swing high
        self.sl1 = None  # Most recent swing low
        self.sl2 = None  # Previous swing low
        
        # Order blocks storage
        self.bullish_obs = []
        self.bearish_obs = []
    
    def detect_swing_points(self, df: pd.DataFrame) -> pd.DataFrame:
        """Detect swing highs and lows"""
        df = df.copy()
        
        # Calculate pivot highs and lows
        df['swing_high'] = np.nan
        df['swing_low'] = np.nan
        
        for i in range(self.swing_length, len(df) - self.swing_length):
            # Check for swing high
            high_window = df['high'].iloc[i-self.swing_length:i+self.swing_length+1]
            if df['high'].iloc[i] == high_window.max():
                df.loc[df.index[i], 'swing_high'] = df['high'].iloc[i]
            
            # Check for swing low
            low_window = df['low'].iloc[i-self.swing_length:i+self.swing_length+1]
            if df['low'].iloc[i] == low_window.min():
                df.loc[df.index[i], 'swing_low'] = df['low'].iloc[i]
        
        return df
    
    def update_swing_sequence(self, swing_high: float, swing_low: float):
        """Update swing high/low sequence for trend determination"""
        
        if not pd.isna(swing_high):
            if self.sh1 is not None:
                self.sh2 = self.sh1
            self.sh1 = swing_high
            self.last_high = swing_high
        
        if not pd.isna(swing_low):
            if self.sl1 is not None:
                self.sl2 = self.sl1
            self.sl1 = swing_low
            self.last_low = swing_low
    
    def determine_trend(self) -> str:
        """Determine market trend based on swing sequence"""
        
        if all(x is not None for x in [self.sh1, self.sh2, self.sl1, self.sl2]):
            if self.sh1 > self.sh2 and self.sl1 > self.sl2:
                self.trend_bullish = True
                self.trend_defined = True
                return "bullish"
            elif self.sh1 < self.sh2 and self.sl1 < self.sl2:
                self.trend_bullish = False
                self.trend_defined = True
                return "bearish"
        
        self.trend_defined = False
        return "neutral"
    
    def volume_confirmed(self, volume: float, volume_sma: float) -> bool:
        """Check if volume confirms the move"""
        return volume > volume_sma * self.volume_threshold
    
    def detect_order_blocks(self, df: pd.DataFrame) -> pd.DataFrame:
        """Detect bullish and bearish order blocks"""
        df = df.copy()
        
        # Calculate volume SMA
        df['volume_sma'] = df['volume'].rolling(window=20).mean()
        
        # Initialize order block columns
        df['bullish_ob'] = False
        df['bearish_ob'] = False
        df['ob_high'] = np.nan
        df['ob_low'] = np.nan
        
        for i in range(1, len(df)):
            current = df.iloc[i]
            previous = df.iloc[i-1]
            
            # Bullish Order Block Condition
            bullish_condition = (
                previous['close'] < previous['open'] and  # Previous candle bearish
                current['close'] > current['open'] and   # Current candle bullish
                current['close'] > previous['high'] and  # Close above previous high
                self.volume_confirmed(current['volume'], current['volume_sma'])
            )
            
            if bullish_condition:
                df.loc[df.index[i], 'bullish_ob'] = True
                df.loc[df.index[i], 'ob_low'] = previous['low']
                df.loc[df.index[i], 'ob_high'] = previous['high']
                
                # Store order block
                ob_data = {
                    'type': 'bullish',
                    'bar_index': i,
                    'low': previous['low'],
                    'high': previous['high'],
                    'timestamp': df.index[i]
                }
                self.bullish_obs.append(ob_data)
            
            # Bearish Order Block Condition
            bearish_condition = (
                previous['close'] > previous['open'] and  # Previous candle bullish
                current['close'] < current['open'] and   # Current candle bearish
                current['close'] < previous['low'] and   # Close below previous low
                self.volume_confirmed(current['volume'], current['volume_sma'])
            )
            
            if bearish_condition:
                df.loc[df.index[i], 'bearish_ob'] = True
                df.loc[df.index[i], 'ob_low'] = previous['low']
                df.loc[df.index[i], 'ob_high'] = previous['high']
                
                # Store order block
                ob_data = {
                    'type': 'bearish',
                    'bar_index': i,
                    'low': previous['low'],
                    'high': previous['high'],
                    'timestamp': df.index[i]
                }
                self.bearish_obs.append(ob_data)
        
        # Keep only recent order blocks
        self.bullish_obs = self.bullish_obs[-self.max_order_blocks:]
        self.bearish_obs = self.bearish_obs[-self.max_order_blocks:]
        
        return df
    
    def detect_bos_choch(self, df: pd.DataFrame) -> pd.DataFrame:
        """Detect Break of Structure (BOS) and Change of Character (CHoCH)"""
        df = df.copy()
        
        # Initialize BOS/CHoCH columns
        df['bullish_bos'] = False
        df['bearish_bos'] = False
        df['bullish_choch'] = False
        df['bearish_choch'] = False
        
        for i in range(len(df)):
            current_close = df['close'].iloc[i]
            
            if self.trend_defined and self.last_high is not None and self.last_low is not None:
                
                # Bullish BOS (trend continuation in uptrend)
                if (self.trend_bullish and current_close > self.last_high):
                    df.loc[df.index[i], 'bullish_bos'] = True
                
                # Bearish BOS (trend continuation in downtrend)
                elif (not self.trend_bullish and current_close < self.last_low):
                    df.loc[df.index[i], 'bearish_bos'] = True
                
                # Bullish CHoCH (trend reversal from bearish to bullish)
                elif (not self.trend_bullish and current_close > self.last_high):
                    df.loc[df.index[i], 'bullish_choch'] = True
                
                # Bearish CHoCH (trend reversal from bullish to bearish)
                elif (self.trend_bullish and current_close < self.last_low):
                    df.loc[df.index[i], 'bearish_choch'] = True
        
        return df
    
    def calculate_all_indicators(self, df: pd.DataFrame) -> pd.DataFrame:
        """Calculate all Smart Money Concepts indicators"""
        
        # Ensure required columns exist
        required_cols = ['open', 'high', 'low', 'close', 'volume']
        for col in required_cols:
            if col not in df.columns:
                raise ValueError(f"Missing required column: {col}")
        
        df = df.copy()
        
        # 1. Detect swing points
        df = self.detect_swing_points(df)
        
        # 2. Update swing sequence and determine trend
        df['trend'] = 'neutral'
        for i in range(len(df)):
            swing_high = df['swing_high'].iloc[i]
            swing_low = df['swing_low'].iloc[i]
            
            self.update_swing_sequence(swing_high, swing_low)
            trend = self.determine_trend()
            df.loc[df.index[i], 'trend'] = trend
        
        # 3. Detect order blocks
        df = self.detect_order_blocks(df)
        
        # 4. Detect BOS/CHoCH
        df = self.detect_bos_choch(df)
        
        # 5. Add market structure summary
        df['market_structure_bullish'] = df['trend'] == 'bullish'
        df['market_structure_bearish'] = df['trend'] == 'bearish'
        df['market_structure_neutral'] = df['trend'] == 'neutral'
        
        # 6. Add order block count
        df['total_order_blocks'] = len(self.bullish_obs) + len(self.bearish_obs)
        
        return df
    
    def get_current_signals(self, df: pd.DataFrame) -> Dict:
        """Get current market signals from the latest data"""
        
        if len(df) == 0:
            return {}
        
        latest = df.iloc[-1]
        
        signals = {
            'trend': latest.get('trend', 'neutral'),
            'bullish_ob': latest.get('bullish_ob', False),
            'bearish_ob': latest.get('bearish_ob', False),
            'bullish_bos': latest.get('bullish_bos', False),
            'bearish_bos': latest.get('bearish_bos', False),
            'bullish_choch': latest.get('bullish_choch', False),
            'bearish_choch': latest.get('bearish_choch', False),
            'swing_high': latest.get('swing_high', np.nan),
            'swing_low': latest.get('swing_low', np.nan),
            'last_high': self.last_high,
            'last_low': self.last_low,
            'total_order_blocks': len(self.bullish_obs) + len(self.bearish_obs),
            'bullish_order_blocks': len(self.bullish_obs),
            'bearish_order_blocks': len(self.bearish_obs)
        }
        
        return signals
    
    def reset_state(self):
        """Reset indicator state for new analysis"""
        self.last_high = None
        self.last_low = None
        self.last_high_bar = None
        self.last_low_bar = None
        self.trend_bullish = False
        self.trend_defined = False
        self.sh1 = None
        self.sh2 = None
        self.sl1 = None
        self.sl2 = None
        self.bullish_obs = []
        self.bearish_obs = []


def test_smart_money_concepts():
    """Test the Smart Money Concepts implementation"""
    
    print("🧪 Testing Smart Money Concepts Indicator")
    print("=" * 50)
    
    # Create sample data
    np.random.seed(42)
    dates = pd.date_range(start='2024-01-01', periods=200, freq='1H')
    
    # Generate realistic OHLCV data
    base_price = 50000
    returns = np.random.normal(0, 0.02, 200)
    prices = base_price * np.exp(np.cumsum(returns))
    
    # Create OHLC from prices
    df = pd.DataFrame({
        'timestamp': dates,
        'open': prices * np.random.uniform(0.998, 1.002, 200),
        'high': prices * np.random.uniform(1.005, 1.02, 200),
        'low': prices * np.random.uniform(0.98, 0.995, 200),
        'close': prices,
        'volume': np.random.lognormal(10, 0.5, 200)
    })
    
    df.set_index('timestamp', inplace=True)
    
    print(f"✓ Created sample data: {len(df)} records")
    print(f"Price range: ${df['close'].min():.2f} - ${df['close'].max():.2f}")
    
    # Initialize Smart Money Concepts
    smc = SmartMoneyConcepts(
        swing_length=6,
        lookback_period=25,
        volume_threshold=1.8,
        max_order_blocks=4
    )
    
    # Calculate indicators
    print("\n📊 Calculating Smart Money Concepts indicators...")
    df_with_smc = smc.calculate_all_indicators(df)
    
    # Show results
    print(f"✓ Analysis completed")
    
    # Count signals
    swing_highs = df_with_smc['swing_high'].notna().sum()
    swing_lows = df_with_smc['swing_low'].notna().sum()
    bullish_obs = df_with_smc['bullish_ob'].sum()
    bearish_obs = df_with_smc['bearish_ob'].sum()
    bullish_bos = df_with_smc['bullish_bos'].sum()
    bearish_bos = df_with_smc['bearish_bos'].sum()
    bullish_choch = df_with_smc['bullish_choch'].sum()
    bearish_choch = df_with_smc['bearish_choch'].sum()
    
    print(f"\n📈 Signal Summary:")
    print(f"  Swing Highs: {swing_highs}")
    print(f"  Swing Lows: {swing_lows}")
    print(f"  Bullish Order Blocks: {bullish_obs}")
    print(f"  Bearish Order Blocks: {bearish_obs}")
    print(f"  Bullish BOS: {bullish_bos}")
    print(f"  Bearish BOS: {bearish_bos}")
    print(f"  Bullish CHoCH: {bullish_choch}")
    print(f"  Bearish CHoCH: {bearish_choch}")
    
    # Get current signals
    current_signals = smc.get_current_signals(df_with_smc)
    print(f"\n🎯 Current Market State:")
    print(f"  Trend: {current_signals['trend']}")
    print(f"  Last High: {current_signals['last_high']}")
    print(f"  Last Low: {current_signals['last_low']}")
    print(f"  Total Order Blocks: {current_signals['total_order_blocks']}")
    
    return df_with_smc, smc


if __name__ == "__main__":
    df_result, smc_indicator = test_smart_money_concepts()
    print("\n🎉 Smart Money Concepts test completed!")
    print("The indicator is ready for integration with HRM trading.")