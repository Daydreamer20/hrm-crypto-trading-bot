#!/usr/bin/env python3
"""
TradingView Data Fetcher for HRM Cryptocurrency Trading

This module fetches real market data from TradingView and other sources
to provide high-quality datasets for training the HRM model.
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Tuple
import time
import json
from datetime import datetime, timedelta

try:  # Optional: keep import-time side effects minimal so tests / tooling
    import requests  # that only need validate_ohlcv don't require network libs.
except ImportError:  # pragma: no cover
    requests = None  # type: ignore

try:
    import yfinance as yf
except ImportError:  # pragma: no cover
    yf = None  # type: ignore


def validate_ohlcv(df: pd.DataFrame, symbol: str = "") -> pd.DataFrame:
    """Sanity-check an OHLCV frame before handing it to the model.

    Drops rows with NaNs, non-positive prices, or invariant-breaking bars
    (e.g. high < low). Returns the cleaned frame. Raises ``ValueError``
    if the frame is empty after cleaning so callers fail loudly instead
    of training on garbage.
    """
    if df is None or df.empty:
        raise ValueError(f"empty market data for {symbol!r}")

    required = {"open", "high", "low", "close", "volume"}
    missing = required - set(df.columns.str.lower())
    if missing:
        raise ValueError(f"{symbol!r} missing OHLCV columns: {missing}")

    clean = df.dropna(subset=["open", "high", "low", "close", "volume"]).copy()
    # Positive prices
    clean = clean[(clean[["open", "high", "low", "close"]] > 0).all(axis=1)]
    # OHLC invariants
    clean = clean[(clean["high"] >= clean["low"])]
    clean = clean[(clean["high"] >= clean["close"]) & (clean["high"] >= clean["open"])]
    clean = clean[(clean["low"] <= clean["close"]) & (clean["low"] <= clean["open"])]
    # Non-negative volume
    clean = clean[clean["volume"] >= 0]

    dropped = len(df) - len(clean)
    if dropped:
        print(f"⚠️  Dropped {dropped} malformed rows from {symbol!r} ({len(clean)} remain)")

    if clean.empty:
        raise ValueError(f"no valid rows remain for {symbol!r} after validation")
    return clean


class TradingViewDataFetcher:
    """Fetch market data from various sources including TradingView-compatible APIs"""
    
    def __init__(self):
        if requests is None:
            raise ImportError("requests is required for TradingViewDataFetcher")
        self.session = requests.Session()
        self.session.headers.update({
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36'
        })
    
    def fetch_yahoo_finance_data(
        self,
        symbol: str,
        period: str = "1y",
        interval: str = "1h"
    ) -> pd.DataFrame:
        """
        Fetch data from Yahoo Finance (similar to TradingView data)
        
        Args:
            symbol: Trading symbol (e.g., 'BTC-USD', 'ETH-USD', 'AAPL')
            period: Data period ('1d', '5d', '1mo', '3mo', '6mo', '1y', '2y', '5y', '10y', 'ytd', 'max')
            interval: Data interval ('1m', '2m', '5m', '15m', '30m', '60m', '90m', '1h', '1d', '5d', '1wk', '1mo', '3mo')
        """
        
        if yf is None:
            print("❌ yfinance is not installed; cannot fetch Yahoo Finance data")
            return pd.DataFrame()

        try:
            print(f"Fetching {symbol} data from Yahoo Finance...")

            ticker = yf.Ticker(symbol)
            df = ticker.history(period=period, interval=interval)
            
            if df.empty:
                print(f"❌ No data received for {symbol}")
                return pd.DataFrame()
            
            # Standardize column names
            df.columns = df.columns.str.lower()
            df = df.rename(columns={
                'adj close': 'adj_close'
            })
            
            # Ensure we have the required columns
            required_cols = ['open', 'high', 'low', 'close', 'volume']
            for col in required_cols:
                if col not in df.columns:
                    print(f"❌ Missing column {col} in {symbol} data")
                    return pd.DataFrame()
            
            # Reset index to make timestamp a column
            df.reset_index(inplace=True)
            df.rename(columns={'Datetime': 'timestamp', 'Date': 'timestamp'}, inplace=True)
            
            try:
                df = validate_ohlcv(df, symbol=symbol)
            except ValueError as ve:
                print(f"❌ {ve}")
                return pd.DataFrame()

            print(f"✓ Fetched {len(df)} records for {symbol}")
            print(f"  Date range: {df['timestamp'].min()} to {df['timestamp'].max()}")
            print(f"  Price range: ${df['close'].min():.2f} - ${df['close'].max():.2f}")

            return df

        except Exception as e:
            print(f"❌ Error fetching Yahoo Finance data for {symbol}: {e}")
            return pd.DataFrame()
    
    def fetch_crypto_data_coingecko(
        self,
        coin_id: str = 'bitcoin',
        vs_currency: str = 'usd',
        days: int = 365
    ) -> pd.DataFrame:
        """
        Fetch cryptocurrency data from CoinGecko API
        
        Args:
            coin_id: Coin identifier ('bitcoin', 'ethereum', 'cardano', etc.)
            vs_currency: Currency to price against ('usd', 'eur', etc.)
            days: Number of days of historical data
        """
        
        try:
            print(f"Fetching {coin_id} data from CoinGecko...")
            
            url = f"https://api.coingecko.com/api/v3/coins/{coin_id}/market_chart"
            params = {
                'vs_currency': vs_currency,
                'days': days,
                'interval': 'hourly' if days <= 90 else 'daily'
            }
            
            response = self.session.get(url, params=params, timeout=30)
            response.raise_for_status()
            
            data = response.json()
            
            # Extract price and volume data
            prices = data.get('prices', [])
            volumes = data.get('total_volumes', [])
            market_caps = data.get('market_caps', [])
            
            if not prices:
                print(f"❌ No price data received for {coin_id}")
                return pd.DataFrame()
            
            # Convert to DataFrame
            df_prices = pd.DataFrame(prices, columns=['timestamp', 'close'])
            df_volumes = pd.DataFrame(volumes, columns=['timestamp', 'volume'])
            
            # Merge data
            df = pd.merge(df_prices, df_volumes, on='timestamp', how='inner')
            
            # Convert timestamp
            df['timestamp'] = pd.to_datetime(df['timestamp'], unit='ms')
            
            # CoinGecko's public endpoint only returns close prices + volume,
            # so we construct an OHLC proxy without injecting random noise
            # (which the previous implementation did, corrupting downstream
            # indicators). open = previous close; high/low bracket the bar
            # using a deterministic micro-buffer based on recent volatility.
            df['open'] = df['close'].shift(1).fillna(df['close'])
            recent_vol = df['close'].pct_change().rolling(24).std().fillna(0.005)
            # Pad high/low by 0.25 * stdev so indicators that rely on ranges
            # don't divide by zero, but stay deterministic and reproducible.
            buf = (recent_vol * 0.25).clip(lower=1e-4)
            df['high'] = df[['open', 'close']].max(axis=1) * (1 + buf)
            df['low'] = df[['open', 'close']].min(axis=1) * (1 - buf)
            print("⚠️  CoinGecko OHLC is synthetic (close-derived); "
                  "use fetch_yahoo_finance_data for real OHLC bars.")
            
            # Reorder columns
            df = df[['timestamp', 'open', 'high', 'low', 'close', 'volume']]
            
            print(f"✓ Fetched {len(df)} records for {coin_id}")
            print(f"  Date range: {df['timestamp'].min()} to {df['timestamp'].max()}")
            print(f"  Price range: ${df['close'].min():.2f} - ${df['close'].max():.2f}")
            
            return df
            
        except Exception as e:
            print(f"❌ Error fetching CoinGecko data for {coin_id}: {e}")
            return pd.DataFrame()
    
    def fetch_multiple_symbols(
        self,
        symbols: List[str],
        source: str = 'yahoo',
        **kwargs
    ) -> Dict[str, pd.DataFrame]:
        """
        Fetch data for multiple symbols
        
        Args:
            symbols: List of symbols to fetch
            source: Data source ('yahoo', 'coingecko')
            **kwargs: Additional parameters for the fetcher
        """
        
        results = {}
        
        for symbol in symbols:
            print(f"\n📊 Fetching {symbol}...")
            
            try:
                if source == 'yahoo':
                    df = self.fetch_yahoo_finance_data(symbol, **kwargs)
                elif source == 'coingecko':
                    df = self.fetch_crypto_data_coingecko(coin_id=symbol, **kwargs)
                else:
                    print(f"❌ Unknown source: {source}")
                    continue
                
                if not df.empty:
                    results[symbol] = df
                    time.sleep(1)  # Rate limiting
                else:
                    print(f"❌ No data received for {symbol}")
                    
            except Exception as e:
                print(f"❌ Error fetching {symbol}: {e}")
                continue
        
        return results
    
    def get_crypto_symbols_list(self) -> List[str]:
        """Get list of popular cryptocurrency symbols for Yahoo Finance"""
        return [
            'BTC-USD',   # Bitcoin
            'ETH-USD',   # Ethereum
            'BNB-USD',   # Binance Coin
            'XRP-USD',   # Ripple
            'ADA-USD',   # Cardano
            'SOL-USD',   # Solana
            'DOGE-USD',  # Dogecoin
            'DOT-USD',   # Polkadot
            'MATIC-USD', # Polygon
            'LTC-USD',   # Litecoin
            'AVAX-USD',  # Avalanche
            'LINK-USD',  # Chainlink
            'UNI-USD',   # Uniswap
            'ATOM-USD',  # Cosmos
            'ALGO-USD'   # Algorand
        ]
    
    def get_coingecko_symbols_list(self) -> List[str]:
        """Get list of popular cryptocurrency symbols for CoinGecko"""
        return [
            'bitcoin',
            'ethereum',
            'binancecoin',
            'ripple',
            'cardano',
            'solana',
            'dogecoin',
            'polkadot',
            'polygon',
            'litecoin',
            'avalanche-2',
            'chainlink',
            'uniswap',
            'cosmos',
            'algorand'
        ]
    
    def create_tradingview_dataset(
        self,
        symbols: List[str],
        source: str = 'yahoo',
        save_path: str = 'HRM/data/tradingview',
        **kwargs
    ) -> Dict[str, pd.DataFrame]:
        """
        Create a comprehensive dataset from TradingView-compatible sources
        
        Args:
            symbols: List of symbols to fetch
            source: Data source ('yahoo', 'coingecko')
            save_path: Path to save the data
            **kwargs: Additional parameters
        """
        
        print("🚀 Creating TradingView Dataset")
        print("=" * 40)
        
        # Fetch data for all symbols
        data = self.fetch_multiple_symbols(symbols, source=source, **kwargs)
        
        if not data:
            print("❌ No data fetched")
            return {}
        
        # Save data
        import os
        os.makedirs(save_path, exist_ok=True)
        
        for symbol, df in data.items():
            filename = f"{save_path}/{symbol.replace('-', '_').replace('/', '_')}.csv"
            df.to_csv(filename, index=False)
            print(f"💾 Saved {symbol} data to {filename}")
        
        # Create summary
        summary = {
            'total_symbols': len(data),
            'date_range': {},
            'total_records': 0
        }
        
        for symbol, df in data.items():
            summary['date_range'][symbol] = {
                'start': str(df['timestamp'].min()),
                'end': str(df['timestamp'].max()),
                'records': len(df)
            }
            summary['total_records'] += len(df)
        
        # Save summary
        summary_file = f"{save_path}/dataset_summary.json"
        with open(summary_file, 'w') as f:
            json.dump(summary, f, indent=2)
        
        print(f"\n📋 Dataset Summary:")
        print(f"  Total symbols: {summary['total_symbols']}")
        print(f"  Total records: {summary['total_records']}")
        print(f"  Summary saved to: {summary_file}")
        
        return data


def create_comprehensive_crypto_dataset():
    """Create a comprehensive cryptocurrency dataset for HRM training"""
    
    print("🚀 Creating Comprehensive Crypto Dataset for HRM")
    print("=" * 60)
    
    fetcher = TradingViewDataFetcher()
    
    # Dataset 1: Yahoo Finance crypto data (1 year, hourly)
    print("\n📊 Dataset 1: Yahoo Finance Crypto Data")
    print("-" * 40)
    
    crypto_symbols = fetcher.get_crypto_symbols_list()[:5]  # Top 5 cryptos
    yahoo_data = fetcher.create_tradingview_dataset(
        symbols=crypto_symbols,
        source='yahoo',
        period='1y',
        interval='1h',
        save_path='HRM/data/yahoo_crypto'
    )
    
    # Dataset 2: CoinGecko data (6 months, hourly)
    print("\n📊 Dataset 2: CoinGecko Crypto Data")
    print("-" * 40)
    
    coingecko_symbols = fetcher.get_coingecko_symbols_list()[:3]  # Top 3 cryptos
    coingecko_data = fetcher.create_tradingview_dataset(
        symbols=coingecko_symbols,
        source='coingecko',
        days=180,
        save_path='HRM/data/coingecko_crypto'
    )
    
    # Combine datasets
    all_data = {**yahoo_data, **coingecko_data}
    
    print(f"\n🎯 Total Dataset Summary:")
    print(f"  Yahoo Finance symbols: {len(yahoo_data)}")
    print(f"  CoinGecko symbols: {len(coingecko_data)}")
    print(f"  Total unique datasets: {len(all_data)}")
    
    return all_data


def test_tradingview_data():
    """Test the TradingView data fetcher"""
    
    print("🧪 Testing TradingView Data Fetcher")
    print("=" * 40)
    
    fetcher = TradingViewDataFetcher()
    
    # Test 1: Yahoo Finance Bitcoin data
    print("\n📊 Test 1: Yahoo Finance BTC Data")
    btc_data = fetcher.fetch_yahoo_finance_data('BTC-USD', period='7d', interval='1h')
    
    if not btc_data.empty:
        print(f"✓ BTC data: {len(btc_data)} records")
        print(f"  Columns: {list(btc_data.columns)}")
        print(f"  Price range: ${btc_data['close'].min():.2f} - ${btc_data['close'].max():.2f}")
    
    # Test 2: CoinGecko Ethereum data
    print("\n📊 Test 2: CoinGecko ETH Data")
    eth_data = fetcher.fetch_crypto_data_coingecko('ethereum', days=7)
    
    if not eth_data.empty:
        print(f"✓ ETH data: {len(eth_data)} records")
        print(f"  Columns: {list(eth_data.columns)}")
        print(f"  Price range: ${eth_data['close'].min():.2f} - ${eth_data['close'].max():.2f}")
    
    return btc_data, eth_data


if __name__ == "__main__":
    # Test the data fetcher
    btc_df, eth_df = test_tradingview_data()
    
    print("\n🎉 TradingView data fetcher test completed!")
    print("\nTo create a full dataset, run:")
    print("python -c \"from tradingview_data import create_comprehensive_crypto_dataset; create_comprehensive_crypto_dataset()\"")