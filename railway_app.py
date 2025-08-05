#!/usr/bin/env python3
"""
HRM Crypto Trading Bot - Railway Deployment
Main application for running on Railway.app
"""

import os
import sys
import asyncio
import json
import logging
from datetime import datetime, timedelta
from typing import Dict, List, Optional
import uvicorn
from fastapi import FastAPI, HTTPException, BackgroundTasks
from fastapi.responses import JSONResponse, HTMLResponse
from pydantic import BaseModel
import torch

# Add current directory to path for imports
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from crypto_trading_adapter import CryptoHRMTrader, create_sample_crypto_data
from tradingview_data import TradingViewDataFetcher
from smart_money_concepts import SmartMoneyConcepts

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# FastAPI app
app = FastAPI(
    title="HRM Crypto Trading Bot",
    description="Hierarchical Reasoning Model for Cryptocurrency Trading",
    version="1.0.0"
)

# Global variables
trader: Optional[CryptoHRMTrader] = None
trading_active = False
last_prediction = None
trading_history = []

# Pydantic models
class TradingConfig(BaseModel):
    symbol: str = "BTC-USD"
    interval: str = "1h"
    model_path: str = "models/crypto_hrm_model.pth"
    risk_per_trade: float = 0.02
    max_positions: int = 3

class PredictionRequest(BaseModel):
    symbol: str = "BTC-USD"
    timeframe: str = "1h"

class TradingStatus(BaseModel):
    active: bool
    last_update: str
    portfolio_value: float
    total_return: float
    active_positions: int

# Initialize the trading bot
async def initialize_bot():
    """Initialize the HRM trading bot"""
    global trader
    
    try:
        logger.info("🚀 Initializing HRM Crypto Trading Bot...")
        
        # Load model if exists
        model_path = "models/crypto_hrm_model.pth"
        if os.path.exists(model_path):
            logger.info(f"📦 Loading existing model: {model_path}")
            
            # Load model checkpoint
            checkpoint = torch.load(model_path, map_location='cpu', weights_only=False)
            config = checkpoint.get('config', {})
            
            # Initialize trader with loaded config
            trader = CryptoHRMTrader(config)
            trader.model.load_state_dict(checkpoint['model_state_dict'])
            trader.model.eval()
            
            logger.info(f"✅ Model loaded successfully!")
            logger.info(f"   Parameters: {sum(p.numel() for p in trader.model.parameters()):,}")
            
        else:
            logger.info("🔧 No existing model found, creating new trader...")
            
            # Default configuration for new model
            config = {
                'batch_size': 2,
                'seq_len': 48,
                'puzzle_emb_ndim': 64,
                'num_puzzle_identifiers': 5,
                'vocab_size': 64,
                'H_cycles': 1,
                'L_cycles': 1,
                'H_layers': 2,
                'L_layers': 2,
                'hidden_size': 128,
                'expansion': 2.0,
                'num_heads': 4,
                'pos_encodings': 'rope',
                'halt_max_steps': 6,
                'halt_exploration_prob': 0.1,
                'forward_dtype': 'float32'
            }
            
            trader = CryptoHRMTrader(config)
            logger.info("✅ New trader initialized")
        
        return True
        
    except Exception as e:
        logger.error(f"❌ Failed to initialize bot: {e}")
        return False

# API Routes
@app.get("/", response_class=HTMLResponse)
async def root():
    """Main dashboard"""
    html_content = """
    <!DOCTYPE html>
    <html>
    <head>
        <title>HRM Crypto Trading Bot</title>
        <style>
            body { font-family: Arial, sans-serif; margin: 40px; background: #f5f5f5; }
            .container { max-width: 800px; margin: 0 auto; background: white; padding: 30px; border-radius: 10px; }
            .header { text-align: center; color: #333; margin-bottom: 30px; }
            .status { padding: 20px; margin: 20px 0; border-radius: 5px; }
            .active { background: #d4edda; border: 1px solid #c3e6cb; }
            .inactive { background: #f8d7da; border: 1px solid #f5c6cb; }
            .button { padding: 10px 20px; margin: 10px; background: #007bff; color: white; border: none; border-radius: 5px; cursor: pointer; }
            .button:hover { background: #0056b3; }
            .api-link { color: #007bff; text-decoration: none; }
            .api-link:hover { text-decoration: underline; }
        </style>
    </head>
    <body>
        <div class="container">
            <div class="header">
                <h1>🤖 HRM Crypto Trading Bot</h1>
                <p>Hierarchical Reasoning Model for Cryptocurrency Trading</p>
            </div>
            
            <div class="status inactive">
                <h3>📊 Bot Status</h3>
                <p><strong>Status:</strong> Ready for deployment</p>
                <p><strong>Model:</strong> HRM with 672K parameters</p>
                <p><strong>Last Training:</strong> 5.58% return on synthetic data</p>
            </div>
            
            <div>
                <h3>🔗 API Endpoints</h3>
                <ul>
                    <li><a href="/status" class="api-link">GET /status</a> - Bot status</li>
                    <li><a href="/predict" class="api-link">POST /predict</a> - Get trading prediction</li>
                    <li><a href="/start-trading" class="api-link">POST /start-trading</a> - Start automated trading</li>
                    <li><a href="/stop-trading" class="api-link">POST /stop-trading</a> - Stop trading</li>
                    <li><a href="/history" class="api-link">GET /history</a> - Trading history</li>
                    <li><a href="/train" class="api-link">POST /train</a> - Train model with new data</li>
                </ul>
            </div>
            
            <div>
                <h3>🚀 Quick Actions</h3>
                <button class="button" onclick="fetch('/status').then(r=>r.json()).then(d=>alert(JSON.stringify(d,null,2)))">Check Status</button>
                <button class="button" onclick="fetch('/predict', {method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify({symbol:'BTC-USD'})}).then(r=>r.json()).then(d=>alert(JSON.stringify(d,null,2)))">Get Prediction</button>
            </div>
            
            <div style="margin-top: 30px; padding-top: 20px; border-top: 1px solid #eee; text-align: center; color: #666;">
                <p>Deployed on Railway.app | HRM Crypto Trading Bot v1.0</p>
            </div>
        </div>
    </body>
    </html>
    """
    return HTMLResponse(content=html_content)

@app.get("/status")
async def get_status():
    """Get bot status"""
    global trader, trading_active, last_prediction
    
    return {
        "bot_initialized": trader is not None,
        "trading_active": trading_active,
        "model_loaded": trader is not None,
        "last_prediction": last_prediction,
        "timestamp": datetime.now().isoformat(),
        "model_info": {
            "parameters": sum(p.numel() for p in trader.model.parameters()) if trader else 0,
            "vocab_size": trader.vocab.vocab_size if trader else 0
        } if trader else None
    }

@app.post("/predict")
async def get_prediction(request: PredictionRequest):
    """Get trading prediction for a symbol"""
    global trader, last_prediction
    
    if not trader:
        raise HTTPException(status_code=400, detail="Bot not initialized")
    
    try:
        logger.info(f"🔮 Getting prediction for {request.symbol}")
        
        # Fetch recent market data
        fetcher = TradingViewDataFetcher()
        data = fetcher.fetch_yahoo_finance_data(
            symbol=request.symbol,
            period='5d',
            interval=request.timeframe
        )
        
        if data.empty:
            raise HTTPException(status_code=400, detail="Could not fetch market data")
        
        # Prepare data for prediction
        sequences = trader.prepare_training_data(data)
        if not sequences:
            raise HTTPException(status_code=400, detail="Could not prepare data for prediction")
        
        # Get latest sequence for prediction
        latest_sequence = sequences[-1]
        
        # Make prediction
        trader.model.eval()
        with torch.no_grad():
            action_token = trader.predict_action(latest_sequence['inputs'])
            action = trader.decode_action(action_token)
        
        # Get current price
        current_price = data['close'].iloc[-1]
        
        prediction = {
            "symbol": request.symbol,
            "action": action,
            "confidence": 0.75,  # Placeholder - could calculate from logits
            "current_price": float(current_price),
            "timestamp": datetime.now().isoformat(),
            "reasoning": f"HRM model analyzed {len(latest_sequence['inputs'])} timesteps of market data"
        }
        
        last_prediction = prediction
        logger.info(f"✅ Prediction: {action} for {request.symbol} at ${current_price:.2f}")
        
        return prediction
        
    except Exception as e:
        logger.error(f"❌ Prediction failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/start-trading")
async def start_trading(background_tasks: BackgroundTasks):
    """Start automated trading"""
    global trading_active
    
    if not trader:
        raise HTTPException(status_code=400, detail="Bot not initialized")
    
    if trading_active:
        return {"message": "Trading already active"}
    
    trading_active = True
    background_tasks.add_task(trading_loop)
    
    logger.info("🚀 Automated trading started")
    return {"message": "Automated trading started", "status": "active"}

@app.post("/stop-trading")
async def stop_trading():
    """Stop automated trading"""
    global trading_active
    
    trading_active = False
    logger.info("⏹️ Automated trading stopped")
    
    return {"message": "Automated trading stopped", "status": "inactive"}

@app.get("/history")
async def get_history():
    """Get trading history"""
    global trading_history
    
    return {
        "total_trades": len(trading_history),
        "recent_trades": trading_history[-10:],  # Last 10 trades
        "timestamp": datetime.now().isoformat()
    }

@app.post("/train")
async def train_model(background_tasks: BackgroundTasks):
    """Train model with new data"""
    if not trader:
        raise HTTPException(status_code=400, detail="Bot not initialized")
    
    background_tasks.add_task(training_task)
    
    return {"message": "Training started in background", "status": "training"}

# Background tasks
async def trading_loop():
    """Main trading loop"""
    global trading_active, trading_history
    
    logger.info("🔄 Trading loop started")
    
    while trading_active:
        try:
            # Get prediction for BTC
            prediction_data = await get_prediction(PredictionRequest(symbol="BTC-USD"))
            
            # Simulate trade execution (replace with real trading logic)
            if prediction_data["action"] in ["buy_strong", "buy_weak"]:
                trade = {
                    "timestamp": datetime.now().isoformat(),
                    "action": "BUY",
                    "symbol": "BTC-USD",
                    "price": prediction_data["current_price"],
                    "confidence": prediction_data["confidence"]
                }
                trading_history.append(trade)
                logger.info(f"📈 Executed BUY at ${prediction_data['current_price']:.2f}")
            
            elif prediction_data["action"] in ["sell_strong", "sell_weak"]:
                trade = {
                    "timestamp": datetime.now().isoformat(),
                    "action": "SELL",
                    "symbol": "BTC-USD",
                    "price": prediction_data["current_price"],
                    "confidence": prediction_data["confidence"]
                }
                trading_history.append(trade)
                logger.info(f"📉 Executed SELL at ${prediction_data['current_price']:.2f}")
            
            # Wait before next iteration (15 minutes)
            await asyncio.sleep(900)
            
        except Exception as e:
            logger.error(f"❌ Trading loop error: {e}")
            await asyncio.sleep(60)  # Wait 1 minute on error

async def training_task():
    """Background training task"""
    global trader
    
    try:
        logger.info("🎯 Starting background training...")
        
        # Fetch fresh data
        fetcher = TradingViewDataFetcher()
        data = fetcher.fetch_yahoo_finance_data("BTC-USD", period="1mo", interval="1h")
        
        if not data.empty:
            # Prepare training data
            sequences = trader.prepare_training_data(data)
            
            if sequences:
                # Simple training loop (5 epochs)
                trader.model.train()
                optimizer = torch.optim.AdamW(trader.model.parameters(), lr=2e-4)
                
                for epoch in range(5):
                    total_loss = 0
                    for i in range(0, len(sequences), 4):  # Batch size 4
                        batch = sequences[i:i+4]
                        if len(batch) == 4:
                            loss = trader.train_step(batch, optimizer)
                            total_loss += loss
                    
                    avg_loss = total_loss / (len(sequences) // 4)
                    logger.info(f"Training epoch {epoch+1}/5, loss: {avg_loss:.4f}")
                
                # Save updated model
                os.makedirs("models", exist_ok=True)
                torch.save({
                    'model_state_dict': trader.model.state_dict(),
                    'config': trader.config.model_dump(),
                    'vocab': trader.vocab.__dict__,
                    'timestamp': datetime.now().isoformat()
                }, "models/crypto_hrm_model.pth")
                
                logger.info("✅ Background training completed and model saved")
            
    except Exception as e:
        logger.error(f"❌ Training task failed: {e}")

# Startup event
@app.on_event("startup")
async def startup_event():
    """Initialize bot on startup"""
    success = await initialize_bot()
    if success:
        logger.info("🎉 HRM Crypto Trading Bot ready for Railway deployment!")
    else:
        logger.error("❌ Failed to initialize bot")

# Health check
@app.get("/health")
async def health_check():
    """Health check endpoint"""
    return {"status": "healthy", "timestamp": datetime.now().isoformat()}

if __name__ == "__main__":
    # Get port from environment (Railway sets this)
    port = int(os.environ.get("PORT", 8000))
    
    # Run the app
    uvicorn.run(
        "railway_app:app",
        host="0.0.0.0",
        port=port,
        log_level="info"
    )