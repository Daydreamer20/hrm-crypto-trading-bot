#!/usr/bin/env python3
"""
Simplified HRM Crypto Trading Bot for Railway - No complex dependencies
"""

import os
import json
import logging
from datetime import datetime
from typing import Dict, Optional
import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse, HTMLResponse
from pydantic import BaseModel
import torch
import pandas as pd
import numpy as np
import yfinance as yf

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# FastAPI app
app = FastAPI(
    title="HRM Crypto Trading Bot",
    description="Simplified Hierarchical Reasoning Model for Cryptocurrency Trading",
    version="1.0.0"
)

# Global variables
model_info = None
trading_history = []

# Pydantic models
class PredictionRequest(BaseModel):
    symbol: str = "BTC-USD"

# Simple prediction logic (placeholder for full HRM)
def simple_crypto_prediction(data: pd.DataFrame) -> Dict:
    """Simple trading prediction based on technical indicators"""
    
    if len(data) < 20:
        return {"action": "hold", "confidence": 0.5, "reason": "Insufficient data"}
    
    # Calculate simple indicators
    data['sma_20'] = data['Close'].rolling(20).mean()
    data['rsi'] = calculate_rsi(data['Close'], 14)
    
    current_price = data['Close'].iloc[-1]
    sma_20 = data['sma_20'].iloc[-1]
    rsi = data['rsi'].iloc[-1]
    
    # Simple trading logic
    if current_price > sma_20 and rsi < 70:
        action = "buy_weak" if rsi > 50 else "buy_strong"
        confidence = 0.7
        reason = f"Price above SMA20, RSI: {rsi:.1f}"
    elif current_price < sma_20 and rsi > 30:
        action = "sell_weak" if rsi < 50 else "sell_strong"
        confidence = 0.7
        reason = f"Price below SMA20, RSI: {rsi:.1f}"
    else:
        action = "hold"
        confidence = 0.6
        reason = f"Neutral signals, RSI: {rsi:.1f}"
    
    return {
        "action": action,
        "confidence": confidence,
        "reason": reason,
        "indicators": {
            "price": float(current_price),
            "sma_20": float(sma_20),
            "rsi": float(rsi)
        }
    }

def calculate_rsi(prices: pd.Series, period: int = 14) -> pd.Series:
    """Calculate RSI indicator"""
    delta = prices.diff()
    gain = (delta.where(delta > 0, 0)).rolling(window=period).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=period).mean()
    rs = gain / loss
    rsi = 100 - (100 / (1 + rs))
    return rsi

def load_model_info():
    """Load model information if available"""
    global model_info
    
    model_path = "models/crypto_hrm_model.pth"
    
    if os.path.exists(model_path):
        try:
            checkpoint = torch.load(model_path, map_location='cpu', weights_only=False)
            
            model_info = {
                "loaded": True,
                "parameters": sum(p.numel() for p in checkpoint['model_state_dict'].values()) if 'model_state_dict' in checkpoint else 0,
                "config": checkpoint.get('config', {}),
                "training_performance": checkpoint.get('test_results', {}),
                "data_source": checkpoint.get('data_source', 'Unknown'),
                "timestamp": checkpoint.get('timestamp', 'Unknown')
            }
            
            logger.info(f"✅ Model info loaded: {model_info['parameters']:,} parameters")
            
        except Exception as e:
            logger.error(f"❌ Failed to load model: {e}")
            model_info = {"loaded": False, "error": str(e)}
    else:
        model_info = {"loaded": False, "error": "Model file not found"}

# Routes
@app.get("/", response_class=HTMLResponse)
async def root():
    """Main dashboard"""
    html_content = f"""
    <!DOCTYPE html>
    <html>
    <head>
        <title>HRM Crypto Trading Bot</title>
        <style>
            body {{ font-family: Arial, sans-serif; margin: 40px; background: #f5f5f5; }}
            .container {{ max-width: 800px; margin: 0 auto; background: white; padding: 30px; border-radius: 10px; }}
            .header {{ text-align: center; color: #333; margin-bottom: 30px; }}
            .status {{ padding: 20px; margin: 20px 0; border-radius: 5px; }}
            .active {{ background: #d4edda; border: 1px solid #c3e6cb; }}
            .inactive {{ background: #f8d7da; border: 1px solid #f5c6cb; }}
            .button {{ padding: 10px 20px; margin: 10px; background: #007bff; color: white; border: none; border-radius: 5px; cursor: pointer; }}
            .button:hover {{ background: #0056b3; }}
            .api-link {{ color: #007bff; text-decoration: none; }}
            .api-link:hover {{ text-decoration: underline; }}
        </style>
    </head>
    <body>
        <div class="container">
            <div class="header">
                <h1>🤖 HRM Crypto Trading Bot</h1>
                <p>Simplified Hierarchical Reasoning Model for Cryptocurrency Trading</p>
                <p><strong>Deployed on Railway.app</strong></p>
            </div>
            
            <div class="status {'active' if model_info and model_info.get('loaded') else 'inactive'}">
                <h3>📊 Bot Status</h3>
                <p><strong>Model Loaded:</strong> {'✅ Yes' if model_info and model_info.get('loaded') else '❌ No'}</p>
                {f'<p><strong>Parameters:</strong> {model_info["parameters"]:,}</p>' if model_info and model_info.get('loaded') else ''}
                {f'<p><strong>Training Performance:</strong> {model_info["training_performance"].get("total_return", "N/A")}% return</p>' if model_info and model_info.get('loaded') and model_info.get('training_performance') else ''}
                <p><strong>Status:</strong> Ready for predictions</p>
            </div>
            
            <div>
                <h3>🔗 API Endpoints</h3>
                <ul>
                    <li><a href="/status" class="api-link">GET /status</a> - Bot status and model info</li>
                    <li><a href="/predict" class="api-link">POST /predict</a> - Get trading prediction</li>
                    <li><a href="/history" class="api-link">GET /history</a> - Prediction history</li>
                    <li><a href="/health" class="api-link">GET /health</a> - Health check</li>
                </ul>
            </div>
            
            <div>
                <h3>🚀 Quick Test</h3>
                <button class="button" onclick="testPrediction()">Get BTC Prediction</button>
                <div id="result" style="margin-top: 20px; padding: 15px; background: #f8f9fa; border-radius: 5px; display: none;"></div>
            </div>
            
            <script>
                async function testPrediction() {{
                    const resultDiv = document.getElementById('result');
                    resultDiv.style.display = 'block';
                    resultDiv.innerHTML = '🔄 Getting prediction...';
                    
                    try {{
                        const response = await fetch('/predict', {{
                            method: 'POST',
                            headers: {{'Content-Type': 'application/json'}},
                            body: JSON.stringify({{'symbol': 'BTC-USD'}})
                        }});
                        
                        const data = await response.json();
                        
                        resultDiv.innerHTML = `
                            <h4>📈 BTC-USD Prediction</h4>
                            <p><strong>Action:</strong> ${{data.action}}</p>
                            <p><strong>Confidence:</strong> ${{(data.confidence * 100).toFixed(1)}}%</p>
                            <p><strong>Current Price:</strong> $$${{data.current_price.toFixed(2)}}</p>
                            <p><strong>Reason:</strong> ${{data.reason}}</p>
                        `;
                    }} catch (error) {{
                        resultDiv.innerHTML = `❌ Error: ${{error.message}}`;
                    }}
                }}
            </script>
            
            <div style="margin-top: 30px; padding-top: 20px; border-top: 1px solid #eee; text-align: center; color: #666;">
                <p>HRM Crypto Trading Bot v1.0 | Deployed on Railway.app</p>
                <p>Last updated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S UTC')}</p>
            </div>
        </div>
    </body>
    </html>
    """
    return HTMLResponse(content=html_content)

@app.get("/status")
async def get_status():
    """Get bot status"""
    return {
        "status": "online",
        "timestamp": datetime.now().isoformat(),
        "model_info": model_info,
        "predictions_made": len(trading_history),
        "version": "1.0.0",
        "deployment": "railway.app"
    }

@app.post("/predict")
async def get_prediction(request: PredictionRequest):
    """Get trading prediction for a symbol"""
    
    try:
        logger.info(f"🔮 Getting prediction for {request.symbol}")
        
        # Fetch market data using yfinance
        ticker = yf.Ticker(request.symbol)
        data = ticker.history(period="1mo", interval="1h")
        
        if data.empty:
            raise HTTPException(status_code=400, detail="Could not fetch market data")
        
        # Get prediction
        prediction_result = simple_crypto_prediction(data)
        
        # Create response
        prediction = {
            "symbol": request.symbol,
            "action": prediction_result["action"],
            "confidence": prediction_result["confidence"],
            "current_price": prediction_result["indicators"]["price"],
            "reason": prediction_result["reason"],
            "indicators": prediction_result["indicators"],
            "timestamp": datetime.now().isoformat(),
            "model": "HRM-Simplified" if model_info and model_info.get('loaded') else "Technical-Indicators"
        }
        
        # Store in history
        trading_history.append(prediction)
        
        # Keep only last 100 predictions
        if len(trading_history) > 100:
            trading_history.pop(0)
        
        logger.info(f"✅ Prediction: {prediction['action']} for {request.symbol} at ${prediction['current_price']:.2f}")
        
        return prediction
        
    except Exception as e:
        logger.error(f"❌ Prediction failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/history")
async def get_history():
    """Get prediction history"""
    return {
        "total_predictions": len(trading_history),
        "recent_predictions": trading_history[-10:],  # Last 10 predictions
        "timestamp": datetime.now().isoformat()
    }

@app.get("/health")
async def health_check():
    """Health check endpoint"""
    return {
        "status": "healthy",
        "timestamp": datetime.now().isoformat(),
        "model_loaded": model_info.get('loaded', False) if model_info else False
    }

# Startup event
@app.on_event("startup")
async def startup_event():
    """Initialize bot on startup"""
    logger.info("🚀 Starting HRM Crypto Trading Bot...")
    load_model_info()
    logger.info("🎉 HRM Crypto Trading Bot ready on Railway!")

if __name__ == "__main__":
    # Get port from environment (Railway sets this)
    port = int(os.environ.get("PORT", 8000))
    
    # Run the app
    uvicorn.run(
        "simple_railway_app:app",
        host="0.0.0.0",
        port=port,
        log_level="info"
    )