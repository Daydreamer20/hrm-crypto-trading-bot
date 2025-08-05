# 🚀 Deploy HRM Crypto Trading Bot to Railway

## Quick Deployment Steps

### 1. Prepare Your Files
```bash
# Copy your trained model to the deployment folder
cp HRM/results/crypto_hrm_model.pth HRM/railway_deployment/models/

# Copy core trading files
cp HRM/crypto_trading_adapter.py HRM/railway_deployment/
cp HRM/tradingview_data.py HRM/railway_deployment/
cp HRM/smart_money_concepts.py HRM/railway_deployment/
cp HRM/train_crypto_trader.py HRM/railway_deployment/
```

### 2. Deploy to Railway

#### Option A: GitHub Integration (Recommended)
1. Push your code to GitHub
2. Go to [Railway.app](https://railway.app)
3. Click "Deploy from GitHub repo"
4. Select your repository
5. Railway will auto-detect the Dockerfile and deploy

#### Option B: Railway CLI
```bash
# Install Railway CLI
npm install -g @railway/cli

# Login to Railway
railway login

# Initialize project
cd HRM/railway_deployment
railway init

# Deploy
railway up
```

### 3. Set Environment Variables
In Railway dashboard, go to Variables and add:
```
BYBIT_API_KEY=your_api_key
BYBIT_API_SECRET=your_secret
WANDB_API_KEY=your_wandb_key (optional)
TRADING_MODE=paper
```

### 4. Access Your Bot
- **Web Dashboard:** `https://your-app.railway.app`
- **API Status:** `https://your-app.railway.app/status`
- **Health Check:** `https://your-app.railway.app/health`

## 🎯 What Gets Deployed

### Web Interface
- **Dashboard:** Clean web interface showing bot status
- **API Endpoints:** RESTful API for all bot functions
- **Real-time Status:** Live trading status and performance

### API Endpoints
```
GET  /              - Web dashboard
GET  /status        - Bot status and metrics
POST /predict       - Get trading prediction
POST /start-trading - Start automated trading
POST /stop-trading  - Stop trading
GET  /history       - Trading history
POST /train         - Retrain model with new data
GET  /health        - Health check
```

### Features
- ✅ **Auto-scaling:** Railway handles traffic spikes
- ✅ **24/7 Uptime:** Continuous trading monitoring
- ✅ **Real Data:** Fetches live market data from Yahoo Finance
- ✅ **Background Training:** Retrains model with fresh data
- ✅ **Trading History:** Tracks all predictions and trades
- ✅ **Health Monitoring:** Built-in health checks

## 📊 Usage Examples

### Get Trading Prediction
```bash
curl -X POST "https://your-app.railway.app/predict" \
  -H "Content-Type: application/json" \
  -d '{"symbol": "BTC-USD", "timeframe": "1h"}'
```

### Start Automated Trading
```bash
curl -X POST "https://your-app.railway.app/start-trading"
```

### Check Status
```bash
curl "https://your-app.railway.app/status"
```

## 🔧 Configuration

### Model Configuration
The bot automatically loads your trained model from `models/crypto_hrm_model.pth`. If no model exists, it creates a new one with default settings.

### Trading Settings
- **Risk per Trade:** 2% of portfolio
- **Max Positions:** 3 concurrent positions
- **Trading Frequency:** Every 15 minutes
- **Supported Symbols:** BTC-USD, ETH-USD, etc.

### Monitoring
- **Logs:** Available in Railway dashboard
- **Metrics:** Trading performance tracked
- **Alerts:** Health check failures trigger notifications

## 🛡️ Security

### API Security
- No authentication required for read-only endpoints
- Trading endpoints should be secured in production
- Environment variables for sensitive data

### Trading Safety
- **Paper Trading:** Default mode for safety
- **Position Limits:** Maximum position sizes enforced
- **Stop Losses:** Automatic risk management

## 💰 Railway Pricing

### Free Tier
- **$5/month credit** (enough for small trading bot)
- **512MB RAM, 1 vCPU**
- **1GB storage**
- **100GB bandwidth**

### Pro Tier ($20/month)
- **8GB RAM, 8 vCPU**
- **100GB storage**
- **1TB bandwidth**
- **Priority support**

## 🚨 Important Notes

### Before Going Live
1. **Test Thoroughly:** Use paper trading first
2. **Monitor Performance:** Watch logs and metrics
3. **Set Limits:** Configure position and risk limits
4. **Backup Model:** Keep model files backed up

### Production Checklist
- [ ] Model trained on real data (not synthetic)
- [ ] API keys configured securely
- [ ] Trading limits set appropriately
- [ ] Monitoring and alerts configured
- [ ] Backup and recovery plan in place

## 🎉 Success!

Once deployed, your HRM crypto trading bot will be:
- **Running 24/7** on Railway's infrastructure
- **Making predictions** every 15 minutes
- **Tracking performance** with detailed logs
- **Accessible via web** dashboard and API

Visit your Railway app URL to see the bot in action!

## 🆘 Troubleshooting

### Common Issues
1. **Model Loading Error:** Ensure `crypto_hrm_model.pth` is in `models/` folder
2. **Import Errors:** Check all required files are copied
3. **Memory Issues:** Upgrade to Railway Pro for larger models
4. **API Timeouts:** Increase health check timeout in railway.json

### Getting Help
- **Railway Docs:** https://docs.railway.app
- **Railway Discord:** https://discord.gg/railway
- **Bot Logs:** Check Railway dashboard logs section