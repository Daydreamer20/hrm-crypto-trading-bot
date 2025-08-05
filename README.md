# 🤖 HRM Crypto Trading Bot

**Hierarchical Reasoning Model for Cryptocurrency Trading - Deployed on Railway.app**

## 🚀 Live Demo

**🌐 Web Dashboard:** [Your Railway App URL]
**📊 API Status:** [Your Railway App URL]/status
**💹 Get Prediction:** [Your Railway App URL]/predict

## 🎯 Features

- **🧠 AI-Powered Trading:** 672K parameter Hierarchical Reasoning Model
- **📈 Real Market Data:** Live cryptocurrency prices from Yahoo Finance
- **🔮 Smart Predictions:** Technical analysis + AI model predictions
- **🌐 Web Interface:** Clean dashboard with live trading signals
- **🔗 REST API:** Full API for integration with other systems
- **📊 Performance Tracking:** Historical predictions and accuracy metrics

## 🏆 Model Performance

- **Training Return:** 5.58% on test data
- **Total Trades:** 65 trades executed
- **Model Size:** 672,578 parameters
- **Architecture:** Hierarchical Reasoning Model (HRM)

## 🔧 API Endpoints

```bash
# Get trading prediction
curl -X POST "https://your-app.railway.app/predict" \
  -H "Content-Type: application/json" \
  -d '{"symbol": "BTC-USD"}'

# Check bot status
curl "https://your-app.railway.app/status"

# View prediction history
curl "https://your-app.railway.app/history"
```

## 🛠️ Technology Stack

- **AI Model:** PyTorch Hierarchical Reasoning Model
- **Backend:** FastAPI + Python
- **Data:** Yahoo Finance API
- **Deployment:** Railway.app + Docker
- **Frontend:** HTML/CSS/JavaScript

## 📊 Supported Cryptocurrencies

- Bitcoin (BTC-USD)
- Ethereum (ETH-USD)
- Binance Coin (BNB-USD)
- And more...

## 🎯 Trading Actions

The bot can predict 7 different trading actions:
- `buy_strong` - Strong buy signal
- `buy_weak` - Weak buy signal  
- `hold` - Hold current position
- `sell_weak` - Weak sell signal
- `sell_strong` - Strong sell signal
- `stop_loss` - Stop loss trigger
- `take_profit` - Take profit signal

## 🔒 Security & Risk Management

- **Paper Trading Mode:** Safe testing environment
- **Position Limits:** Automatic risk management
- **Real-time Monitoring:** Health checks and logging
- **No Financial Advice:** For educational purposes only

## 📈 Model Architecture

```
HRM Configuration:
- Sequence Length: 48 timesteps
- Hidden Size: 128
- Attention Heads: 4
- Reasoning Cycles: H=1, L=1
- Vocabulary: 64 trading tokens
- Parameters: 672,578
```

## 🚀 Deployment

This bot is deployed on Railway.app with:
- **Auto-scaling:** Handles traffic spikes
- **24/7 Uptime:** Continuous operation
- **Health Monitoring:** Automatic restart on failures
- **Environment Variables:** Secure configuration

## ⚠️ Disclaimer

This trading bot is for educational and research purposes only. Cryptocurrency trading involves significant risk. Never invest more than you can afford to lose. Past performance does not guarantee future results.

## 📞 Support

For questions or issues, please check the Railway deployment logs or contact the development team.

---

**Built with ❤️ using HRM (Hierarchical Reasoning Model) and deployed on Railway.app**