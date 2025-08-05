#!/usr/bin/env python3
"""
Quick deployment script for Railway
"""

import os
import shutil
import subprocess
import sys

def prepare_deployment():
    """Prepare files for Railway deployment"""
    
    print("🚀 Preparing HRM Crypto Bot for Railway Deployment")
    print("=" * 60)
    
    # Check if we're in the right directory
    if not os.path.exists("railway_app.py"):
        print("❌ Please run this from the railway_deployment folder")
        return False
    
    # Check required files
    required_files = [
        "crypto_trading_adapter.py",
        "tradingview_data.py", 
        "smart_money_concepts.py",
        "train_crypto_trader.py",
        "models/crypto_hrm_model.pth"
    ]
    
    missing_files = []
    for file in required_files:
        if not os.path.exists(file):
            missing_files.append(file)
    
    if missing_files:
        print("❌ Missing required files:")
        for file in missing_files:
            print(f"   - {file}")
        print("\nRun the copy commands from deploy_guide.md first!")
        return False
    
    print("✅ All required files present")
    
    # Check model file
    model_path = "models/crypto_hrm_model.pth"
    model_size = os.path.getsize(model_path) / (1024 * 1024)
    print(f"📦 Model file: {model_size:.2f} MB")
    
    # Test import of key modules
    try:
        sys.path.append(".")
        import crypto_trading_adapter
        import tradingview_data
        print("✅ Core modules import successfully")
    except ImportError as e:
        print(f"❌ Import error: {e}")
        return False
    
    print("\n🎯 Ready for Railway deployment!")
    print("\nNext steps:")
    print("1. Push this folder to GitHub")
    print("2. Connect to Railway.app")
    print("3. Deploy from GitHub repo")
    print("4. Set environment variables")
    print("5. Access your bot at the Railway URL")
    
    return True

def test_local():
    """Test the app locally before deployment"""
    
    print("\n🧪 Testing app locally...")
    
    try:
        # Try to import and run basic checks
        import railway_app
        print("✅ Railway app imports successfully")
        
        # Test bot initialization
        import asyncio
        result = asyncio.run(railway_app.initialize_bot())
        
        if result:
            print("✅ Bot initializes successfully")
            print("🎉 Ready for Railway deployment!")
        else:
            print("❌ Bot initialization failed")
            
    except Exception as e:
        print(f"❌ Local test failed: {e}")
        return False
    
    return True

if __name__ == "__main__":
    if prepare_deployment():
        
        # Ask if user wants to test locally
        test = input("\nTest locally before deployment? (y/n): ").lower().strip()
        
        if test == 'y':
            test_local()
        
        print(f"\n🚀 Deployment folder ready!")
        print(f"📁 Location: {os.getcwd()}")
        print(f"🌐 Follow deploy_guide.md for Railway deployment steps")