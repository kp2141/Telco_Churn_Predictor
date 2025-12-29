#!/usr/bin/env python3
"""
Run script for your existing FastAPI + Gradio application
"""

import uvicorn
import os
import sys

if __name__ == "__main__":
    print("=" * 60)
    print("🚀 STARTING TELCO CHURN PREDICTION APPLICATION")
    print("=" * 60)
    print("\n📊 Using your existing files:")
    print("   • FastAPI App:    src/app/app.py")
    print("   • Inference:      src/serving/inference.py")
    print("   • Models:         mlruns/ directory")
    print("\n🌐 Available Endpoints:")
    print("   • Web Interface:     http://localhost:8000/ui")
    print("   • API Documentation: http://localhost:8000/docs")
    print("   • Health Check:      http://localhost:8000/")
    print("\n🔧 Press Ctrl+C to stop the server")
    print("=" * 60)
    print()

    uvicorn.run(
        "src.app.app:app",
        host="127.0.0.1",
        port=8000,
        reload=True,
        log_level="info"
    )