#!/usr/bin/env python3
"""
Run the simple FastAPI application
"""

import uvicorn

if __name__ == "__main__":
    print("=" * 60)
    print("🚀 STARTING TELCO CHURN PREDICTION API")
    print("=" * 60)
    print("\n📊 Using:")
    print("   • FastAPI App:    simple_app.py")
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
        "simple_app:app",
        host="127.0.0.1",
        port=8003,
        reload=True,
        log_level="info"
    )