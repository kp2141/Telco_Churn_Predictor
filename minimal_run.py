# test_app.py
from fastapi import FastAPI

app = FastAPI()

@app.get("/")
def read_root():
    return {"message": "Hello"}

@app.post("/predict")
def predict():
    print("🎯 PREDICT ENDPOINT HIT!")
    return {"status": "success", "message": "Endpoint hit!"}