# from fastapi import FastAPI
# from pydantic import BaseModel
# import gradio as gr
# import os
# import sys
#
# # Ensure we can import from src/serving when running "uvicorn src.app.app:app"
# sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
#
# from src.serving.inference import predict  # our single source of truth for inference
#
# app = FastAPI()
#
# @app.get("/")
# def root():
#     return {"status": "ok"}
#
# # Request schema (same fields you collect in the UI)
# class CustomerData(BaseModel):
#     gender: str
#     Partner: str
#     Dependents: str
#     PhoneService: str
#     MultipleLines: str
#     InternetService: str
#     OnlineSecurity: str
#     OnlineBackup: str
#     DeviceProtection: str
#     TechSupport: str
#     StreamingTV: str
#     StreamingMovies: str
#     Contract: str
#     PaperlessBilling: str
#     PaymentMethod: str
#     tenure: int
#     MonthlyCharges: float
#     TotalCharges: float
#
# @app.post("/predict")
# def api_predict(data: CustomerData):
#     try:
#         out = predict(data.dict())
#         return {"prediction": out}
#     except Exception as e:
#         return {"error": str(e)}
#
# # --- Gradio UI wrappers the same predict() ---
# def gradio_interface(
#     gender, Partner, Dependents, PhoneService, MultipleLines,
#     InternetService, OnlineSecurity, OnlineBackup, DeviceProtection,
#     TechSupport, StreamingTV, StreamingMovies, Contract,
#     PaperlessBilling, PaymentMethod, tenure, MonthlyCharges, TotalCharges
# ):
#     payload = {
#         "gender": gender,
#         "Partner": Partner,
#         "Dependents": Dependents,
#         "PhoneService": PhoneService,
#         "MultipleLines": MultipleLines,
#         "InternetService": InternetService,
#         "OnlineSecurity": OnlineSecurity,
#         "OnlineBackup": OnlineBackup,
#         "DeviceProtection": DeviceProtection,
#         "TechSupport": TechSupport,
#         "StreamingTV": StreamingTV,
#         "StreamingMovies": StreamingMovies,
#         "Contract": Contract,
#         "PaperlessBilling": PaperlessBilling,
#         "PaymentMethod": PaymentMethod,
#         "tenure": int(tenure),
#         "MonthlyCharges": float(MonthlyCharges),
#         "TotalCharges": float(TotalCharges),
#     }
#     out = predict(payload)
#     return str(out)
#
# demo = gr.Interface(
#     fn=gradio_interface,
#     inputs=[
#         gr.Dropdown(["Male", "Female"], label="Gender"),
#         gr.Dropdown(["Yes", "No"], label="Partner"),
#         gr.Dropdown(["Yes", "No"], label="Dependents"),
#         gr.Dropdown(["Yes", "No"], label="Phone Service"),
#         gr.Dropdown(["Yes", "No", "No phone service"], label="Multiple Lines"),
#         gr.Dropdown(["DSL", "Fiber optic", "No"], label="Internet Service"),
#         gr.Dropdown(["Yes", "No", "No internet service"], label="Online Security"),
#         gr.Dropdown(["Yes", "No", "No internet service"], label="Online Backup"),
#         gr.Dropdown(["Yes", "No", "No internet service"], label="Device Protection"),
#         gr.Dropdown(["Yes", "No", "No internet service"], label="Tech Support"),
#         gr.Dropdown(["Yes", "No", "No internet service"], label="Streaming TV"),
#         gr.Dropdown(["Yes", "No", "No internet service"], label="Streaming Movies"),
#         gr.Dropdown(["Month-to-month", "One year", "Two year"], label="Contract"),
#         gr.Dropdown(["Yes", "No"], label="Paperless Billing"),
#         gr.Dropdown(
#             ["Electronic check", "Mailed check",
#              "Bank transfer (automatic)", "Credit card (automatic)"],
#             label="Payment Method"
#         ),
#         gr.Number(label="Tenure (months)"),
#         gr.Number(label="Monthly Charges"),
#         gr.Number(label="Total Charges"),
#     ],
#     outputs="text",
#     title="Telco Churn Predictor",
#     description="Fill in the customer details to get a churn prediction.",
# )
#
# app = gr.mount_gradio_app(app, demo, path="/ui")

"""
FASTAPI + GRADIO SERVING APPLICATION
Using existing inference.py and MLflow models
"""

from fastapi import FastAPI
from pydantic import BaseModel
import gradio as gr
import os
import sys

# Add project root to Python path to import from src
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
sys.path.append(project_root)

try:
    from src.serving.inference import predict

    print("✅ Successfully imported inference module from src/serving/inference.py")
except ImportError as e:
    print(f"❌ Error importing inference module: {e}")
    print("⚠️ Make sure src/serving/inference.py exists")


    # Create dummy function for testing
    def predict(data):
        return "⚠️ Inference module not loaded. Check console for errors."

# Initialize FastAPI application
app = FastAPI(
    title="Telco Customer Churn Prediction API",
    description="ML API for predicting customer churn in telecom industry",
    version="1.0.0"
)


# === HEALTH CHECK ENDPOINT ===
@app.get("/")
def root():
    """Health check endpoint"""
    return {
        "status": "ok",
        "service": "Telco Churn Prediction API",
        "version": "1.0.0",
        "endpoints": {
            "api_docs": "/docs",
            "web_ui": "/ui",
            "predict": "/predict"
        }
    }


# === REQUEST DATA SCHEMA ===
class CustomerData(BaseModel):
    """Customer data schema for churn prediction"""
    gender: str
    Partner: str
    Dependents: str
    PhoneService: str
    MultipleLines: str
    InternetService: str
    OnlineSecurity: str
    OnlineBackup: str
    DeviceProtection: str
    TechSupport: str
    StreamingTV: str
    StreamingMovies: str
    Contract: str
    PaperlessBilling: str
    PaymentMethod: str
    tenure: int
    MonthlyCharges: float
    TotalCharges: float


# === MAIN PREDICTION API ENDPOINT ===
@app.post("/predict")
def api_predict(data: CustomerData):
    """Main prediction endpoint"""
    try:
        result = predict(data.dict())
        return {
            "prediction": result,
            "status": "success",
            "input_data": data.dict()
        }
    except Exception as e:
        return {
            "error": str(e),
            "status": "error"
        }


# === GRADIO WEB INTERFACE ===
def gradio_interface(
        gender, Partner, Dependents, PhoneService, MultipleLines,
        InternetService, OnlineSecurity, OnlineBackup, DeviceProtection,
        TechSupport, StreamingTV, StreamingMovies, Contract,
        PaperlessBilling, PaymentMethod, tenure, MonthlyCharges, TotalCharges
):
    """Gradio interface function"""
    data = {
        "gender": gender,
        "Partner": Partner,
        "Dependents": Dependents,
        "PhoneService": PhoneService,
        "MultipleLines": MultipleLines,
        "InternetService": InternetService,
        "OnlineSecurity": OnlineSecurity,
        "OnlineBackup": OnlineBackup,
        "DeviceProtection": DeviceProtection,
        "TechSupport": TechSupport,
        "StreamingTV": StreamingTV,
        "StreamingMovies": StreamingMovies,
        "Contract": Contract,
        "PaperlessBilling": PaperlessBilling,
        "PaymentMethod": PaymentMethod,
        "tenure": int(tenure),
        "MonthlyCharges": float(MonthlyCharges),
        "TotalCharges": float(TotalCharges),
    }

    result = predict(data)
    return str(result)


# === GRADIO UI CONFIGURATION ===
demo = gr.Interface(
    fn=gradio_interface,
    inputs=[
        # Demographics
        gr.Dropdown(["Male", "Female"], label="Gender", value="Male"),
        gr.Dropdown(["Yes", "No"], label="Partner", value="No"),
        gr.Dropdown(["Yes", "No"], label="Dependents", value="No"),

        # Phone services
        gr.Dropdown(["Yes", "No"], label="Phone Service", value="Yes"),
        gr.Dropdown(["Yes", "No", "No phone service"], label="Multiple Lines", value="No"),

        # Internet services
        gr.Dropdown(["DSL", "Fiber optic", "No"], label="Internet Service", value="Fiber optic"),
        gr.Dropdown(["Yes", "No", "No internet service"], label="Online Security", value="No"),
        gr.Dropdown(["Yes", "No", "No internet service"], label="Online Backup", value="No"),
        gr.Dropdown(["Yes", "No", "No internet service"], label="Device Protection", value="No"),
        gr.Dropdown(["Yes", "No", "No internet service"], label="Tech Support", value="No"),
        gr.Dropdown(["Yes", "No", "No internet service"], label="Streaming TV", value="Yes"),
        gr.Dropdown(["Yes", "No", "No internet service"], label="Streaming Movies", value="Yes"),

        # Contract and billing
        gr.Dropdown(["Month-to-month", "One year", "Two year"], label="Contract", value="Month-to-month"),
        gr.Dropdown(["Yes", "No"], label="Paperless Billing", value="Yes"),
        gr.Dropdown([
            "Electronic check", "Mailed check",
            "Bank transfer (automatic)", "Credit card (automatic)"
        ], label="Payment Method", value="Electronic check"),

        # Numeric features
        gr.Number(label="Tenure (months)", value=1, minimum=0, maximum=100),
        gr.Number(label="Monthly Charges ($)", value=85.0, minimum=0, maximum=200),
        gr.Number(label="Total Charges ($)", value=85.0, minimum=0, maximum=10000),
    ],
    outputs=gr.Textbox(label="Churn Prediction", lines=3),
    title="🔮 Telco Customer Churn Predictor",
    description="""
    **Predict customer churn probability using your trained ML model**

    This application uses the model trained by your pipeline.
    """,
    examples=[
        # High churn risk example
        ["Female", "No", "No", "Yes", "No", "Fiber optic", "No", "No", "No",
         "No", "Yes", "Yes", "Month-to-month", "Yes", "Electronic check",
         1, 85.0, 85.0],
        # Low churn risk example
        ["Male", "Yes", "Yes", "Yes", "Yes", "DSL", "Yes", "Yes", "Yes",
         "Yes", "No", "No", "Two year", "No", "Credit card (automatic)",
         60, 45.0, 2700.0]
    ],
    theme="soft"
)

# === MOUNT GRADIO UI INTO FASTAPI ===
app = gr.mount_gradio_app(app, demo, path="/ui")

# Development check
if __name__ == "__main__":
    print("This file should be run with uvicorn, not directly.")
    print("Usage: uvicorn src.app.app:app --reload")

