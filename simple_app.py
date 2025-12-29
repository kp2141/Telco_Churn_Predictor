"""
Simple FastAPI-only application for Telco Churn Prediction - FIXED VERSION
"""

from fastapi import FastAPI
from pydantic import BaseModel
from fastapi.responses import HTMLResponse
from fastapi.middleware.cors import CORSMiddleware
import os
import sys
import logging

# Set up logging
logging.basicConfig(level=logging.DEBUG)
logger = logging.getLogger(__name__)

# Add project root to Python path
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "."))
sys.path.append(project_root)

# Import with error handling
predict_function = None
try:
    from src.serving.inference import predict
    predict_function = predict
    print("✅ Successfully imported inference module")
except ImportError as e:
    print(f"⚠️ Error importing inference module: {e}")
    # Create dummy function for testing
    def dummy_predict(data):
        return "⚠️ Inference module not loaded. Check console."
    predict_function = dummy_predict

# Initialize FastAPI application
app = FastAPI(
    title="Telco Customer Churn Prediction API",
    description="ML API for predicting customer churn",
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc"
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# === HEALTH CHECK ENDPOINT ===
@app.get("/")
def root():
    """Health check endpoint"""
    return {
        "status": "active",
        "service": "Telco Churn Prediction API",
        "version": "1.0.0",
        "endpoints": {
            "api_docs": "/docs",
            "web_ui": "/ui",
            "predict": "/predict",
            "health": "/health"
        }
    }

@app.get("/health")
def health():
    """Detailed health check"""
    mlruns_exists = os.path.exists("mlruns")
    return {
        "status": "healthy" if mlruns_exists else "degraded",
        "mlruns_directory_exists": mlruns_exists,
        "inference_loaded": predict_function is not None
    }

# === REQUEST DATA SCHEMA ===
class CustomerData(BaseModel):
    """Customer data schema"""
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

    class Config:
        extra = "ignore"
# === PREDICTION ENDPOINT ===
@app.post("/predict")
def api_predict(data: CustomerData):
    """Main prediction endpoint"""

    print("=" * 60)
    print("🎯 PREDICTION ENDPOINT CALLED!")
    print(f"📦 Received data: {data.dict()}")
    print("=" * 60)

    try:
        result = predict_function(data.dict())
        print(f"✅ Prediction result: {result}")
        return {
            "prediction": result,
            "status": "success",
            "customer_data": data.dict()
        }
    except Exception as e:
        logger.error(f"❌ Error in prediction: {str(e)}", exc_info=True)
        return {
            "error": str(e),
            "status": "error",
            "customer_data": data.dict()
        }

# === SIMPLE WEB INTERFACE ===
@app.get("/ui", response_class=HTMLResponse)
def simple_ui():
    """Simple HTML form for predictions - COMPLETE VERSION"""
    html_content = """
    <!DOCTYPE html>
    <html>
    <head>
        <title>Telco Churn Predictor</title>
        <style>
            body { font-family: Arial, sans-serif; margin: 40px; background: #f5f5f5; }
            .container { max-width: 1000px; margin: 0 auto; background: white; padding: 30px; border-radius: 10px; box-shadow: 0 2px 10px rgba(0,0,0,0.1); }
            h1 { color: #333; border-bottom: 3px solid #4CAF50; padding-bottom: 10px; }
            .form-group { margin: 15px 0; }
            label { display: block; margin: 5px 0; font-weight: bold; color: #555; }
            select, input { width: 100%; padding: 10px; border: 1px solid #ddd; border-radius: 5px; font-size: 14px; }
            button { background: #4CAF50; color: white; padding: 12px 24px; border: none; border-radius: 5px; cursor: pointer; font-size: 16px; width: 100%; margin: 20px 0; }
            button:hover { background: #45a049; }
            .result { margin: 20px 0; padding: 20px; border-radius: 5px; display: none; }
            .success { background: #d4edda; color: #155724; border: 1px solid #c3e6cb; }
            .warning { background: #fff3cd; color: #856404; border: 1px solid #ffeaa7; }
            .error { background: #f8d7da; color: #721c24; border: 1px solid #f5c6cb; }
            .section { background: #f9f9f9; padding: 20px; margin: 20px 0; border-radius: 5px; }
            .section h2 { margin-top: 0; color: #444; font-size: 18px; }
            .form-row { display: flex; gap: 20px; }
            .form-col { flex: 1; }
        </style>
    </head>
    <body>
        <div class="container">
            <h1>🔮 Telco Customer Churn Predictor</h1>
            <p>Enter customer details to predict churn risk using your trained ML model</p>

            <form id="predictionForm">
                <!-- Demographics Section -->
                <div class="section">
                    <h2>Demographics</h2>
                    <div class="form-row">
                        <div class="form-col">
                            <div class="form-group">
                                <label>Gender:</label>
                                <select name="gender">
                                    <option value="Male">Male</option>
                                    <option value="Female">Female</option>
                                </select>
                            </div>
                        </div>
                        <div class="form-col">
                            <div class="form-group">
                                <label>Partner:</label>
                                <select name="Partner">
                                    <option value="No">No</option>
                                    <option value="Yes">Yes</option>
                                </select>
                            </div>
                        </div>
                        <div class="form-col">
                            <div class="form-group">
                                <label>Dependents:</label>
                                <select name="Dependents">
                                    <option value="No">No</option>
                                    <option value="Yes">Yes</option>
                                </select>
                            </div>
                        </div>
                    </div>
                </div>

                <!-- Services Section -->
                <div class="section">
                    <h2>Core Services</h2>
                    <div class="form-row">
                        <div class="form-col">
                            <div class="form-group">
                                <label>Phone Service:</label>
                                <select name="PhoneService">
                                    <option value="Yes">Yes</option>
                                    <option value="No">No</option>
                                </select>
                            </div>
                        </div>
                        <div class="form-col">
                            <div class="form-group">
                                <label>Multiple Lines:</label>
                                <select name="MultipleLines">
                                    <option value="No">No</option>
                                    <option value="Yes">Yes</option>
                                    <option value="No phone service">No phone service</option>
                                </select>
                            </div>
                        </div>
                        <div class="form-col">
                            <div class="form-group">
                                <label>Internet Service:</label>
                                <select name="InternetService">
                                    <option value="Fiber optic">Fiber optic</option>
                                    <option value="DSL">DSL</option>
                                    <option value="No">No</option>
                                </select>
                            </div>
                        </div>
                    </div>
                </div>

                <!-- Additional Services Section - ADDED -->
                <div class="section">
                    <h2>Additional Services</h2>
                    <div class="form-row">
                        <div class="form-col">
                            <div class="form-group">
                                <label>Online Security:</label>
                                <select name="OnlineSecurity">
                                    <option value="No">No</option>
                                    <option value="Yes">Yes</option>
                                    <option value="No internet service">No internet service</option>
                                </select>
                            </div>
                        </div>
                        <div class="form-col">
                            <div class="form-group">
                                <label>Online Backup:</label>
                                <select name="OnlineBackup">
                                    <option value="No">No</option>
                                    <option value="Yes">Yes</option>
                                    <option value="No internet service">No internet service</option>
                                </select>
                            </div>
                        </div>
                        <div class="form-col">
                            <div class="form-group">
                                <label>Device Protection:</label>
                                <select name="DeviceProtection">
                                    <option value="No">No</option>
                                    <option value="Yes">Yes</option>
                                    <option value="No internet service">No internet service</option>
                                </select>
                            </div>
                        </div>
                    </div>
                    <div class="form-row">
                        <div class="form-col">
                            <div class="form-group">
                                <label>Tech Support:</label>
                                <select name="TechSupport">
                                    <option value="No">No</option>
                                    <option value="Yes">Yes</option>
                                    <option value="No internet service">No internet service</option>
                                </select>
                            </div>
                        </div>
                        <div class="form-col">
                            <div class="form-group">
                                <label>Streaming TV:</label>
                                <select name="StreamingTV">
                                    <option value="No">No</option>
                                    <option value="Yes">Yes</option>
                                    <option value="No internet service">No internet service</option>
                                </select>
                            </div>
                        </div>
                        <div class="form-col">
                            <div class="form-group">
                                <label>Streaming Movies:</label>
                                <select name="StreamingMovies">
                                    <option value="No">No</option>
                                    <option value="Yes">Yes</option>
                                    <option value="No internet service">No internet service</option>
                                </select>
                            </div>
                        </div>
                    </div>
                </div>

                <!-- Contract & Billing Section -->
                <div class="section">
                    <h2>Contract & Billing</h2>
                    <div class="form-row">
                        <div class="form-col">
                            <div class="form-group">
                                <label>Contract:</label>
                                <select name="Contract">
                                    <option value="Month-to-month">Month-to-month</option>
                                    <option value="One year">One year</option>
                                    <option value="Two year">Two year</option>
                                </select>
                            </div>
                        </div>
                        <div class="form-col">
                            <div class="form-group">
                                <label>Paperless Billing:</label>
                                <select name="PaperlessBilling">
                                    <option value="Yes">Yes</option>
                                    <option value="No">No</option>
                                </select>
                            </div>
                        </div>
                        <div class="form-col">
                            <div class="form-group">
                                <label>Payment Method:</label>
                                <select name="PaymentMethod">
                                    <option value="Electronic check">Electronic check</option>
                                    <option value="Mailed check">Mailed check</option>
                                    <option value="Bank transfer (automatic)">Bank transfer (automatic)</option>
                                    <option value="Credit card (automatic)">Credit card (automatic)</option>
                                </select>
                            </div>
                        </div>
                    </div>
                </div>

                <!-- Numeric Values Section -->
                <div class="section">
                    <h2>Numeric Values</h2>
                    <div class="form-row">
                        <div class="form-col">
                            <div class="form-group">
                                <label>Tenure (months):</label>
                                <input type="number" name="tenure" value="1" min="0" max="100" required>
                            </div>
                        </div>
                        <div class="form-col">
                            <div class="form-group">
                                <label>Monthly Charges ($):</label>
                                <input type="number" name="MonthlyCharges" value="85.0" min="0" max="200" step="0.01" required>
                            </div>
                        </div>
                        <div class="form-col">
                            <div class="form-group">
                                <label>Total Charges ($):</label>
                                <input type="number" name="TotalCharges" value="85.0" min="0" max="10000" step="0.01" required>
                            </div>
                        </div>
                    </div>
                </div>

                <button type="submit">🔍 Predict Churn Risk</button>
            </form>

            <div id="result" class="result"></div>

            <!-- Test Buttons -->
            <div class="section">
                <h2>💡 Quick Test Profiles</h2>
                <div style="display: flex; gap: 10px; margin-top: 10px;">
                    <button type="button" onclick="loadHighRiskProfile()" style="background: #ff9800;">High Risk Profile</button>
                    <button type="button" onclick="loadLowRiskProfile()" style="background: #4CAF50;">Low Risk Profile</button>
                    <button type="button" onclick="clearForm()" style="background: #f44336;">Clear Form</button>
                </div>
            </div>

            <div style="margin-top: 30px; padding: 15px; background: #e8f4fd; border-radius: 5px;">
                <h3>📊 About the Model</h3>
                <ul>
                    <li><strong>High churn risk:</strong> Month-to-month contract + Fiber optic + Electronic check + Low tenure</li>
                    <li><strong>Low churn risk:</strong> Two-year contract + DSL + Credit card payment + High tenure</li>
                    <li>The model was trained on Telco customer data using machine learning</li>
                </ul>
            </div>
        </div>

        <script>
            // Form handling
            document.getElementById('predictionForm').addEventListener('submit', async function(e) {
                e.preventDefault();

                console.log('🔄 Form submission started...');

                const formData = new FormData(e.target);
                let data = {};

                // Collect all form data
                for (let [key, value] of formData.entries()) {
                    data[key] = value;
                }

                console.log('📤 Raw form data:', data);

                // Convert numeric fields with validation
                data.tenure = parseInt(data.tenure) || 0;
                data.MonthlyCharges = parseFloat(data.MonthlyCharges) || 0.0;
                data.TotalCharges = parseFloat(data.TotalCharges) || 0.0;

                console.log('📤 Processed data:', data);
                console.log('📤 Data types:', {
                    tenure: typeof data.tenure,
                    MonthlyCharges: typeof data.MonthlyCharges,
                    TotalCharges: typeof data.TotalCharges
                });

                const resultDiv = document.getElementById('result');
                resultDiv.style.display = 'block';
                resultDiv.textContent = '⏳ Predicting...';
                resultDiv.className = 'result';

                try {
                    const response = await fetch('http://localhost:8003/predict', {
                        method: 'POST',
                        headers: {
                            'Content-Type': 'application/json'
                        },
                        body: JSON.stringify(data)
                    });

                    console.log('📥 Response status:', response.status);

                    if (!response.ok) {
                        const errorText = await response.text();
                        console.error('❌ Server error response:', errorText);
                        throw new Error(`HTTP ${response.status}: ${errorText.substring(0, 100)}`);
                    }

                    const result = await response.json();
                    console.log('✅ Success! Response:', result);

                    if (result.status === 'success') {
                        if (result.prediction.includes('LIKELY TO CHURN')) {
                            resultDiv.className = 'result warning';
                        } else {
                            resultDiv.className = 'result success';
                        }
                        resultDiv.innerHTML = `
                            <h3>📊 Prediction Result</h3>
                            <p><strong>${result.prediction}</strong></p>
                            <p><small>Based on customer profile</small></p>
                            <hr>
                            <p><small>Tenure: ${data.tenure} months | Monthly: $${data.MonthlyCharges} | Total: $${data.TotalCharges}</small></p>
                        `;
                    } else {
                        resultDiv.className = 'result error';
                        resultDiv.innerHTML = `
                            <h3>❌ Prediction Error</h3>
                            <p><strong>${result.error || 'Unknown error'}</strong></p>
                            <p>Please check the console for details.</p>
                        `;
                    }
                } catch (error) {
                    console.error('❌ Fetch error details:', error);
                    resultDiv.className = 'result error';
                    resultDiv.innerHTML = `
                        <h3>❌ Request Failed</h3>
                        <p><strong>${error.message}</strong></p>
                        <p>Check if:</p>
                        <ul>
                            <li>Server is running on port 8003</li>
                            <li>All required fields are filled</li>
                            <li>Check browser console (F12) for details</li>
                        </ul>
                    `;
                }
            });

            // Helper functions for testing
            function loadHighRiskProfile() {
                const form = document.getElementById('predictionForm');
                form.gender.value = 'Male';
                form.Partner.value = 'Yes';
                form.Dependents.value = 'No';
                form.PhoneService.value = 'Yes';
                form.MultipleLines.value = 'No';
                form.InternetService.value = 'Fiber optic';
                form.OnlineSecurity.value = 'No';
                form.OnlineBackup.value = 'No';
                form.DeviceProtection.value = 'No';
                form.TechSupport.value = 'No';
                form.StreamingTV.value = 'No';
                form.StreamingMovies.value = 'No';
                form.Contract.value = 'Month-to-month';
                form.PaperlessBilling.value = 'Yes';
                form.PaymentMethod.value = 'Electronic check';
                form.tenure.value = '1';
                form.MonthlyCharges.value = '85.0';
                form.TotalCharges.value = '85.0';
                console.log('✅ Loaded High Risk Profile');
            }

            function loadLowRiskProfile() {
                const form = document.getElementById('predictionForm');
                form.gender.value = 'Female';
                form.Partner.value = 'Yes';
                form.Dependents.value = 'Yes';
                form.PhoneService.value = 'Yes';
                form.MultipleLines.value = 'Yes';
                form.InternetService.value = 'DSL';
                form.OnlineSecurity.value = 'Yes';
                form.OnlineBackup.value = 'Yes';
                form.DeviceProtection.value = 'Yes';
                form.TechSupport.value = 'Yes';
                form.StreamingTV.value = 'Yes';
                form.StreamingMovies.value = 'Yes';
                form.Contract.value = 'Two year';
                form.PaperlessBilling.value = 'No';
                form.PaymentMethod.value = 'Credit card (automatic)';
                form.tenure.value = '60';
                form.MonthlyCharges.value = '45.0';
                form.TotalCharges.value = '2700.0';
                console.log('✅ Loaded Low Risk Profile');
            }

            function clearForm() {
                document.getElementById('predictionForm').reset();
                document.getElementById('result').style.display = 'none';
                console.log('✅ Form cleared');
            }

            // Auto-load high risk profile on page load for testing
            window.onload = function() {
                console.log('🌐 Page loaded. Ready for predictions!');
                // Uncomment to auto-load a test profile
                // loadHighRiskProfile();
            };
        </script>
    </body>
    </html>
    """
    return HTMLResponse(content=html_content)

if __name__ == "__main__":
    import uvicorn
    print("=" * 60)
    print("🚀 Starting FastAPI Server...")
    print("📡 Server URL: http://localhost:8001")
    print("📝 API Docs: http://localhost:8001/docs")
    print("🌐 Web UI: http://localhost:8001/ui")
    print("=" * 60)
    uvicorn.run(app, host="127.0.0.1", port=8003, log_level="info")