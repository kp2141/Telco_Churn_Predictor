"""
INFERENCE PIPELINE - Updated with Windows path fix
"""

import os
import pandas as pd
import warnings

warnings.filterwarnings('ignore')

print("🔄 Loading MLflow model for inference...")

# Initialize variables
MODEL = None
FEATURE_COLS = []


def _load_model():
    """Load the model - COMPLETE WORKING VERSION"""
    global MODEL, FEATURE_COLS

    print("=" * 60)
    print("🔄 LOADING ML MODEL FROM MLFLOW")

    try:
        import mlflow
        print("✅ MLflow imported successfully")

        # Your specific run ID
        run_id = "cd50a9e364424b7aaab5e0a9286e9efe"

        # Method 1: Try the simplest approach first
        try:
            print("📥 Method 1: Loading with mlflow.pyfunc.load_model()")
            # This is the standard way - MLflow handles everything
            model_uri = f"mlruns/297494157071443007/{run_id}/artifacts/model"
            print(f"   Model URI: {model_uri}")

            MODEL = mlflow.pyfunc.load_model(model_uri)
            print("✅ Model loaded successfully!")

        except Exception as e1:
            print(f"⚠️ Method 1 failed: {str(e1)[:100]}")

            # Method 2: Try with runs:/ syntax
            try:
                print("📥 Method 2: Loading with runs:/ syntax")
                model_uri = f"runs:/{run_id}/model"
                print(f"   Model URI: {model_uri}")

                MODEL = mlflow.pyfunc.load_model(model_uri)
                print("✅ Model loaded with runs:/ syntax!")

            except Exception as e2:
                print(f"⚠️ Method 2 failed: {str(e2)[:100]}")

                # Method 3: Set tracking URI and then load
                try:
                    print("📥 Method 3: Setting tracking URI first")

                    # Set tracking URI to mlruns directory
                    mlruns_path = os.path.abspath("mlruns")
                    print(f"   MLruns path: {mlruns_path}")

                    # For Windows
                    if os.name == 'nt':
                        tracking_uri = "file:///" + mlruns_path.replace('\\', '/')
                    else:
                        tracking_uri = f"file://{mlruns_path}"

                    print(f"   Setting tracking URI: {tracking_uri}")
                    mlflow.set_tracking_uri(tracking_uri)

                    # Now load the model
                    MODEL = mlflow.pyfunc.load_model(f"runs:/{run_id}/model")
                    print("✅ Model loaded after setting tracking URI!")

                except Exception as e3:
                    print(f"❌ All methods failed: {e3}")
                    print("   Last error:", str(e3)[:200])
                    return

        # Now load the feature columns from feature_columns.txt
        print("\n📥 Loading feature columns...")
        try:
            # Path to feature_columns.txt
            feature_file_path = f"mlruns/297494157071443007/{run_id}/artifacts/model/feature_columns.txt"

            if os.path.exists(feature_file_path):
                with open(feature_file_path, 'r') as f:
                    FEATURE_COLS = [line.strip() for line in f.readlines() if line.strip()]
                print(f"✅ Loaded {len(FEATURE_COLS)} feature columns from feature_columns.txt")
                print(f"   First 5 features: {FEATURE_COLS[:5]}")
            else:
                print(f"❌ feature_columns.txt not found at: {feature_file_path}")
                # Create backup feature columns based on your data
                FEATURE_COLS = [
                    'tenure', 'MonthlyCharges', 'TotalCharges',
                    'gender_Male', 'gender_Female',
                    'Partner_Yes', 'Partner_No',
                    'Dependents_Yes', 'Dependents_No',
                    'PhoneService_Yes', 'PhoneService_No',
                    'MultipleLines_No', 'MultipleLines_Yes', 'MultipleLines_No phone service',
                    'InternetService_DSL', 'InternetService_Fiber optic', 'InternetService_No',
                    'OnlineSecurity_No', 'OnlineSecurity_Yes', 'OnlineSecurity_No internet service',
                    'OnlineBackup_No', 'OnlineBackup_Yes', 'OnlineBackup_No internet service',
                    'DeviceProtection_No', 'DeviceProtection_Yes', 'DeviceProtection_No internet service',
                    'TechSupport_No', 'TechSupport_Yes', 'TechSupport_No internet service',
                    'StreamingTV_No', 'StreamingTV_Yes', 'StreamingTV_No internet service',
                    'StreamingMovies_No', 'StreamingMovies_Yes', 'StreamingMovies_No internet service',
                    'Contract_Month-to-month', 'Contract_One year', 'Contract_Two year',
                    'PaperlessBilling_Yes', 'PaperlessBilling_No',
                    'PaymentMethod_Bank transfer (automatic)',
                    'PaymentMethod_Credit card (automatic)',
                    'PaymentMethod_Electronic check',
                    'PaymentMethod_Mailed check'
                ]
                print(f"⚠️ Created {len(FEATURE_COLS)} default feature columns")

        except Exception as e:
            print(f"⚠️ Error loading feature columns: {e}")

        print(f"\n🎉 MODEL LOADING COMPLETE!")
        print(f"   Model type: {type(MODEL)}")
        print(f"   Feature columns: {len(FEATURE_COLS)}")
        print("=" * 60)

    except ImportError:
        print("❌ MLflow not installed. Run: pip install mlflow")
    except Exception as e:
        print(f"❌ Unexpected error: {e}")
        import traceback
        traceback.print_exc()


def predict(input_dict: dict) -> str:
    """Main prediction function"""
    global MODEL, FEATURE_COLS

    print("=" * 60)
    print("🎯 PREDICT FUNCTION CALLED!")

    # Lazy load the model
    if MODEL is None:
        print("🔄 Loading model...")
        _load_model()

    if MODEL is None:
        return "❌ Model not loaded. Check console for errors."

    try:
        # Convert to DataFrame
        import pandas as pd
        df = pd.DataFrame([input_dict])
        print(f"📥 Input data converted to DataFrame")

        # Transform features
        df_processed = _serve_transform(df)
        print(f"📊 Features after transformation: {list(df_processed.columns)}")

        # Make prediction
        print("🤖 Making prediction...")
        prediction = MODEL.predict(df_processed)
        print(f"🤖 Raw prediction result: {prediction}")

        # Get probability if available
        try:
            proba = MODEL.predict_proba(df_processed)
            churn_prob = proba[0][1] if len(proba[0]) > 1 else proba[0]

            if prediction[0] == 1:
                result = f"⚠️ LIKELY TO CHURN (Probability: {churn_prob:.1%})"
            else:
                result = f"✅ NOT LIKELY TO CHURN (Probability: {churn_prob:.1%})"
        except:
            if prediction[0] == 1:
                result = "⚠️ LIKELY TO CHURN"
            else:
                result = "✅ NOT LIKELY TO CHURN"

        print(f"🎯 Final result: {result}")
        print("=" * 60)
        return result

    except Exception as e:
        print(f"❌ Prediction error: {e}")
        import traceback
        traceback.print_exc()
        return f"❌ Prediction error: {str(e)}"

# Don't load automatically - let the app load it when needed
# _load_model()

# Feature transformation mappings
BINARY_MAP = {
    "gender": {"Female": 0, "Male": 1},
    "Partner": {"No": 0, "Yes": 1},
    "Dependents": {"No": 0, "Yes": 1},
    "PhoneService": {"No": 0, "Yes": 1},
    "PaperlessBilling": {"No": 0, "Yes": 1},
}

NUMERIC_COLS = ["tenure", "MonthlyCharges", "TotalCharges"]


def _serve_transform(df: pd.DataFrame) -> pd.DataFrame:
    """Transform data for prediction - MATCHING THE TRAINED MODEL"""
    df = df.copy()

    print(f"🔄 Transforming data. Input shape: {df.shape}")

    # Clean column names
    df.columns = df.columns.str.strip()

    # Convert numeric columns
    numeric_cols = ["tenure", "MonthlyCharges", "TotalCharges"]
    for col in numeric_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors='coerce').fillna(0)

    # ====== CRITICAL: Based on error message, your model expects ======
    # Original categorical columns with label encoding, NOT one-hot encoding

    # Apply label encoding for binary features (as per your model)
    binary_map = {
        "gender": {"Female": 0, "Male": 1},
        "Partner": {"No": 0, "Yes": 1},
        "Dependents": {"No": 0, "Yes": 1},
        "PhoneService": {"No": 0, "Yes": 1},
        "PaperlessBilling": {"No": 0, "Yes": 1},
    }

    for col, mapping in binary_map.items():
        if col in df.columns:
            df[col] = df[col].astype(str).str.strip().map(mapping).fillna(0).astype(int)

    # For SeniorCitizen (mentioned in error but not in your form)
    if "SeniorCitizen" not in df.columns:
        df["SeniorCitizen"] = 0  # Default value

    # One-hot encode only the specific columns that need it (based on error)
    # Your model expects one-hot for these specific columns:
    categorical_to_encode = [
        'MultipleLines', 'InternetService', 'OnlineSecurity', 'OnlineBackup',
        'DeviceProtection', 'TechSupport', 'StreamingTV', 'StreamingMovies',
        'Contract', 'PaymentMethod'
    ]

    for col in categorical_to_encode:
        if col in df.columns:
            dummies = pd.get_dummies(df[col], prefix=col)
            df = pd.concat([df, dummies], axis=1)

    # Drop original categorical columns after encoding
    df = df.drop(columns=categorical_to_encode, errors='ignore')

    # ====== Based on error, model expects THESE EXACT features ======
    expected_features = [
        'gender', 'SeniorCitizen', 'Partner', 'Dependents', 'tenure',
        'PhoneService', 'PaperlessBilling', 'MonthlyCharges', 'TotalCharges',
        'MultipleLines_No phone service', 'MultipleLines_Yes',
        'InternetService_Fiber optic', 'InternetService_No',
        'OnlineSecurity_No internet service', 'OnlineSecurity_Yes',
        'OnlineBackup_No internet service', 'OnlineBackup_Yes',
        'DeviceProtection_No internet service', 'DeviceProtection_Yes',
        'TechSupport_No internet service', 'TechSupport_Yes',
        'StreamingTV_No internet service', 'StreamingTV_Yes',
        'StreamingMovies_No internet service', 'StreamingMovies_Yes',
        'Contract_One year', 'Contract_Two year',
        'PaymentMethod_Credit card (automatic)',
        'PaymentMethod_Electronic check', 'PaymentMethod_Mailed check'
    ]

    print(f"📊 Model expects {len(expected_features)} features")

    # Ensure all expected features exist
    for feature in expected_features:
        if feature not in df.columns:
            df[feature] = 0
            print(f"   Added missing feature: {feature}")

    # Keep only the expected features in the right order
    df = df[expected_features]

    print(f"✅ Transformation complete. Output shape: {df.shape}")
    return df


def predict(input_dict: dict) -> str:
    """Main prediction function"""
    global MODEL, FEATURE_COLS

    # Lazy load the model on first prediction
    if MODEL is None:
        print("🔄 Lazy loading model...")
        _load_model()

    if MODEL is None:
        return "❌ Model not loaded. Please train the model first with: python scripts/run_pipeline.py"

    try:
        # Convert to DataFrame
        df = pd.DataFrame([input_dict])

        # Transform features
        df_processed = _serve_transform(df)

        # Make prediction
        prediction = MODEL.predict(df_processed)

        # Handle different prediction formats
        if hasattr(prediction, '__len__') and len(prediction) > 0:
            pred_value = prediction[0]
        else:
            pred_value = prediction

        # Try to get probability
        try:
            proba = MODEL.predict_proba(df_processed)
            if hasattr(proba, '__len__') and len(proba) > 0:
                churn_prob = proba[0][1] if len(proba[0]) > 1 else proba[0]
            else:
                churn_prob = proba

            if pred_value == 1:
                return f"⚠️ LIKELY TO CHURN (Probability: {churn_prob:.1%})"
            else:
                return f"✅ NOT LIKELY TO CHURN (Probability: {churn_prob:.1%})"

        except (AttributeError, IndexError):
            # Fallback if predict_proba not available
            if pred_value == 1:
                return "⚠️ LIKELY TO CHURN"
            else:
                return "✅ NOT LIKELY TO CHURN"

    except Exception as e:
        return f"❌ Prediction error: {str(e)}"