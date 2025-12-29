import pandas as pd
from typing import Tuple, List
import numpy as np


def validate_telco_data(df: pd.DataFrame) -> Tuple[bool, List[str]]:
    """
    Simple data validation without Great Expectations.
    Returns (is_valid, list_of_failed_checks)
    """
    print("🔍 Validating data quality...")

    failed_checks = []
    warnings = []

    # ====== CRITICAL CHECKS ======

    # 1. Check required columns
    required_columns = [
        "customerID", "gender", "SeniorCitizen", "Partner", "Dependents",
        "tenure", "PhoneService", "MultipleLines", "InternetService",
        "OnlineSecurity", "OnlineBackup", "DeviceProtection", "TechSupport",
        "StreamingTV", "StreamingMovies", "Contract", "PaperlessBilling",
        "PaymentMethod", "MonthlyCharges", "TotalCharges", "Churn"
    ]

    missing_columns = [col for col in required_columns if col not in df.columns]
    if missing_columns:
        failed_checks.append(f"Missing columns: {missing_columns}")
    else:
        print("   ✅ All required columns present")

    # 2. Check for nulls in critical columns
    critical_columns = ["customerID", "tenure", "MonthlyCharges", "Churn"]
    for col in critical_columns:
        if col in df.columns:
            null_count = df[col].isnull().sum()
            if null_count > 0:
                failed_checks.append(f"{null_count} null values in {col}")
            else:
                print(f"   ✅ No null values in {col}")

    # 3. Check for duplicate customer IDs
    if "customerID" in df.columns:
        duplicate_count = df["customerID"].duplicated().sum()
        if duplicate_count > 0:
            failed_checks.append(f"{duplicate_count} duplicate customer IDs")
        else:
            print("   ✅ No duplicate customer IDs")

    # ====== DATA QUALITY CHECKS (Warnings) ======

    # 4. Check TotalCharges data type
    if "TotalCharges" in df.columns:
        if df["TotalCharges"].dtype not in ['int64', 'float64']:
            # Try to convert to numeric
            try:
                # Replace empty strings
                df["TotalCharges"] = df["TotalCharges"].replace(' ', np.nan)
                # Convert to numeric
                df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors='coerce')
                non_numeric_count = df["TotalCharges"].isna().sum()
                if non_numeric_count > 0:
                    warnings.append(f"{non_numeric_count} non-numeric values in TotalCharges")
            except Exception as e:
                warnings.append(f"Could not convert TotalCharges: {str(e)}")

    # 5. Check value ranges
    if "tenure" in df.columns:
        out_of_range = df[(df["tenure"] < 0) | (df["tenure"] > 120)].shape[0]
        if out_of_range > 0:
            warnings.append(f"{out_of_range} tenure values outside 0-120 range")

    if "MonthlyCharges" in df.columns:
        out_of_range = df[(df["MonthlyCharges"] < 0) | (df["MonthlyCharges"] > 200)].shape[0]
        if out_of_range > 0:
            warnings.append(f"{out_of_range} MonthlyCharges values outside 0-200 range")

    # 6. Check categorical values
    categorical_checks = {
        "gender": ["Male", "Female"],
        "Partner": ["Yes", "No"],
        "Dependents": ["Yes", "No"],
        "PhoneService": ["Yes", "No"],
        "Contract": ["Month-to-month", "One year", "Two year"]
    }

    for col, valid_values in categorical_checks.items():
        if col in df.columns:
            unique_values = df[col].dropna().unique()
            invalid_values = [v for v in unique_values if v not in valid_values]
            if invalid_values:
                warnings.append(f"Unexpected values in {col}: {invalid_values[:3]}")

    # ====== SUMMARY ======

    # Print warnings
    for warning in warnings:
        print(f"   ⚠️  {warning}")

    # Print failed checks
    if failed_checks:
        print("❌ Data validation failed")
        for check in failed_checks[:3]:  # Show first 3
            print(f"   - {check}")
        if len(failed_checks) > 3:
            print(f"   ... and {len(failed_checks) - 3} more issues")
        return False, failed_checks
    else:
        if warnings:
            print(f"✅ Data validation passed with {len(warnings)} warnings")
        else:
            print("✅ Data validation passed")
        return True, warnings  # Return warnings instead of empty list