import os
import pandas as pd
import numpy as np

def load_and_validate_data(file_path: str) -> pd.DataFrame:
    """
    Defensively loads a CSV dataset and verifies structural requirements 
    to ensure downstream pipeline stability.
    """
    # 1. Verify file existence defensively
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"CRITICAL ERROR: Target data asset not found at: {file_path}")
        
    try:
        print(f"Reading dataset from: {file_path}...")
        df = pd.read_csv(file_path)
    except Exception as e:
        raise IOError(f"CRITICAL ERROR: Failed to parse CSV asset. Underlying trace: {str(e)}")

    # 2. Assert minimum structural requirements
    required_columns = ['Amount', 'Value']
    missing_cols = [col for col in required_columns if col not in df.columns]
    
    if missing_cols:
        raise KeyError(f"DATA INTEGRITY ERROR: Missing critical columns required for risk modeling: {missing_cols}")

    # 3. Defensive Type Coercion
    for col in required_columns:
        if not np.issubdtype(df[col].dtype, np.number):
            print(f"WARNING: Column '{col}' is not numeric. Coercing defensively to float.")
            df[col] = pd.to_numeric(df[col], errors='coerce')

    # 4. Handle Missing Values Defensively
    if df['Amount'].isnull().any():
        print("WARNING: Missing values detected in 'Amount'. Executing fallback median imputation.")
        median_amount = df['Amount'].median()
        df['Amount'] = df['Amount'].fillna(median_amount)

    print(f"Data load verified successfully. Dataframe Shape: {df.shape}")
    return df

if __name__ == "__main__":
    # Test path execution
    try:
        raw_data_path = os.path.join("..", "data", "raw", "data.csv")
        processed_df = load_and_validate_data(raw_data_path)
    except Exception as error:
        print(f"Pipeline Execution Aborted: {error}")
