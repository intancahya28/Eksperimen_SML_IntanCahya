# automate_IntanCahya.py - Automated preprocessing for Wine Quality dataset
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import os

def load_wine_quality_data():
    """Load Wine Quality dataset from UCI ML Repository"""
    print("Loading Wine Quality dataset from UCI ML Repository...")
    url = "https://archive.ics.uci.edu/ml/machine-learning-databases/wine-quality/winequality-red.csv"
    df = pd.read_csv(url, sep=';')
    print(f"Dataset loaded successfully! Shape: {df.shape}")
    return df

def preprocess_data(df):
    """Preprocess Wine Quality data"""
    print("\nStarting data preprocessing...")
    
    # Create binary target: Good wine (quality > 6) vs Bad wine (quality <= 6)
    df['target'] = (df['quality'] > 6).astype(int)
    
    print(f"Target distribution:")
    print(df['target'].value_counts())
    print("0: Bad Wine (quality <= 6)")
    print("1: Good Wine (quality > 6)")
    
    # Drop original quality column
    df = df.drop('quality', axis=1)
    
    # Separate features and target
    feature_columns = [col for col in df.columns if col != 'target']
    X = df[feature_columns]
    y = df['target']
    
    print(f"\nFeatures: {len(feature_columns)} columns")
    print(f"Feature columns: {feature_columns}")
    
    return X, y, feature_columns

def split_and_scale_data(X, y):
    """Split data and apply feature scaling"""
    print("\nSplitting data into train and test sets...")
    
    # Train-test split with stratification
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    print(f"Train set: {X_train.shape}")
    print(f"Test set: {X_test.shape}")
    print(f"Train target distribution: {y_train.value_counts().to_dict()}")
    print(f"Test target distribution: {y_test.value_counts().to_dict()}")
    
    # Feature scaling
    print("\nApplying StandardScaler...")
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Convert back to DataFrame
    X_train_scaled = pd.DataFrame(X_train_scaled, columns=X.columns)
    X_test_scaled = pd.DataFrame(X_test_scaled, columns=X.columns)
    
    return X_train_scaled, X_test_scaled, y_train, y_test

def save_preprocessed_data(X_train, X_test, y_train, y_test):
    """Save preprocessed data to CSV files"""
    print("\nSaving preprocessed data...")
    
    # Create output directory
    output_dir = "wine_preprocessing"
    os.makedirs(output_dir, exist_ok=True)
    
    # Combine features and target
    train_data = X_train.copy()
    train_data['target'] = y_train.values
    
    test_data = X_test.copy()
    test_data['target'] = y_test.values
    
    # Save to CSV
    train_path = os.path.join(output_dir, "wine_train_preprocessed.csv")
    test_path = os.path.join(output_dir, "wine_test_preprocessed.csv")
    
    train_data.to_csv(train_path, index=False)
    test_data.to_csv(test_path, index=False)
    
    print(f"✓ Train data saved: {train_path} ({train_data.shape})")
    print(f"✓ Test data saved: {test_path} ({test_data.shape})")
    
    # Also save to current directory for MLflow
    train_data.to_csv("wine_train_preprocessed.csv", index=False)
    test_data.to_csv("wine_test_preprocessed.csv", index=False)
    
    print(f"✓ Files also saved in current directory for MLflow")
    
    return train_path, test_path

def main():
    """Main preprocessing pipeline"""
    print("="*60)
    print("AUTOMATED WINE QUALITY DATA PREPROCESSING")
    print("Student: IntanCahya")
    print("Dataset: Wine Quality (UCI ML Repository)")
    print("="*60)
    
    try:
        # Step 1: Load data
        df = load_wine_quality_data()
        
        # Step 2: Preprocess data
        X, y, feature_columns = preprocess_data(df)
        
        # Step 3: Split and scale data
        X_train, X_test, y_train, y_test = split_and_scale_data(X, y)
        
        # Step 4: Save preprocessed data
        train_path, test_path = save_preprocessed_data(X_train, X_test, y_train, y_test)
        
        print("\n" + "="*60)
        print("✓ PREPROCESSING COMPLETED SUCCESSFULLY!")
        print("="*60)
        print(f"Dataset: Wine Quality (Red Wine)")
        print(f"Total samples: {len(X)}")
        print(f"Features: {len(feature_columns)}")
        print(f"Classes: 2 (Binary Classification)")
        print(f"Train samples: {len(X_train)}")
        print(f"Test samples: {len(X_test)}")
        print("\nFiles generated:")
        print(f"  - {train_path}")
        print(f"  - {test_path}")
        print(f"  - wine_train_preprocessed.csv")
        print(f"  - wine_test_preprocessed.csv")
        print("="*60)
        
    except Exception as e:
        print(f"\n❌ ERROR: {str(e)}")
        print("Please check your internet connection and try again.")

if __name__ == "__main__":
    main()