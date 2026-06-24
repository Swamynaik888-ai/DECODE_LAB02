"""
Dataset Preparation Script

This script helps verify and prepare the Credit Card Fraud Detection dataset.
Download the dataset from Kaggle: https://www.kaggle.com/mlg-ulb/creditcardfraud
"""

import os
import pandas as pd
from pathlib import Path


def check_dataset():
    """Check if dataset exists and is valid."""
    data_path = Path(__file__).parent.parent / 'data' / 'creditcard.csv'
    
    print("Dataset Verification")
    print("=" * 60)
    
    if not data_path.exists():
        print(f"❌ Dataset not found at: {data_path}")
        print("\nTo proceed:")
        print("1. Download from: https://www.kaggle.com/mlg-ulb/creditcardfraud")
        print("2. Extract creditcard.csv")
        print(f"3. Place in: data/ folder")
        return False
    
    try:
        df = pd.read_csv(data_path)
        print(f"✓ Dataset found at: {data_path}")
        print(f"✓ Shape: {df.shape}")
        print(f"✓ Columns: {df.shape[1]} features")
        print(f"✓ Rows: {df.shape[0]:,} transactions")
        
        # Check class distribution
        fraud_count = (df['Class'] == 1).sum()
        legit_count = (df['Class'] == 0).sum()
        fraud_pct = fraud_count / len(df) * 100
        
        print(f"\nClass Distribution:")
        print(f"  Legitimate: {legit_count:,} ({100-fraud_pct:.2f}%)")
        print(f"  Fraudulent: {fraud_count:,} ({fraud_pct:.2f}%)")
        
        # Check for missing values
        missing = df.isnull().sum().sum()
        print(f"\nData Quality:")
        print(f"  Missing values: {missing}")
        
        if missing == 0:
            print("  ✓ No missing values")
        
        print("\n" + "=" * 60)
        print("✓ Dataset is ready!")
        return True
        
    except Exception as e:
        print(f"❌ Error reading dataset: {e}")
        return False


def create_data_directory():
    """Create data directory if it doesn't exist."""
    data_dir = Path(__file__).parent.parent / 'data'
    data_dir.mkdir(exist_ok=True)
    print(f"✓ Data directory ready: {data_dir}")


def main():
    """Main verification routine."""
    print("\nFraud Detection Pipeline - Dataset Setup\n")
    
    create_data_directory()
    print()
    check_dataset()


if __name__ == '__main__':
    main()
