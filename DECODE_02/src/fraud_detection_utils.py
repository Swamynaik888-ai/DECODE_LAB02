"""
Fraud Detection Utility Functions

This module provides utility functions for the fraud detection pipeline,
including model training, evaluation, and result visualization.
"""

import numpy as np
import pandas as pd
from sklearn.metrics import (
    precision_score, recall_score, roc_auc_score, confusion_matrix,
    classification_report, precision_recall_curve, roc_curve
)


class FraudDetectionEvaluator:
    """
    Comprehensive evaluator for fraud detection models.
    
    Focuses on proper metrics (Precision, Recall, ROC-AUC) rather than accuracy.
    """
    
    @staticmethod
    def evaluate_model(y_true, y_pred, y_pred_proba, model_name="Model"):
        """
        Evaluate a classification model using proper fraud detection metrics.
        
        Parameters:
        -----------
        y_true : array-like
            True labels
        y_pred : array-like
            Predicted labels
        y_pred_proba : array-like
            Predicted probabilities for positive class
        model_name : str
            Name of the model for reporting
            
        Returns:
        --------
        dict : Dictionary containing evaluation metrics
        """
        precision = precision_score(y_true, y_pred, zero_division=0)
        recall = recall_score(y_true, y_pred, zero_division=0)
        roc_auc = roc_auc_score(y_true, y_pred_proba)
        cm = confusion_matrix(y_true, y_pred)
        
        # Calculate additional metrics
        tn, fp, fn, tp = cm.ravel()
        fpr = fp / (fp + tn) if (fp + tn) > 0 else 0
        fnr = fn / (fn + tp) if (fn + tp) > 0 else 0
        
        results = {
            'precision': precision,
            'recall': recall,
            'roc_auc': roc_auc,
            'confusion_matrix': cm,
            'fpr': fpr,
            'fnr': fnr,
            'tp': tp,
            'fp': fp,
            'tn': tn,
            'fn': fn
        }
        
        # Print detailed report
        FraudDetectionEvaluator._print_report(model_name, results)
        
        return results
    
    @staticmethod
    def _print_report(model_name, results):
        """Print detailed evaluation report."""
        print(f"\n{'='*60}")
        print(f"Model: {model_name}")
        print(f"{'='*60}")
        
        print(f"\nKey Metrics:")
        print(f"  Precision: {results['precision']:.4f}")
        print(f"    → When we flag fraud, {results['precision']*100:.2f}% is actually fraudulent")
        print(f"    → False positive rate: {(1-results['precision'])*100:.2f}%")
        
        print(f"\n  Recall: {results['recall']:.4f}")
        print(f"    → We catch {results['recall']*100:.2f}% of actual fraud")
        print(f"    → False negative rate: {(1-results['recall'])*100:.2f}%")
        
        print(f"\n  ROC-AUC: {results['roc_auc']:.4f}")
        print(f"    → Overall discrimination ability between classes")
        
        cm = results['confusion_matrix']
        print(f"\nConfusion Matrix:")
        print(f"  True Negatives:  {cm[0,0]:8d} | False Positives: {cm[0,1]:8d}")
        print(f"  False Negatives: {cm[1,0]:8d} | True Positives:  {cm[1,1]:8d}")
        
        print(f"\nBusiness Impact:")
        print(f"  Missed Fraud: {results['fn']:d} ({results['fnr']*100:.2f}% of actual fraud)")
        print(f"  False Alerts: {results['fp']:d} ({results['fpr']*100:.2f}% of legitimate txns)")
        
        print(f"{'='*60}\n")


class DataLeakageChecker:
    """
    Helper class to verify proper data handling and prevent leakage.
    
    According to the Zero-Leakage Protocol:
    - SMOTE should only be applied within training folds
    - Scalers should be fit only on training data
    - Test data should remain untouched
    """
    
    @staticmethod
    def verify_pipeline_structure(pipeline):
        """
        Verify that the pipeline structure is correct.
        
        Parameters:
        -----------
        pipeline : imblearn.pipeline.Pipeline
            Pipeline to verify
            
        Returns:
        --------
        bool : True if structure is correct
        """
        steps = [name for name, _ in pipeline.steps]
        
        # Check for SMOTE
        if 'smote' not in steps:
            print("⚠️  Warning: SMOTE not found in pipeline")
            return False
        
        # Check that SMOTE comes before classifier
        smote_idx = steps.index('smote')
        clf_idx = len(steps) - 1  # Classifier should be last
        
        if smote_idx >= clf_idx:
            print("⚠️  Warning: SMOTE must come before classifier")
            return False
        
        print("✓ Pipeline structure verified: SMOTE before classifier")
        return True
    
    @staticmethod
    def report_data_splits(X_train, X_test, y_train, y_test):
        """
        Report data split statistics.
        
        Parameters:
        -----------
        X_train, X_test : array-like
            Training and test features
        y_train, y_test : array-like
            Training and test labels
        """
        print(f"\nData Split Report:")
        print(f"  Training samples: {len(X_train)}")
        print(f"    - Legitimate: {(y_train == 0).sum()} ({(y_train == 0).sum()/len(y_train)*100:.2f}%)")
        print(f"    - Fraudulent: {(y_train == 1).sum()} ({(y_train == 1).sum()/len(y_train)*100:.2f}%)")
        
        print(f"\n  Test samples: {len(X_test)}")
        print(f"    - Legitimate: {(y_test == 0).sum()} ({(y_test == 0).sum()/len(y_test)*100:.2f}%)")
        print(f"    - Fraudulent: {(y_test == 1).sum()} ({(y_test == 1).sum()/len(y_test)*100:.2f}%)")


class ModelComparator:
    """Compare multiple models systematically."""
    
    @staticmethod
    def compare_models(models_dict, y_test, predictions_dict):
        """
        Compare multiple models.
        
        Parameters:
        -----------
        models_dict : dict
            Dictionary of {model_name: results}
        y_test : array-like
            True test labels
        predictions_dict : dict
            Dictionary of {model_name: y_pred}
            
        Returns:
        --------
        pd.DataFrame : Comparison table
        """
        comparison_data = []
        
        for model_name, results in models_dict.items():
            comparison_data.append({
                'Model': model_name,
                'Precision': results['precision'],
                'Recall': results['recall'],
                'ROC-AUC': results['roc_auc'],
                'False Positives': results['fp'],
                'False Negatives': results['fn']
            })
        
        df = pd.DataFrame(comparison_data)
        
        print("\n" + "="*80)
        print("MODEL COMPARISON SUMMARY")
        print("="*80)
        print(df.to_string(index=False))
        print("="*80 + "\n")
        
        return df


def demonstrate_zero_leakage():
    """
    Demonstrate why zero-leakage protocol is critical.
    
    Shows the difference between:
    1. ❌ Incorrect: Scaling before train-test split
    2. ✓ Correct: Scaling within cross-validation on training fold only
    """
    print("\n" + "="*70)
    print("ZERO-LEAKAGE PROTOCOL EXPLANATION")
    print("="*70)
    
    print("\n❌ INCORRECT (Data Leakage):")
    print("   1. Scale entire dataset before split")
    print("   2. Split into train/test")
    print("   3. Train model")
    print("   → Test set was scaled using statistics from entire dataset")
    print("   → Test set influenced model training indirectly")
    print("   → Over-optimistic performance estimates")
    
    print("\n✓ CORRECT (Zero Leakage):")
    print("   1. Split into train/test FIRST")
    print("   2. During cross-validation on training data:")
    print("      a. For each fold:")
    print("         - Fit scaler on training fold only")
    print("         - Apply SMOTE on training fold only")
    print("         - Train model on resampled training fold")
    print("         - Evaluate on validation fold")
    print("   3. No information from test set leaks into training")
    print("   → Realistic performance estimates")
    
    print("\n" + "="*70 + "\n")
