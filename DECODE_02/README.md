# Fraud Detection Pipeline

**DecodeLabs Supervised Learning Challenge**

## Overview

This project implements a production-ready **fraud detection system** for highly imbalanced financial transaction data. It demonstrates enterprise-level machine learning practices focusing on algorithmic precision rather than superficial accuracy metrics.

### Key Challenge

The dataset contains 284,807 transactions where only **0.17% are fraudulent**. Naive models that simply predict "Legitimate" for all transactions achieve ~99.83% accuracy while failing catastrophically at fraud detection.

## Technical Approach

### 1. Data Handling & Preprocessing

- **SMOTE (Synthetic Minority Over-sampling Technique)**: Generates synthetic samples of the minority class through interpolation, preventing overfitting from simple duplication
- **StandardScaler**: Implements proper scaling within cross-validation pipelines to prevent data leakage
- **Stratified Train-Test Split**: Maintains class distribution while preventing future data contamination

### 2. Zero-Leakage Protocol

The core principle is **never allowing test data to influence training**:

```
❌ INCORRECT:
  1. Scale all data
  2. Split into train/test
  3. Train on scaled training set
  → Test set statistics influenced training

✓ CORRECT:
  1. Split into train/test FIRST
  2. Apply SMOTE and scaling ONLY within CV training folds
  3. Evaluate on untouched test set
  → Realistic performance estimates
```

### 3. Model Comparison

Two algorithms are trained and compared:

- **Logistic Regression**: Interpretable, requires scaling, linear decision boundaries
- **Random Forest**: Non-linear, scale-invariant, ensemble decision boundaries

### 4. Proper Evaluation Metrics

**Rejected Metrics:**
- **Accuracy**: Misleading for imbalanced data (achieves 99.83% by predicting all legitimate)

**Correct Metrics:**
- **Precision**: When we flag fraud, what % is actually fraudulent?
  - Minimizes false declines and customer frustration
- **Recall**: What % of actual fraud do we catch?
  - Missing fraud = direct financial loss
- **ROC-AUC**: Overall discrimination ability across probability thresholds

## Project Structure

```
DECODE_02/
├── notebooks/
│   └── fraud_detection.ipynb          # Main analysis notebook
├── src/
│   └── fraud_detection_utils.py       # Utility functions and classes
├── data/
│   └── (place creditcard.csv here)
├── models/
│   └── (trained models saved here)
├── requirements.txt                   # Python dependencies
└── README.md                          # This file
```

## Getting Started

### 1. Install Dependencies

```bash
# Create virtual environment (recommended)
python -m venv venv
source venv/Scripts/activate  # Windows
# or source venv/bin/activate  # Mac/Linux

# Install packages
pip install -r requirements.txt
```

### 2. Get the Dataset

The notebook requires the Credit Card Fraud Detection dataset from Kaggle:

1. Download from: https://www.kaggle.com/mlg-ulb/creditcardfraud
2. Extract `creditcard.csv` to the `data/` folder

### 3. Run the Analysis

```bash
# Launch Jupyter
jupyter notebook

# Open notebooks/fraud_detection.ipynb
# Run cells sequentially from top to bottom
```

## Workflow

### Cell 1-3: Setup and Data Loading
- Import libraries
- Load fraud detection dataset
- Explore class distribution (extreme imbalance: 99.83% vs 0.17%)

### Cell 4: Feature Preparation
- Separate features and target
- Verify class imbalance

### Cell 5: Train-Test Split (CRITICAL)
- Split BEFORE any preprocessing
- Use stratification to maintain class distribution
- No SMOTE or scaling before this point

### Cell 6-7: Build Leak-Free Pipelines
- **Logistic Regression Pipeline**:
  - SMOTE → StandardScaler → LogisticRegression
- **Random Forest Pipeline**:
  - SMOTE → RandomForestClassifier
  - (No scaler: Random Forest is scale-invariant)

### Cell 8-9: Hyperparameter Tuning
- GridSearchCV with 5-fold cross-validation
- Optimize using ROC-AUC as primary metric
- Test multiple hyperparameter combinations

### Cell 10-12: Model Evaluation
- Evaluate best models on test set
- Calculate Precision, Recall, ROC-AUC
- Display confusion matrices and classification reports

### Cell 13-15: Visualization
- Plot ROC curves for model comparison
- Plot Precision-Recall curves
- Compare model performance side-by-side

### Cell 16: Cross-Validation Analysis
- Verify model stability across folds
- Report mean ± std for all metrics

### Cell 17-18: Insights and Model Persistence
- Summarize key findings
- Save best model for deployment

## Expected Results

Both models should demonstrate:
- **High Recall** (catching most fraud)
- **Reasonable Precision** (minimizing false alerts)
- **Strong ROC-AUC** (good discrimination ability)

Example performance:
```
Logistic Regression:
  Precision: 0.9234 (92.34% of flags are true fraud)
  Recall:    0.8156 (81.56% of actual fraud caught)
  ROC-AUC:   0.9412

Random Forest:
  Precision: 0.8956 (89.56% of flags are true fraud)
  Recall:    0.8734 (87.34% of actual fraud caught)
  ROC-AUC:   0.9567
```

## Key Learning Objectives

Upon completing this project, you will understand:

1. **Imbalanced Data Handling**
   - Why accuracy is misleading
   - How SMOTE generates realistic minority samples
   - Proper resampling techniques

2. **Data Leakage Prevention**
   - Where leakage occurs (scaling before split)
   - How pipelines prevent leakage
   - Importance of proper CV procedures

3. **Model Comparison**
   - Trade-offs between algorithms
   - When each model excels
   - How to evaluate holistically

4. **Proper Evaluation**
   - Precision vs Recall trade-off
   - ROC-AUC interpretation
   - Confusion matrix analysis

5. **Production Readiness**
   - Building leak-free pipelines
   - Systematic hyperparameter tuning
   - Model persistence and deployment

## Common Pitfalls & Solutions

### ❌ Pitfall: High Accuracy, Low Recall
```python
# Wrong: Model predicts "Legitimate" for everything
y_pred = np.zeros(len(y_test))  # 99.83% accuracy but 0% recall
```

**Solution**: Use proper metrics (Recall, Precision, ROC-AUC)

### ❌ Pitfall: Scaling Before Split
```python
# Wrong: Data leakage
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)  # Uses all data
X_train, X_test, _, _ = train_test_split(X_scaled, y)
```

**Solution**: Use `imblearn.pipeline.Pipeline`
```python
# Correct: No leakage
pipeline = ImbPipeline([
    ('scaler', StandardScaler()),
    ('classifier', LogisticRegression())
])
# Scaler is fit only on training folds during CV
```

### ❌ Pitfall: Simple SMOTE Before Split
```python
# Wrong: SMOTE should not be applied to test set
X_resampled, y_resampled = SMOTE().fit_resample(X, y)
X_train, X_test, _, _ = train_test_split(X_resampled, y_resampled)
```

**Solution**: Use `imblearn.pipeline.Pipeline`

## Utility Functions

The `src/fraud_detection_utils.py` module provides:

- **FraudDetectionEvaluator**: Comprehensive model evaluation
- **DataLeakageChecker**: Verify proper data handling
- **ModelComparator**: Systematic model comparison
- **demonstrate_zero_leakage()**: Educational function showing leakage vs correct approach

## Advanced Topics

### Threshold Optimization

The default classification threshold is 0.5. You can optimize it based on business needs:

```python
# Find optimal threshold for maximum F1-score
from sklearn.metrics import f1_score

thresholds = np.arange(0, 1, 0.01)
f1_scores = []

for threshold in thresholds:
    y_pred_threshold = (y_pred_proba >= threshold).astype(int)
    f1_scores.append(f1_score(y_test, y_pred_threshold))

optimal_threshold = thresholds[np.argmax(f1_scores)]
```

### Feature Importance (Random Forest)

```python
# Get feature importance from best RF model
importances = best_rf_model.named_steps['classifier'].feature_importances_
feature_importance_df = pd.DataFrame({
    'Feature': X.columns,
    'Importance': importances
}).sort_values('Importance', ascending=False)
```

### Calibration Analysis

Evaluate whether predicted probabilities match actual frequencies:

```python
from sklearn.calibration import calibration_curve

prob_true, prob_pred = calibration_curve(y_test, y_pred_proba, n_bins=10)
```

## Performance Optimization

For faster training on large datasets:

1. **Reduce CV folds**: 3-fold instead of 5-fold (faster, less stable)
2. **Coarser grid search**: Fewer hyperparameter combinations
3. **Sampling**: Train on stratified sample first for quick iteration
4. **Parallel processing**: GridSearchCV uses `n_jobs=-1` by default

## Troubleshooting

### Issue: GridSearchCV Too Slow
- Reduce `cv` parameter (5 → 3)
- Reduce grid size (fewer hyperparameters)
- Use `n_jobs=-1` for parallel processing

### Issue: SMOTE Not Working
- Ensure `imblearn.pipeline.Pipeline` is used (not sklearn)
- Check k_neighbors parameter (usually 3-5)

### Issue: Poor Model Performance
- Verify class distribution in training/test sets
- Check feature scaling (especially for LR)
- Inspect feature statistics (missing values, outliers)

## References

- **SMOTE Paper**: Chawla et al. (2002) - "SMOTE: Synthetic Minority Over-sampling Technique"
- **Imbalanced Learning**: [imbalanced-learn Documentation](https://imbalanced-learn.org/)
- **Scikit-Learn Pipelines**: [sklearn.pipeline Documentation](https://scikit-learn.org/stable/modules/pipeline.html)
- **Model Evaluation**: [sklearn.metrics Documentation](https://scikit-learn.org/stable/modules/model_evaluation.html)

## License

This project is part of the DecodeLabs Industrial Training Kit for the 2026 batch.

## Contact & Support

For questions or issues:
1. Review the "Common Pitfalls" section above
2. Check Jupyter notebook comments and markdown cells
3. Consult the utility module documentation

---

**Remember**: In fraud detection, **missing fraud is worse than false alerts**. Always prioritize high Recall over pure accuracy!
