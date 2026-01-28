import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import StackingClassifier
from sklearn.metrics import accuracy_score, confusion_matrix
import joblib
import warnings
warnings.filterwarnings('ignore')

print("="*60)
print("LOAN APPROVAL STACKING MODEL - TRAINING SCRIPT")
print("="*60)

# Load the dataset
loan = pd.read_csv("loan.csv")
print(f"\n✓ Original shape of loan DataFrame: {loan.shape}")

# Drop Loan_ID column
loan = loan.drop('Loan_ID', axis=1)

# Remove rows with missing Credit_History
loan = loan.dropna(subset=['Credit_History'])
print(f"✓ Shape after dropping Loan_ID and missing Credit_History: {loan.shape}")

# Process Dependents column
print(f"\n✓ Processing Dependents column...")
if loan['Dependents'].isnull().any():
    loan['Dependents'] = loan['Dependents'].fillna(loan['Dependents'].mode()[0])
    print("  - Missing values imputed with mode")

loan['Dependents'] = loan['Dependents'].replace('3+', '3')
loan['Dependents'] = loan['Dependents'].astype(int)
print("  - Dependents column processed successfully")

# Impute missing categorical values with mode
print(f"\n✓ Imputing missing categorical values...")
for col in ['Gender', 'Self_Employed', 'Loan_Amount_Term']:
    if col in loan.columns and loan[col].isnull().any():
        loan[col] = loan[col].fillna(loan[col].mode()[0])
        print(f"  - {col}: imputed with mode")

# Impute missing numerical value (LoanAmount) with median
if loan['LoanAmount'].isnull().any():
    loan['LoanAmount'] = loan['LoanAmount'].fillna(loan['LoanAmount'].median())
    print(f"  - LoanAmount: imputed with median")

# One-hot encode remaining categorical columns
categorical_cols = ['Gender', 'Married', 'Education', 'Self_Employed', 'Property_Area']
print(f"\n✓ One-hot encoding categorical columns: {categorical_cols}")
loan = pd.get_dummies(loan, columns=categorical_cols, drop_first=True)

print(f"\n✓ Shape after imputation and encoding: {loan.shape}")
print("\n✓ Verifying no remaining missing values:")
missing_check = loan.isna().sum()
if missing_check.sum() == 0:
    print("  - No missing values found! ✓")
else:
    print(missing_check[missing_check > 0])

# Prepare features and target
# Note: Using Loan_Status as target (Y/N for approved/rejected)
loan['Loan_Status'] = loan['Loan_Status'].map({'Y': 1, 'N': 0})
y_loan = loan['Loan_Status']
X_loan = loan.drop('Loan_Status', axis=1)

print(f"\n✓ Features shape: {X_loan.shape}")
print(f"✓ Target shape: {y_loan.shape}")
print(f"✓ Target distribution:\n{y_loan.value_counts()}")

# Train-test split
X_loan_train, X_loan_test, y_loan_train, y_loan_test = train_test_split(
    X_loan, y_loan, test_size=0.2, random_state=42
)

print(f"\n✓ Training set size: {X_loan_train.shape[0]}")
print(f"✓ Test set size: {X_loan_test.shape[0]}")

# Scale numerical features
numerical_features = ['Dependents', 'ApplicantIncome', 'CoapplicantIncome', 'LoanAmount', 'Loan_Amount_Term']
scaler = StandardScaler()

print(f"\n✓ Scaling numerical features: {numerical_features}")
X_loan_train[numerical_features] = scaler.fit_transform(X_loan_train[numerical_features])
X_loan_test[numerical_features] = scaler.transform(X_loan_test[numerical_features])

# Build Stacking Classifier
print("\n" + "="*60)
print("BUILDING STACKING CLASSIFIER")
print("="*60)

loan_base_models = [
    ('lr', LogisticRegression(random_state=42, max_iter=1000)),
    ('dt', DecisionTreeClassifier(max_depth=3, random_state=42)),
    ('knn', KNeighborsClassifier(n_neighbors=5))
]

loan_meta_model = LogisticRegression(random_state=42, max_iter=1000)

print("\n✓ Base Models:")
for name, model in loan_base_models:
    print(f"  - {name}: {model.__class__.__name__}")

print(f"\n✓ Meta Model: {loan_meta_model.__class__.__name__}")

loan_classifier = StackingClassifier(
    estimators=loan_base_models,
    final_estimator=loan_meta_model,
    cv=5
)

# Train the model
print("\n✓ Training Stacking Classifier...")
loan_classifier.fit(X_loan_train, y_loan_train)
print("  - Training complete! ✓")

# Make predictions
y_loan_pred = loan_classifier.predict(X_loan_test)

# Evaluate
accuracy = accuracy_score(y_loan_test, y_loan_pred)
print(f"\n✓ Loan Prediction Accuracy Score: {accuracy:.4f}")

# Confusion Matrix
cm = confusion_matrix(y_loan_test, y_loan_pred)
print("\n✓ Confusion Matrix:")
print(cm)

# Save the model, scaler, and feature names
print("\n" + "="*60)
print("SAVING MODEL ARTIFACTS")
print("="*60)

joblib.dump(loan_classifier, 'loan_stacking_model.pkl')
print("✓ Model saved: loan_stacking_model.pkl")

joblib.dump(scaler, 'loan_scaler.pkl')
print("✓ Scaler saved: loan_scaler.pkl")

# Save feature names and other metadata
model_metadata = {
    'feature_names': X_loan.columns.tolist(),
    'numerical_features': numerical_features,
    'accuracy': accuracy,
    'train_size': len(X_loan_train),
    'test_size': len(X_loan_test)
}
joblib.dump(model_metadata, 'loan_model_metadata.pkl')
print("✓ Metadata saved: loan_model_metadata.pkl")

print("\n" + "="*60)
print("MODEL TRAINING COMPLETE!")
print("="*60)
print(f"\nModel Accuracy: {accuracy:.2%}")
print(f"Feature Count: {len(X_loan.columns)}")
print(f"Features: {X_loan.columns.tolist()}")