# ==========================================
# Parkinson's Disease Prediction using SVM
# ==========================================

# 1. Import Required Libraries
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report
)

import pickle


# 2. Load the Dataset
DATA_PATH = "parkinsons.csv"
df = pd.read_csv(DATA_PATH)


# 3. Basic Data Validation
if df.isnull().sum().any():
    raise ValueError("Dataset contains missing values. Please clean the data.")

# Target meaning:
# 1 -> Parkinson's Disease
# 0 -> Healthy
print("Target Distribution:\n", df['status'].value_counts())


# 4. Feature and Target Separation
X = df.drop(columns=['name', 'status'])
y = df['status']


# 5. Train-Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)


# 6. Feature Scaling (Important for SVM)
scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)


# 7. Model Initialization and Training
model = SVC(
    kernel='linear',
    C=1.0,
    class_weight='balanced',
    random_state=42
)

model.fit(X_train_scaled, y_train)


# 8. Model Evaluation
y_train_pred = model.predict(X_train_scaled)
y_test_pred = model.predict(X_test_scaled)

print("\nTraining Accuracy:", accuracy_score(y_train, y_train_pred))
print("Testing Accuracy :", accuracy_score(y_test, y_test_pred))

print("\nConfusion Matrix:\n", confusion_matrix(y_test, y_test_pred))
print("\nClassification Report:\n", classification_report(y_test, y_test_pred))


# 9. Cross-Validation (Model Stability)
cv_scores = cross_val_score(model, X_train_scaled, y_train, cv=5)
print("Cross-Validation Accuracy:", cv_scores.mean())


# 10. Save Model and Scaler
pickle.dump(model, open("parkinson_svm_model.pkl", "wb"))
pickle.dump(scaler, open("scaler.pkl", "wb"))


# 11. Single Prediction Function (Production Ready)
def predict_parkinson(input_data):
    """
    input_data: tuple or list of 22 voice features
    return: Prediction result string
    """
    input_array = np.asarray(input_data).reshape(1, -1)
    input_scaled = scaler.transform(input_array)
    prediction = model.predict(input_scaled)

    return "Parkinson's Disease Detected" if prediction[0] == 1 else "Healthy Person"


# 12. Example Prediction
sample_input = (
    197.07600, 206.89600, 192.05500, 0.00289, 0.00001,
    0.00166, 0.00168, 0.00498, 0.01098, 0.09700,
    0.00563, 0.00680, 0.00802, 0.01689, 0.00339,
    26.77500, 0.422229, 0.741367, -7.348300,
    0.177551, 1.743867, 0.085569
)

print("\nPrediction Result:", predict_parkinson(sample_input))
