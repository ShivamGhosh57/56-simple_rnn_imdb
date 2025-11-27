import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
import ssl
ssl._create_default_https_context = ssl._create_unverified_context
# Sklearn Modules
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split, cross_val_score, KFold
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.pipeline import Pipeline

# Models
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from xgboost import XGBRegressor

# Metrics
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error

# --- 1. DATA LOADING & INSPECTION ---
print("\n--- 1. LOADING DATA ---")
data = fetch_california_housing()
df = pd.DataFrame(data.data, columns=data.feature_names)
df['Target'] = data.target

# Inspect Data
print(f"Dataset Shape: {df.shape}")
print("\nFirst 5 rows:")
print(df.head())
print("\nMissing Values Check:")
print(df.isnull().sum())  # California dataset is clean, but good to show this step

# --- 2. EXPLORATORY DATA ANALYSIS (EDA) ---
print("\n--- 2. EXPLORATORY DATA ANALYSIS ---")

# A. Distribution of Target Variable
plt.figure(figsize=(8, 5))
sns.histplot(df['Target'], kde=True, color='blue', bins=30)
plt.title('Distribution of Median House Value (Target)')
plt.xlabel('Median House Value ($100k)')
plt.show()

# B. Correlation Matrix
plt.figure(figsize=(10, 8))
correlation_matrix = df.corr()
sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm', fmt=".2f")
plt.title("Feature Correlation Matrix")
plt.show()

# --- 3. DATA PREPROCESSING & CLEANING ---
print("\n--- 3. DATA PREPROCESSING ---")

# A. Feature Engineering: Creating new meaningful features
# Ratio of bedrooms to total rooms might be more significant than raw numbers
df["Bedroom_Ratio"] = df["AveBedrms"] / df["AveRooms"]
# People per household might indicate crowding
df["People_Per_Room"] = df["Population"] / df["AveRooms"]

print("New Features Created: Bedroom_Ratio, People_Per_Room")

# B. Handling Outliers (Simple Clipping/Winsorization)
# Capping features at the 99th percentile to remove extreme outliers that confuse models
cols_to_clip = ['AveRooms', 'AveBedrms', 'Population', 'AveOccup']
for col in cols_to_clip:
    upper_limit = df[col].quantile(0.99)
    df[col] = np.clip(df[col], 0, upper_limit)
print(f"Outliers clipped at 99th percentile for columns: {cols_to_clip}")

# C. Splitting Data
X = df.drop('Target', axis=1)
y = df['Target']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# D. Scaling
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# --- 4. MODEL TRAINING & COMPARISON ---
print("\n--- 4. TRAINING MULTIPLE MODELS ---")

# Dictionary of models to evaluate
models = {
    "Linear Regression": LinearRegression(),
    "Ridge Regression (L2)": Ridge(alpha=10), # Regularization to prevent overfitting
    "Random Forest": RandomForestRegressor(n_estimators=100, max_depth=10, random_state=42),
    "Gradient Boosting": GradientBoostingRegressor(n_estimators=100, random_state=42),
    "XGBoost": XGBRegressor(n_estimators=100, learning_rate=0.1, max_depth=6, random_state=42)
}

results = []

print(f"{'Model':<25} | {'CV RMSE (Mean)':<15} | {'Test RMSE':<10} | {'Test R2':<10}")
print("-" * 65)

best_model_name = ""
best_rmse = float('inf')
best_model_obj = None

for name, model in models.items():
    # 1. Cross Validation (Robustness Check)
    # We use Negative MSE because Sklearn tries to maximize scores, but we want to minimize error
    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    cv_scores = -cross_val_score(model, X_train_scaled, y_train, cv=kf, scoring='neg_root_mean_squared_error')
    mean_cv_rmse = cv_scores.mean()

    # 2. Train on full training set
    model.fit(X_train_scaled, y_train)
    
    # 3. Predict on Test set
    y_pred = model.predict(X_test_scaled)
    
    # 4. Metrics
    test_rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    test_r2 = r2_score(y_test, y_pred)
    
    # Track Best Model
    if test_rmse < best_rmse:
        best_rmse = test_rmse
        best_model_name = name
        best_model_obj = model

    results.append({
        "Model": name,
        "CV RMSE": mean_cv_rmse,
        "Test RMSE": test_rmse,
        "Test R2": test_r2
    })
    
    print(f"{name:<25} | {mean_cv_rmse:.4f}          | {test_rmse:.4f}     | {test_r2:.4f}")

# --- 5. BEST MODEL EVALUATION ---
print(f"\n--- 5. BEST MODEL SELECTION: {best_model_name} ---")

# Visualization: Actual vs Predicted for the Best Model
y_pred_best = best_model_obj.predict(X_test_scaled)

plt.figure(figsize=(8, 6))
sns.scatterplot(x=y_test, y=y_pred_best, alpha=0.5, color='green')
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', lw=2) # Identity line
plt.xlabel("Actual House Value")
plt.ylabel("Predicted House Value")
plt.title(f"Actual vs Predicted: {best_model_name}")
plt.show()

# Residual Plot
residuals = y_test - y_pred_best
plt.figure(figsize=(8, 6))
sns.histplot(residuals, kde=True, color='purple')
plt.title(f"Residuals Distribution ({best_model_name})")
plt.xlabel("Prediction Error")
plt.show()

# Feature Importance (if applicable)
if hasattr(best_model_obj, 'feature_importances_'):
    importances = best_model_obj.feature_importances_
    features = X.columns
    indices = np.argsort(importances)[::-1]
    
    plt.figure(figsize=(10, 6))
    sns.barplot(x=importances[indices], y=[features[i] for i in indices], palette='viridis')
    plt.title(f"Feature Importance ({best_model_name})")
    plt.xlabel("Importance Score")
    plt.show()

print("\nProject Completed Successfully.")