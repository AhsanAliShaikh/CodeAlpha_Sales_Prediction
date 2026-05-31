"""
CodeAlpha Task 4: Sales Prediction using Python
Run:
    python task4_sales_prediction.py
"""

import os
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

OUTPUT_DIR = "outputs"
DATASET_PATH = "datasets/Advertising.csv"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# 1) Load dataset
df = pd.read_csv(DATASET_PATH)

# 2) Drop index column if present
if "Unnamed: 0" in df.columns:
    df = df.drop("Unnamed: 0", axis=1)

# 3) Select features and target
X = df[["TV", "Radio", "Newspaper"]]
y = df["Sales"]

# 4) Train/test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42
)

# 5) Train model
model = LinearRegression()
model.fit(X_train, y_train)

# 6) Predict and evaluate
y_pred = model.predict(X_test)

mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
rmse = mse ** 0.5
r2 = r2_score(y_test, y_pred)

print("TASK 4: SALES PREDICTION")
print("------------------------")
print(f"Dataset shape: {df.shape}")
print(f"Training rows: {X_train.shape[0]}")
print(f"Testing rows: {X_test.shape[0]}")
print(f"MAE: {mae:.4f}")
print(f"RMSE: {rmse:.4f}")
print(f"R2 Score: {r2:.4f}")

# 7) Actual vs predicted plot
plt.figure(figsize=(7, 5))
plt.scatter(y_test, y_pred)
plt.title("Sales Prediction: Actual vs Predicted")
plt.xlabel("Actual Sales")
plt.ylabel("Predicted Sales")
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "task4_actual_vs_predicted.png"), dpi=150)
plt.close()

# 8) Advertising spend vs sales plots
for col in ["TV", "Radio", "Newspaper"]:
    plt.figure(figsize=(7, 5))
    plt.scatter(df[col], df["Sales"])
    plt.title(f"{col} Advertising Spend vs Sales")
    plt.xlabel(f"{col} Spend")
    plt.ylabel("Sales")
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, f"task4_{col.lower()}_vs_sales.png"), dpi=150)
    plt.close()

# 9) Coefficients
coef = pd.Series(model.coef_, index=X.columns).sort_values(ascending=False)
print("\nModel coefficients:")
print(coef.round(4))

plt.figure(figsize=(6, 4))
coef.sort_values().plot(kind="barh")
plt.title("Advertising Channel Impact on Sales")
plt.xlabel("Coefficient Value")
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "task4_channel_impact.png"), dpi=150)
plt.close()

# 10) Save predictions and metrics
pred_df = pd.DataFrame({
    "Actual_Sales": y_test.values,
    "Predicted_Sales": y_pred
})
pred_df.to_csv(os.path.join(OUTPUT_DIR, "task4_predictions.csv"), index=False)

with open(os.path.join(OUTPUT_DIR, "task4_results.txt"), "w", encoding="utf-8") as f:
    f.write("TASK 4: SALES PREDICTION\n")
    f.write("------------------------\n")
    f.write(f"Dataset shape: {df.shape}\n")
    f.write(f"Training rows: {X_train.shape[0]}\n")
    f.write(f"Testing rows: {X_test.shape[0]}\n")
    f.write(f"MAE: {mae:.4f}\n")
    f.write(f"RMSE: {rmse:.4f}\n")
    f.write(f"R2 Score: {r2:.4f}\n\n")
    f.write("Model coefficients:\n")
    f.write(coef.round(4).to_string())

print("\nSaved outputs:")
print("- outputs/task4_actual_vs_predicted.png")
print("- outputs/task4_tv_vs_sales.png")
print("- outputs/task4_radio_vs_sales.png")
print("- outputs/task4_newspaper_vs_sales.png")
print("- outputs/task4_channel_impact.png")
print("- outputs/task4_predictions.csv")
print("- outputs/task4_results.txt")
