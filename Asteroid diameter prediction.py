import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# 1. Load Data with full path and low_memory to fix DtypeWarning
path = r"C:\Users\mavs2\Documents\ML algorithms project\asteroid.csv"
df = pd.read_csv(path, low_memory=False)

# Standardize column names to lowercase to avoid KeyErrors
df.columns = df.columns.str.strip().str.lower()

# --- DATA CLEANING ---
# Target variable is likely 'diameter' based on JPL source
target = 'diameter' 

# Remove identifiers and redundant strings 
cols_to_drop = ['id', 'spkid', 'fullname', 'pdes', 'name', 'prefix', 
                'orbit_id', 'equinox', 'epoch_cal', 'tp_cal']
df = df.drop(columns=[c for c in cols_to_drop if c in df.columns])

# Handle Missing Values 
df[target] = pd.to_numeric(df[target], errors='coerce')
df = df.dropna(subset=[target])
df = df.fillna(df.median(numeric_only=True))

# --- ENCODING ---
# Convert boolean flags to 0/1 
for col in ['neo', 'pha']:
    if col in df.columns:
        df[col] = df[col].map({'Y': 1, 'N': 0, True: 1, False: 0}).fillna(0)

# --- FEATURE SELECTION ---
corr_matrix = df.corr(numeric_only=True)
# Select top 5 numerical features correlated with diameter 
top_features = corr_matrix[target].abs().sort_values(ascending=False)[1:6].index.tolist()

# Visualisation 
plt.figure(figsize=(10, 6))
sns.heatmap(df[top_features + [target]].corr(), annot=True, cmap='viridis')
plt.title("Feature Correlation with Asteroid Diameter")
plt.show()

# --- PREPARATION ---
X = df[top_features].values
y = df[target].values.reshape(-1, 1)

# Feature Scaling (Standardization) 
X_mean, X_std = np.mean(X, axis=0), np.std(X, axis=0)
X = (X - X_mean) / X_std

# Split data (80/20) 
indices = np.arange(X.shape[0])
np.random.shuffle(indices)
train_size = int(0.8 * len(indices))
X_train, X_test = X[indices[:train_size]], X[indices[train_size:]]
y_train, y_test = y[indices[:train_size]], y[indices[train_size:]]

# --- GRADIENT DESCENT ---
def train_linear_regression(X, y, lr=0.01, iterations=1000):
    m, n = X.shape
    weights = np.zeros((n, 1))
    bias = 0
    loss_history = []
    
    for _ in range(iterations):
        prediction = np.dot(X, weights) + bias
        loss = np.mean((prediction - y) ** 2)
        loss_history.append(loss)
        
        dw = (1/m) * np.dot(X.T, (prediction - y))
        db = (1/m) * np.sum(prediction - y)
        
        weights -= lr * dw
        bias -= lr * db
        
    return weights, bias, loss_history

weights, bias, loss_history = train_linear_regression(X_train, y_train)

# --- EVALUATION ---
y_pred = np.dot(X_test, weights) + bias
mse = np.mean((y_test - y_pred)**2)
r2 = 1 - (np.sum((y_test - y_pred)**2) / np.sum((y_test - np.mean(y_test))**2))

print(f"MSE: {mse:.4f}")
print(f"R-squared: {r2:.4f}")

# --- LOSS CURVE ---

plt.plot(loss_history, color='blue')
plt.xlabel("Iterations")
plt.ylabel("MSE")
plt.title("Training Loss Curve (Gradient Descent)")
plt.show()