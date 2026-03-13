# Asteroid Diameter Prediction (Custom Gradient Descent)

This project implements a **Linear Regression model from scratch** to predict the diameter of asteroids based on physical and orbital parameters. Instead of using high-level libraries like Scikit-Learn for training, this script uses **NumPy** to implement the Gradient Descent algorithm manually.

## 🚀 Features
* **Manual Implementation:** Custom Gradient Descent function with weight and bias optimization.
* **Data Cleaning:** Handles high-cardinality strings, missing values, and data type standardisation.
* **Feature Engineering:** Automated selection of the top 5 features based on correlation with the target.
* **Visualization:** Includes correlation heatmaps and a training loss curve (MSE) to monitor convergence.

## 📊 Performance
* **Evaluation Metrics:** Mean Squared Error (MSE) and R-squared ($R^2$).
* **Optimization:** Features are standardized using Z-score normalization for faster convergence.

## 🛠️ Tech Stack
* Python, NumPy, Pandas, Matplotlib, Seaborn
