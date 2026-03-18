# 📊 Integrated Regression Analysis: Linear & Logistic Modeling Framework

This repository demonstrates the practical implementation of **Linear Regression** and **Logistic Regression** using external datasets and benchmark metrics including Mean Squared Error (MSE) and R-squared ($R^2$). 

The goal is to provide a comparative study of how these models perform across regression (continuous) and classification (binary) tasks.

## 🚀 Key Features
- **Automated Data Retrieval**: Pulls live datasets from external sources (Salary & Pima Diabetes datasets).
- **Comprehensive Evaluation**: Calculates MSE and $R^2$ for both models to show model fit.
- **Premium Visualizations**: Includes high-resolution plots for regression lines and confusion matrices.
- **Scalable Architecture**: Flexible Python codebase using `scikit-learn` and `seaborn`.

## 📈 Performance Summary

| Model Type | Target Dataset | MSE | R-squared | Accuracy |
| :--- | :--- | :--- | :--- | :--- |
| **Linear Regression** | Salary vs Experience | `49,830,096.85` | **`0.9024`** | N/A |
| **Logistic Regression** | Diabetes Outcome | `0.2532` | **`-0.1030`** | `74.68%` |

## 🛠️ Setup & Usage

1. **Install Dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

2. **Run Analysis**:
   ```bash
   python reg_models.py
   ```

3. **View Results**:
   Results are saved as:
   - `linear_regression_results.png`
   - `logistic_regression_results.png`

## 📊 Visualizations

### Linear Regression (Experience vs Salary)
![Linear Regression](linear_regression_results.png)

### Logistic Regression (Diabetes Confusion Matrix)
![Confusion Matrix](logistic_regression_results.png)

## 📄 License
This project is for educational and research purposes.
