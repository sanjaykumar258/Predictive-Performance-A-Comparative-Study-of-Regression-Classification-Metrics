
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import mean_squared_error, r2_score
import requests
import io

# Set aesthetic styling
sns.set_theme(style="whitegrid", palette="muted")
plt.rcParams['figure.figsize'] = (12, 8)
plt.rcParams['font.family'] = 'sans-serif'

def implement_linear_regression():
    print("\n--- Linear Regression Implementation ---")
    # Dataset URL: Salary Data (YearsExperience, Salary)
    url = "https://raw.githubusercontent.com/mk-gurucharan/Regression/master/Salary_Data.csv"
    
    try:
        data = pd.read_csv(url)
        print("Successfully loaded Salary dataset.")
    except Exception as e:
        print(f"Error loading Linear Regression dataset: {e}")
        return

    # Features and Target
    X = data.iloc[:, :-1].values
    y = data.iloc[:, -1].values

    # Train-test split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # Model creation and training
    model = LinearRegression()
    model.fit(X_train, y_train)

    # Predictions
    y_pred = model.predict(X_test)

    # Calculate metrics
    mse = mean_squared_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)

    print(f"Mean Squared Error: {mse:.4f}")
    print(f"R-squared Score: {r2:.4f}")

    # Visualization
    plt.figure()
    plt.scatter(X_train, y_train, color='royalblue', alpha=0.6, label='Training Data')
    plt.scatter(X_test, y_test, color='darkorange', alpha=0.8, label='Testing Data')
    plt.plot(X_train, model.predict(X_train), color='crimson', linewidth=2, label='Regression Line')
    plt.title('Linear Regression: Years of Experience vs Salary', fontsize=16, fontweight='bold')
    plt.xlabel('Years of Experience', fontsize=12)
    plt.ylabel('Salary', fontsize=12)
    plt.legend()
    plt.savefig('linear_regression_results.png', dpi=300)
    print("Linear Regression plot saved as 'linear_regression_results.png'.")

def implement_logistic_regression():
    print("\n--- Logistic Regression Implementation ---")
    # Dataset URL: Pima Indians Diabetes
    url = "https://raw.githubusercontent.com/jbrownlee/Datasets/master/pima-indians-diabetes.data.csv"
    columns = ['Pregnancies', 'Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI', 'DiabetesPedigreeFunction', 'Age', 'Outcome']
    
    try:
        data = pd.read_csv(url, names=columns)
        print("Successfully loaded Diabetes dataset.")
    except Exception as e:
        print(f"Error loading Logistic Regression dataset: {e}")
        return

    # Features and Target
    X = data.drop('Outcome', axis=1).values
    y = data['Outcome'].values

    # Train-test split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # Model creation and training
    # Increased max_iter for convergence
    model = LogisticRegression(max_iter=1000)
    model.fit(X_train, y_train)

    # Predictions
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1] # Probabilities for prediction

    # Calculate metrics as requested (using binary outcomes for simplified R2 and MSE)
    # MSE for logistic is a "Brier score" equivalent when using probabilities, 
    # but here we use class labels as requested.
    mse = mean_squared_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred) # Note: R2 for classification labels is unconventional but valid as a score here.

    print(f"Mean Squared Error: {mse:.4f}")
    print(f"R-squared Score (on class labels): {r2:.4f}")

    # Extra info for context
    accuracy = model.score(X_test, y_test)
    print(f"Accuracy: {accuracy:.4f}")

    # Visualization - Confusion Matrix
    from sklearn.metrics import confusion_matrix
    cm = confusion_matrix(y_test, y_pred)
    
    plt.figure()
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=False)
    plt.title('Logistic Regression: Confusion Matrix (Diabetes Outcome)', fontsize=16, fontweight='bold')
    plt.xlabel('Predicted Label', fontsize=12)
    plt.ylabel('True Label', fontsize=12)
    plt.savefig('logistic_regression_results.png', dpi=300)
    print("Logistic Regression Confusion Matrix saved as 'logistic_regression_results.png'.")

if __name__ == "__main__":
    implement_linear_regression()
    implement_logistic_regression()
    print("\nProcesses completed successfully.")
