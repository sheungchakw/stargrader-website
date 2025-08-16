import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_squared_error
import matplotlib.pyplot as plt
import seaborn as sns

def load_and_analyze_data(csv_file='data.csv'):
    """
    Load CSV data and perform multivariate linear regression
    
    Expected format:
    - Column 1: Dependent variable (y)
    - Columns 2-101: Independent variables (v1, v2, ..., v100)
    """
    
    # Load the data
    df = pd.read_csv(csv_file)
    
    # Verify data structure
    print(f"Data shape: {df.shape}")
    print(f"Expected: (x rows, 101 columns)")
    
    if df.shape[1] != 101:
        print(f"Warning: Expected 101 columns, but found {df.shape[1]}")
    
    # Separate dependent and independent variables
    y = df.iloc[:, 0]  # First column (dependent variable)
    X = df.iloc[:, 1:] # Remaining columns (independent variables)
    
    print(f"Dependent variable (y) shape: {y.shape}")
    print(f"Independent variables (X) shape: {X.shape}")
    
    return df, X, y

def perform_regression(X, y):
    """
    Perform multivariate linear regression and return the model
    """
    
    # Split data into training and testing sets
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # Create and fit the linear regression model
    model = LinearRegression()
    model.fit(X_train, y_train)
    
    # Make predictions
    y_pred_train = model.predict(X_train)
    y_pred_test = model.predict(X_test)
    
    # Calculate performance metrics
    train_r2 = r2_score(y_train, y_pred_train)
    test_r2 = r2_score(y_test, y_pred_test)
    train_mse = mean_squared_error(y_train, y_pred_train)
    test_mse = mean_squared_error(y_test, y_pred_test)
    
    print("\n" + "="*50)
    print("MODEL PERFORMANCE")
    print("="*50)
    print(f"Training R²: {train_r2:.4f}")
    print(f"Testing R²: {test_r2:.4f}")
    print(f"Training MSE: {train_mse:.4f}")
    print(f"Testing MSE: {test_mse:.4f}")
    
    return model, X_train, X_test, y_train, y_test, y_pred_train, y_pred_test

def display_regression_equation(model, num_variables=100):
    """
    Display the regression equation in the requested format
    """
    coefficients = model.coef_
    intercept = model.intercept_
    
    print("\n" + "="*50)
    print("REGRESSION EQUATION")
    print("="*50)
    
    # Build the equation string
    equation_parts = []
    
    for i, coef in enumerate(coefficients, 1):
        if coef >= 0 and i > 1:
            equation_parts.append(f" + ({coef:.6f})(v{i})")
        else:
            equation_parts.append(f"({coef:.6f})(v{i})")
    
    if intercept >= 0:
        equation_parts.append(f" + {intercept:.6f}")
    else:
        equation_parts.append(f" {intercept:.6f}")
    
    equation = "y = " + "".join(equation_parts)
    
    print("Full equation:")
    print(equation)
    
    # Also display a condensed version showing first few and last few terms
    print("\nCondensed equation (showing first 3 and last 3 variables):")
    condensed_parts = []
    
    # First 3 terms
    for i in range(min(3, len(coefficients))):
        coef = coefficients[i]
        if coef >= 0 and i > 0:
            condensed_parts.append(f" + ({coef:.6f})(v{i+1})")
        else:
            condensed_parts.append(f"({coef:.6f})(v{i+1})")
    
    if len(coefficients) > 6:
        condensed_parts.append(" + ... + ")
        
        # Last 3 terms
        for i in range(len(coefficients)-3, len(coefficients)):
            coef = coefficients[i]
            condensed_parts.append(f"({coef:.6f})(v{i+1}) + ")
    
    if intercept >= 0:
        condensed_parts.append(f"{intercept:.6f}")
    else:
        condensed_parts.append(f"{intercept:.6f}")
    
    condensed_equation = "y = " + "".join(condensed_parts).replace(" + + ", " + ")
    print(condensed_equation)
    
    return coefficients, intercept

def plot_results(model, X_train, X_test, y_train, y_test, y_pred_train, y_pred_test):
    """
    Create visualizations of the regression results
    """
    
    plt.figure(figsize=(15, 10))
    
    # Plot 1: Actual vs Predicted (Training)
    plt.subplot(2, 3, 1)
    plt.scatter(y_train, y_pred_train, alpha=0.6, color='blue')
    plt.plot([y_train.min(), y_train.max()], [y_train.min(), y_train.max()], 'r--', lw=2)
    plt.xlabel('Actual Values')
    plt.ylabel('Predicted Values')
    plt.title('Training Set: Actual vs Predicted')
    plt.grid(True, alpha=0.3)
    
    # Plot 2: Actual vs Predicted (Testing)
    plt.subplot(2, 3, 2)
    plt.scatter(y_test, y_pred_test, alpha=0.6, color='green')
    plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', lw=2)
    plt.xlabel('Actual Values')
    plt.ylabel('Predicted Values')
    plt.title('Test Set: Actual vs Predicted')
    plt.grid(True, alpha=0.3)
    
    # Plot 3: Residuals (Training)
    plt.subplot(2, 3, 3)
    residuals_train = y_train - y_pred_train
    plt.scatter(y_pred_train, residuals_train, alpha=0.6, color='blue')
    plt.axhline(y=0, color='r', linestyle='--')
    plt.xlabel('Predicted Values')
    plt.ylabel('Residuals')
    plt.title('Training Set: Residuals Plot')
    plt.grid(True, alpha=0.3)
    
    # Plot 4: Residuals (Testing)
    plt.subplot(2, 3, 4)
    residuals_test = y_test - y_pred_test
    plt.scatter(y_pred_test, residuals_test, alpha=0.6, color='green')
    plt.axhline(y=0, color='r', linestyle='--')
    plt.xlabel('Predicted Values')
    plt.ylabel('Residuals')
    plt.title('Test Set: Residuals Plot')
    plt.grid(True, alpha=0.3)
    
    # Plot 5: Coefficient values
    plt.subplot(2, 3, 5)
    coefficients = model.coef_
    plt.bar(range(len(coefficients)), coefficients)
    plt.xlabel('Variable Index')
    plt.ylabel('Coefficient Value')
    plt.title('Regression Coefficients')
    plt.grid(True, alpha=0.3)
    
    # Plot 6: Top 10 most important coefficients (by absolute value)
    plt.subplot(2, 3, 6)
    coef_abs = np.abs(coefficients)
    top_indices = np.argsort(coef_abs)[-10:]
    top_coefs = coefficients[top_indices]
    variable_names = [f'v{i+1}' for i in top_indices]
    
    plt.barh(range(len(top_coefs)), top_coefs)
    plt.yticks(range(len(top_coefs)), variable_names)
    plt.xlabel('Coefficient Value')
    plt.title('Top 10 Most Important Variables')
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()

def main():
    """
    Main function to run the complete analysis
    """
    try:
        # Load data
        df, X, y = load_and_analyze_data('data.csv')
        
        # Perform regression
        model, X_train, X_test, y_train, y_test, y_pred_train, y_pred_test = perform_regression(X, y)
        
        # Display equation
        coefficients, intercept = display_regression_equation(model)
        
        # Create plots
        plot_results(model, X_train, X_test, y_train, y_test, y_pred_train, y_pred_test)
        
        # Display top coefficients
        print("\n" + "="*50)
        print("TOP 10 MOST IMPORTANT VARIABLES (by absolute coefficient value)")
        print("="*50)
        coef_abs = np.abs(coefficients)
        top_indices = np.argsort(coef_abs)[-10:][::-1]  # Reverse for descending order
        
        for i, idx in enumerate(top_indices, 1):
            print(f"{i:2d}. v{idx+1:3d}: {coefficients[idx]:10.6f}")
        
        return model, coefficients, intercept
        
    except FileNotFoundError:
        print("Error: 'data.csv' file not found.")
        print("Please make sure the CSV file is in the same directory as this script.")
    except Exception as e:
        print(f"An error occurred: {str(e)}")

if __name__ == "__main__":
    model, coefficients, intercept = main()