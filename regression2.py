import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_squared_error
import matplotlib.pyplot as plt
import seaborn as sns

def load_and_analyze_data(csv_file='data2.csv'):
    """
    Load CSV data and perform multivariate linear regression
    
    Expected format:
    - Column 1: Dependent variable (y)
    - Columns 2 to (n-2): Independent variables (v1, v2, ..., vk)
    - Last 2 columns: Ignored
    """
    
    # Load the data
    print("Loading data from CSV file...")
    df = pd.read_csv(csv_file)
    
    # Get data dimensions
    n_rows, n_cols = df.shape
    n_independent_vars = n_cols - 3  # Total columns minus dependent variable minus 2 ignored columns
    
    print(f"Data shape: {df.shape}")
    print(f"Total columns: {n_cols}")
    print(f"Independent variables: {n_independent_vars}")
    print(f"Ignoring last 2 columns: {df.columns[-2:].tolist() if hasattr(df.columns, 'tolist') else ['Column ' + str(n_cols-1), 'Column ' + str(n_cols)]}")
    
    if n_independent_vars <= 0:
        raise ValueError("Not enough columns. Need at least 4 columns (1 dependent + at least 1 independent + 2 to ignore)")
    
    # Separate dependent and independent variables
    y = df.iloc[:, 0]  # First column (dependent variable)
    X = df.iloc[:, 1:-2]  # Columns 2 to second-to-last (independent variables)
    
    print(f"Dependent variable (y) shape: {y.shape}")
    print(f"Independent variables (X) shape: {X.shape}")
    
    return df, X, y, n_independent_vars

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

def save_equation_to_file(model, num_variables, filename='function.txt'):
    """
    Save the full regression equation to a text file
    """
    coefficients = model.coef_
    intercept = model.intercept_
    
    try:
        with open(filename, 'w') as f:
            # Write header information
            f.write("="*60 + "\n")
            f.write("MULTIVARIATE LINEAR REGRESSION EQUATION\n")
            f.write("="*60 + "\n")
            f.write(f"Generated from dataset with {num_variables} independent variables\n")
            f.write(f"Training R²: {r2_score(model.predict(X_train) if 'X_train' in globals() else [0], [0]):.4f}\n")
            f.write(f"Model intercept: {intercept:.6f}\n")
            f.write(f"Number of coefficients: {len(coefficients)}\n")
            f.write("-"*60 + "\n\n")
            
            # Write the full equation
            f.write("FULL EQUATION:\n")
            f.write("-"*20 + "\n")
            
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
            f.write(equation + "\n\n")
            
            # Write coefficient breakdown
            f.write("COEFFICIENT BREAKDOWN:\n")
            f.write("-"*25 + "\n")
            f.write(f"{'Variable':<10} {'Coefficient':<15} {'Abs Value':<15}\n")
            f.write("-"*40 + "\n")
            
            for i, coef in enumerate(coefficients, 1):
                f.write(f"{'v' + str(i):<10} {coef:<15.6f} {abs(coef):<15.6f}\n")
            
            f.write(f"{'Intercept':<10} {intercept:<15.6f} {abs(intercept):<15.6f}\n")
            
            # Write variable importance ranking
            f.write("\n" + "VARIABLE IMPORTANCE RANKING:\n")
            f.write("-"*30 + "\n")
            
            coef_abs = np.abs(coefficients)
            top_indices = np.argsort(coef_abs)[::-1]  # Descending order
            
            f.write(f"{'Rank':<5} {'Variable':<10} {'Coefficient':<15} {'Abs Value':<15}\n")
            f.write("-"*45 + "\n")
            
            for i, idx in enumerate(top_indices, 1):
                f.write(f"{i:<5} {'v' + str(idx+1):<10} {coefficients[idx]:<15.6f} {coef_abs[idx]:<15.6f}\n")
            
            # Write summary statistics
            f.write("\n" + "SUMMARY STATISTICS:\n")
            f.write("-"*20 + "\n")
            f.write(f"Number of variables: {num_variables}\n")
            f.write(f"Intercept: {intercept:.6f}\n")
            f.write(f"Coefficient range: [{coefficients.min():.6f}, {coefficients.max():.6f}]\n")
            f.write(f"Mean coefficient: {coefficients.mean():.6f}\n")
            f.write(f"Mean absolute coefficient: {np.abs(coefficients).mean():.6f}\n")
            f.write(f"Standard deviation of coefficients: {coefficients.std():.6f}\n")
            
            # Write usage example
            f.write("\n" + "USAGE EXAMPLE:\n")
            f.write("-"*15 + "\n")
            f.write("To use this equation for prediction:\n")
            f.write("1. Substitute your variable values for v1, v2, ..., v" + str(num_variables) + "\n")
            f.write("2. Calculate: y = (coefficient1)(variable1) + (coefficient2)(variable2) + ... + intercept\n\n")
            
            # Write Python function format
            f.write("PYTHON FUNCTION FORMAT:\n")
            f.write("-"*25 + "\n")
            f.write("def predict_y(")
            var_params = [f"v{i}" for i in range(1, num_variables + 1)]
            f.write(", ".join(var_params))
            f.write("):\n")
            f.write("    return (")
            
            python_terms = []
            for i, coef in enumerate(coefficients, 1):
                python_terms.append(f"{coef:.6f} * v{i}")
            
            # Write terms with proper line breaks for readability
            terms_per_line = 3
            for i in range(0, len(python_terms), terms_per_line):
                line_terms = python_terms[i:i+terms_per_line]
                if i == 0:
                    f.write(" + ".join(line_terms))
                else:
                    f.write(" +\n           " + " + ".join(line_terms))
                if i + terms_per_line < len(python_terms):
                    f.write(" +")
            
            f.write(f" + {intercept:.6f})\n")
            
        print(f"\nFull equation saved to '{filename}'")
        return True
        
    except Exception as e:
        print(f"Error saving equation to file: {str(e)}")
        return False

def display_regression_equation(model, num_variables):
    """
    Display the regression equation in the requested format
    """
    coefficients = model.coef_
    intercept = model.intercept_
    
    print("\n" + "="*50)
    print("REGRESSION EQUATION")
    print("="*50)
    print(f"Number of variables in equation: {num_variables}")
    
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
    
    # Display a condensed version if there are many variables
    if num_variables > 6:
        print(f"\nCondensed equation (showing first 3 and last 3 variables out of {num_variables}):")
        condensed_parts = []
        
        # First 3 terms
        for i in range(min(3, len(coefficients))):
            coef = coefficients[i]
            if coef >= 0 and i > 0:
                condensed_parts.append(f" + ({coef:.6f})(v{i+1})")
            else:
                condensed_parts.append(f"({coef:.6f})(v{i+1})")
        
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

def plot_results(model, X_train, X_test, y_train, y_test, y_pred_train, y_pred_test, num_variables):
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
    plt.title(f'Regression Coefficients ({num_variables} variables)')
    plt.grid(True, alpha=0.3)
    
    # Rotate x-axis labels if many variables
    if num_variables > 20:
        plt.xticks(rotation=45)
    
    # Plot 6: Top most important coefficients (by absolute value)
    plt.subplot(2, 3, 6)
    coef_abs = np.abs(coefficients)
    top_n = min(10, num_variables)  # Show top 10 or all if less than 10
    top_indices = np.argsort(coef_abs)[-top_n:]
    top_coefs = coefficients[top_indices]
    variable_names = [f'v{i+1}' for i in top_indices]
    
    plt.barh(range(len(top_coefs)), top_coefs)
    plt.yticks(range(len(top_coefs)), variable_names)
    plt.xlabel('Coefficient Value')
    plt.title(f'Top {top_n} Most Important Variables')
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()

def display_variable_importance(coefficients, num_variables):
    """
    Display variable importance ranking
    """
    print("\n" + "="*50)
    print("VARIABLE IMPORTANCE RANKING")
    print("="*50)
    
    coef_abs = np.abs(coefficients)
    top_n = min(15, num_variables)  # Show top 15 or all if less than 15
    top_indices = np.argsort(coef_abs)[-top_n:][::-1]  # Reverse for descending order
    
    print(f"Top {top_n} most important variables (by absolute coefficient value):")
    print("-" * 60)
    print(f"{'Rank':<5} {'Variable':<10} {'Coefficient':<15} {'Abs Value':<15}")
    print("-" * 60)
    
    for i, idx in enumerate(top_indices, 1):
        print(f"{i:<5} {'v' + str(idx+1):<10} {coefficients[idx]:<15.6f} {coef_abs[idx]:<15.6f}")

def main():
    """
    Main function to run the complete analysis
    """
    try:
        # Load data
        df, X, y, num_variables = load_and_analyze_data('data2.csv')
        
        # Perform regression
        model, X_train, X_test, y_train, y_test, y_pred_train, y_pred_test = perform_regression(X, y)
        
        # Display equation
        coefficients, intercept = display_regression_equation(model, num_variables)
        
        # Save equation to file
        save_equation_to_file(model, num_variables, 'function.txt')
        
        # Display variable importance
        display_variable_importance(coefficients, num_variables)
        
        # Create plots
        plot_results(model, X_train, X_test, y_train, y_test, y_pred_train, y_pred_test, num_variables)
        
        # Summary statistics
        print("\n" + "="*50)
        print("SUMMARY STATISTICS")
        print("="*50)
        print(f"Total data points: {len(y)}")
        print(f"Number of independent variables: {num_variables}")
        print(f"Training set size: {len(y_train)}")
        print(f"Test set size: {len(y_test)}")
        print(f"Model intercept: {intercept:.6f}")
        print(f"Coefficient range: [{coefficients.min():.6f}, {coefficients.max():.6f}]")
        print(f"Mean absolute coefficient: {np.abs(coefficients).mean():.6f}")
        print(f"Equation saved to: function.txt")
        
        return model, coefficients, intercept, num_variables
        
    except FileNotFoundError:
        print("Error: 'data2.csv' file not found.")
        print("Please make sure the CSV file is in the same directory as this script.")
    except ValueError as ve:
        print(f"Data format error: {str(ve)}")
    except Exception as e:
        print(f"An error occurred: {str(e)}")

def create_sample_data(n_rows=1000, n_vars=50):
    """
    Optional function to create sample data for testing
    """
    np.random.seed(42)
    
    # Generate random independent variables
    X = np.random.randn(n_rows, n_vars)
    
    # Create coefficients
    true_coefficients = np.random.randn(n_vars) * 2
    
    # Generate dependent variable with some noise
    y = X @ true_coefficients + np.random.randn(n_rows) * 0.5
    
    # Add two dummy columns to ignore
    dummy_cols = np.random.randn(n_rows, 2)
    
    # Combine all data
    data = np.column_stack([y, X, dummy_cols])
    
    # Create column names
    columns = ['y'] + [f'v{i}' for i in range(1, n_vars + 1)] + ['ignore1', 'ignore2']
    
    # Save to CSV
    df = pd.DataFrame(data, columns=columns)
    df.to_csv('data3.csv', index=False)
    
    print(f"Sample data created: {n_rows} rows, {n_vars} independent variables + 1 dependent + 2 ignored columns")
    print("Saved as 'data3.csv'")

if __name__ == "__main__":
    # Uncomment the line below to create sample data for testing
    # create_sample_data(n_rows=500, n_vars=25)
    
    model, coefficients, intercept, num_variables = main()