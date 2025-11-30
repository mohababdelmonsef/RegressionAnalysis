import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score
from scipy import stats

class MultipleLinearRegression:
    def __init__(self):
        self.coef_ = None
        self.intercept_ = None
        self.mse = None
        self.r2 = None
        self.X = None
        self.y = None
        self.y_pred = None
        self.residuals = None
        self.n = None
        self.p = None

    def fit(self, X, y):
        self.X = X
        self.y = y
        self.n = X.shape[0]
        self.p = X.shape[1]

        # Add intercept column
        X_with_intercept = np.c_[np.ones(X.shape[0]), X]

        # Normal equation
        X_transpose = X_with_intercept.T
        self.coef_ = np.linalg.inv(X_transpose.dot(X_with_intercept)).dot(X_transpose).dot(y)

        self.intercept_ = self.coef_[0]

        # Predict and evaluate
        self.y_pred = self.predict(X)
        self.residuals = y - self.y_pred
        self.mse = mean_squared_error(y, self.y_pred)
        self.r2 = r2_score(y, self.y_pred)

    def predict(self, X):
        X_with_intercept = np.c_[np.ones(X.shape[0]), X]
        return X_with_intercept.dot(self.coef_)

    def get_metrics(self):
        metrics = {
            'Intercept (Beta_0)': self.intercept_,
            'Mean Squared Error': self.mse,
            'R-squared': self.r2
        }
        for i, coef in enumerate(self.coef_[1:], start=1):
            metrics[f'Coefficient for X{i} (Beta_{i})'] = coef
        return metrics

    def plot(self, X, y):
        fig = plt.figure(figsize=(10, 7))
        ax = fig.add_subplot(111, projection='3d')

        # Scatter actual data
        ax.scatter(X[:, 0], X[:, 1], y, color='blue', label='Actual')

        # Create prediction surface
        x1_range = np.linspace(X[:, 0].min(), X[:, 0].max(), 20)
        x2_range = np.linspace(X[:, 1].min(), X[:, 1].max(), 20)
        x1_grid, x2_grid = np.meshgrid(x1_range, x2_range)
        grid_input = np.c_[x1_grid.ravel(), x2_grid.ravel()]
        y_pred_grid = self.predict(grid_input).reshape(x1_grid.shape)

        # Plot surface
        ax.plot_surface(x1_grid, x2_grid, y_pred_grid, alpha=0.5, color='red')

        ax.set_xlabel('Age')
        ax.set_ylabel('Experience')
        ax.set_zlabel('Salary')
        plt.title('3D Regression Plot')
        plt.legend()
        plt.show()

    def anova(self):
        if self.y is None or self.y_pred is None:
            raise ValueError("Model must be fitted first.")

        y_mean = np.mean(self.y)
        n = self.n
        p = self.p

        # Total Sum of Squares
        SST = np.sum((self.y - y_mean) ** 2)

        # Regression Sum of Squares
        SSR = np.sum((self.y_pred - y_mean) ** 2)

        # Error Sum of Squares
        SSE = np.sum((self.y - self.y_pred) ** 2)

        # Degrees of freedom
        df_regression = p
        df_error = n - p - 1
        df_total = n - 1

        # Mean squares
        MSR = SSR / df_regression
        MSE = SSE / df_error

        # F-statistic and p-value
        F = MSR / MSE
        p_value = stats.f.sf(F, df_regression, df_error)

        # Create ANOVA table
        anova_table = pd.DataFrame({
            'Source': ['Regression', 'Residual', 'Total'],
            'Sum of Squares': [SSR, SSE, SST],
            'Degree of Freedom': [df_regression, df_error, df_total],
            'Mean Square': [MSR, MSE, " "],
            'F-Statistic': [F, " ", " "],
            'p-value': [p_value, " ", " "]
        })

        return anova_table

    def hypothesis_test(self, alpha=0.05):

        if self.y is None or self.y_pred is None:
            raise ValueError("Model must be fitted first.")

        # Get F-statistic from ANOVA
        anova_table = self.anova()
        F_stat = anova_table.loc[0, 'F-Statistic']

        # Degrees of freedom
        df_regression = self.p
        df_error = self.n - self.p - 1

        # Calculate critical value
        F_critical = stats.f.ppf(1 - alpha, df_regression, df_error)

        # Determine conclusion
        if F_stat > F_critical:
            conclusion = ("Since F_0 > F_c, we reject the null hypothesis.\n"
                        "Therefore, the regression model is significant (at least one predictor has an effect).")
        else:
            conclusion = ("Since F_c > F_0, we fail to reject the null hypothesis.\n"
                         "Therefore, the regression model is not significant.")

        # Print results
        print("="*50)
        print(" Hypothesis Testing Results (Overall Model) ")
        print("="*50)
        print(f"{'Null Hypothesis (H_0):':<30} All coefficients = 0 (no effect)")
        print(f"{'Alternative Hypothesis (H_a):':<30} At least one coefficient ≠ 0")
        print("-"*50)
        print(f"{'F-statistic (F_0):':<30} {F_stat:.4f}")
        print(f"{'Critical value (F_c):':<30} {F_critical:.4f}")
        print("-"*50)
        print(conclusion)
        print("="*50)

    def interval_estimation(self, alpha=0.05, sigma=None):

        if self.coef_ is None:
            raise ValueError("Model must be fitted first.")

        # Calculate necessary values
        X_with_intercept = np.c_[np.ones(self.X.shape[0]), self.X]
        XTX_inv = np.linalg.inv(X_with_intercept.T @ X_with_intercept)
        se = np.sqrt(np.diag(XTX_inv))

        intervals = {}

        if sigma is None:
            # Use t-distribution when sigma is unknown
            t_value = stats.t.ppf(1 - alpha/2, self.n - self.p - 1)
            for i, coef in enumerate(self.coef_):
                ci_lower = coef - t_value * np.sqrt(self.mse) * se[i]
                ci_upper = coef + t_value * np.sqrt(self.mse) * se[i]
                intervals[f'Beta_{i}'] = [ci_lower, ci_upper]
        else:
            # Use normal distribution when sigma is known
            z_value = stats.norm.ppf(1 - alpha/2)
            for i, coef in enumerate(self.coef_):
                ci_lower = coef - z_value * sigma * se[i]
                ci_upper = coef + z_value * sigma * se[i]
                intervals[f'Beta_{i}'] = [ci_lower, ci_upper]

        return intervals

# Load dataset
Originaldf = pd.read_csv(r"C:\Users\LENOVO\Desktop\file\Employee_Salary_Dataset.csv")
df = Originaldf.drop(['ID', 'Gender'], axis=1)

# Prepare features and target
X = df[['Age', 'Experience_Years']].values
y = df['Salary'].values

# Split data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Create and train model
mlr_model = MultipleLinearRegression()
mlr_model.fit(X_train, y_train)

# Print metrics
print("\nModel Metrics:")
for key, value in mlr_model.get_metrics().items():
    print(f"{key}: {value:.4f}")

# Predict on test data
y_pred_test = mlr_model.predict(X_test)
print("\nPredicted Salaries on Test Set:")
print(y_pred_test)

# Print ANOVA table
print("\nANOVA Table:")
print(mlr_model.anova())

# Perform hypothesis test
print("\nHypothesis Test:")
mlr_model.hypothesis_test()

# Get confidence intervals
print("\nConfidence Intervals (unknown sigma):")
print(mlr_model.interval_estimation())

# Plot the regression surface
mlr_model.plot(X_test, y_test)