import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# 1. Load the Data
data = pd.read_csv('D:\student_exam_dataset.csv')
X = data['Study_Hours']
y = data['Final_Exam_Score']


# 2. Initialization
m = 0
b = 0
learning_rate = 0.01
epochs = 5000
precision = 1e-7  # <--- NEW: The "effectively zero" threshold
error = []
n = float(len(X))

# 3. Gradient Descent Algorithm with Stopping Condition
for i in range(epochs):
    y_hat = m * X + b
    
    mse = (1/n) * np.sum((y - y_hat)**2)
    error.append(mse)
    
    # Calculate Gradients
    derivative_m = (-2/n) * np.sum(X * (y - y_hat))
    derivative_b = (-2/n) * np.sum(y - y_hat)
    
    # Calculate the potential update (the "Step")
    step_m = learning_rate * derivative_m
    step_b = learning_rate * derivative_b
    
    # Stopping Condition logic
    # If the change is smaller than our precision, we've reached the bottom
    if abs(step_m) < precision and abs(step_b) < precision:
        print(f"Stopping early at epoch {i} because the gradient vanished.")
        break
    
    # Update weights
    m = m - step_m
    b = b - step_b

x_line = np.linspace(min(X), max(X), 100)
y_line = m * x_line + b
# 4. Final Output
print(f"Final Optimized Slope (m): {m}")
print(f"Final Optimized Intercept (b): {b}")




# Plotting
plt.figure(1)
plt.scatter(X,y)
plt.title("Preperation in hours v/s Test result")
plt.figure(2)
plt.scatter(X,y)
plt.title("Preperation in hours v/s Test result")
plt.plot(x_line,y_line,color='red')
plt.figure(3)
plt.plot(error)
plt.title('Error Curve with Early Stopping')
plt.xlabel('Epochs')
plt.ylabel('MSE')

plt.show()