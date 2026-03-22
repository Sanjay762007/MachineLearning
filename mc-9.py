# Compare Linear and Polynomial Regression

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures

# Manual dataset
data = {
    'X':[1,2,3,4,5,6,7,8],
    'Y':[2,4,5,4,5,7,8,9]
}

df = pd.DataFrame(data)

X = df[['X']]
y = df['Y']

# Linear Regression
lin_model = LinearRegression()
lin_model.fit(X,y)
y_lin = lin_model.predict(X)

# Polynomial Regression
poly = PolynomialFeatures(degree=2)
X_poly = poly.fit_transform(X)

poly_model = LinearRegression()
poly_model.fit(X_poly,y)
y_poly = poly_model.predict(X_poly)

# Plot
plt.scatter(X,y,label="Data")
plt.plot(X,y_lin,label="Linear Regression")
plt.plot(X,y_poly,label="Polynomial Regression")
plt.xlabel("X")
plt.ylabel("Y")
plt.title("Linear vs Polynomial Regression")
plt.legend()

plt.show()
