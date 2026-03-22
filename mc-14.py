import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression

# Dataset
data = {
    'Size':[600,800,1000,1200,1500,1800],
    'Price':[150000,200000,250000,300000,350000,400000]
}

df = pd.DataFrame(data)

X = df[['Size']]
y = df['Price']

# Train model
model = LinearRegression()
model.fit(X,y)

# Predict price
pred = model.predict(pd.DataFrame({'Size':[1400]}))
print("Predicted House Price:", pred)

# Plot graph
plt.scatter(X,y)
plt.plot(X, model.predict(X))
plt.xlabel("House Size")
plt.ylabel("House Price")
plt.title("House Price Prediction")
plt.show()
