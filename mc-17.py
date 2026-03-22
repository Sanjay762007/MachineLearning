import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression

# Dataset
data = {
    'RAM':[2,3,4,6,8,12],
    'Price':[5000,7000,9000,15000,20000,30000]
}

df = pd.DataFrame(data)

X = df[['RAM']]
y = df['Price']

# Train model
model = LinearRegression()
model.fit(X,y)

# Prediction
pred = model.predict(pd.DataFrame({'RAM':[10]}))
print("Predicted Mobile Price:", pred)

# Graph
plt.scatter(X,y)
plt.plot(X, model.predict(X))
plt.xlabel("RAM (GB)")
plt.ylabel("Mobile Price")
plt.title("Mobile Price Prediction")
plt.show()
