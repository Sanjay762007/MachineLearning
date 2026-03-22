# Future Sales Prediction using Linear Regression

import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression

# Step 1: Create Dataset (Month vs Sales)
data = {
    'Month':[1,2,3,4,5,6,7,8],
    'Sales':[200,220,250,270,300,320,350,370]
}

df = pd.DataFrame(data)

X = df[['Month']]
y = df['Sales']

# Step 2: Train Model
model = LinearRegression()
model.fit(X,y)

# Step 3: Predict Future Sales (Month 9)
future = model.predict(pd.DataFrame({'Month':[9]}))
print("Predicted Sales for Month 9:", future)

# Step 4: Plot Graph
plt.scatter(X,y)
plt.plot(X,model.predict(X))
plt.xlabel("Month")
plt.ylabel("Sales")
plt.title("Future Sales Prediction")
plt.show()
