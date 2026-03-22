import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression

data={
    "Age":[1,2,3,4,5,6,7,8],
    "Price":[20000,18000,15000,13000,12000,10000,9000,6000]
    }
df=pd.DataFrame(data)

X=df[["Age"]]
Y=df["Price"]

model=LinearRegression()
model.fit(X,Y)

pred=model.predict(pd.DataFrame(({"Age":[9]})))
print("Predicted Car Price:",pred)

plt.scatter(X,Y)
plt.plot(X,model.predict(X))
plt.xlabel("Age")
plt.ylabel("Price")
plt.title("Car Price Prediction")
plt.show()
                   




