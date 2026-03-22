import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression

data = {
    'Experience':[1,2,3,4,5,6,7,8],
    'Salary':[20000,25000,30000,35000,40000,45000,50000,55000]
}

df = pd.DataFrame(data)

X = df[['Experience']]
y = df['Salary']

model = LinearRegression()
model.fit(X,y)

# Correct prediction
pred = model.predict(pd.DataFrame({'Experience':[9]}))
print("Predicted Salary:", pred)

plt.scatter(df['Experience'], df['Salary'])
plt.plot(df['Experience'], model.predict(X))

plt.xlabel("Experience")
plt.ylabel("Salary")
plt.title("Linear Regression")

plt.show()
