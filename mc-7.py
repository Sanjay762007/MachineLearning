import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix

# Simple dataset
data = {
    'Hours':[1,2,3,4,5,6,7,8],
    'Pass':[0,0,0,0,1,1,1,1]
}

df = pd.DataFrame(data)

X = df[['Hours']]
y = df['Pass']

# Train model
model = LogisticRegression()
model.fit(X,y)

# Prediction
y_pred = model.predict(X)

# Confusion Matrix
print("Confusion Matrix:")
print(confusion_matrix(y,y_pred))

# Plot data points
plt.scatter(df['Hours'],df['Pass'])

# Logistic curve
y_prob = model.predict_proba(X)[:,1]
plt.plot(df['Hours'],y_prob)

plt.xlabel("Hours Studied")
plt.ylabel("Pass (0=Fail, 1=Pass)")
plt.title("Logistic Regression Graph")

plt.show()


      
      
