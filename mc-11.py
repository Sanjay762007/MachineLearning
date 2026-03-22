import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score,confusion_matrix

data={
    "Income":[20000,25000,30000,35000,40000,45000,50000,55000],
    "CreditScore":[0,0,0,0,1,1,1,1]
    }
df=pd.DataFrame(data)

X=df[["Income"]]
Y=df["CreditScore"]

model=LogisticRegression()
model.fit(X,Y)

y_pred=model.predict(X)

print("Confusion Matrix:")
print(confusion_matrix(Y,y_pred))

print("Accuracy:",accuracy_score(Y,y_pred))


plt.scatter(X,Y)

y_prob=model.predict_proba(X)[:,1]

plt.plot(X,y_prob)
plt.xlabel("Income")
plt.ylabel("CreditScore(0=Bad,1=Good)")
plt.title("Credit Score Classification")
plt.show()
