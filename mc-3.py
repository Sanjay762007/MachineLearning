import pandas as pd
from sklearn.tree import DecisionTreeClassifier

data={
    "Outlook": [0,0,1,2,2,2,1,0],
    "Humidity":[1,1,1,1,0,0,0,1],
    "Wind":[0,1,0,0,0,1,1,0],
    "Play":[0,0,1,1,1,0,1,0]
}

df=pd.DataFrame(data)

X=df[["Outlook","Humidity","Wind"]]
y=df["Play"]

model=DecisionTreeClassifier(criterion="entropy")
model.fit(X,y)

sample=pd.DataFrame([[0,1,1]],columns=["Outlook","Humidity","Wind"])

prediction=model.predict(sample)

if prediction[0]==1:
    print("Prediction=Yes(Play Tennis)")
else:
    print("Prediction=No(Do not Play Tennis)")
    




