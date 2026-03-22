# Naive Bayes for Bank Loan Prediction (Corrected)

import pandas as pd
from sklearn.naive_bayes import GaussianNB

# Dataset
data = {
    'Income':[20000,30000,40000,50000,60000,70000],
    'LoanApproved':[0,0,0,1,1,1]
}

df = pd.DataFrame(data)

X = df[['Income']]
y = df['LoanApproved']

# Train model
model = GaussianNB()
model.fit(X,y)

# Correct Prediction (with column name)
pred = model.predict(pd.DataFrame({'Income':[45000]}))

print("Loan Approval Prediction (1=Approved, 0=Not Approved):", pred)
