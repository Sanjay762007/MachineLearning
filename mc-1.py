import pandas as pd
import numpy as np
data = {
    'Sky': ['Sunny','Sunny','Rainy','Sunny'],
    'Temp': ['Warm','Warm','Cold','Warm'],
    'Humidity': ['Normal','High','High','High'],
    'Wind': ['Strong','Strong','Strong','Weak'],
    'Play': ['Yes','Yes','No','Yes']
}
df = pd.DataFrame(data)
print("Training Data:\n")
print(df)

data = np.array(df)

features = data[:,:-1]
target   = data[:,-1]

for i in range(len(target)):
    if target[i] == "Yes":
        hypothesis = features[i].copy()
        break
print("\nInitial Hypothesis:", hypothesis)
for i in range(len(features)):
    if target[i] == "Yes":
        for j in range(len(hypothesis)):
            if hypothesis[j] != features[i][j]:
                hypothesis[j] = '?'
print("\nFinal Hypothesis:", hypothesis)
