import pandas as pd

# Dataset (dictionary format)
data = {
    'Sky'      : ['Sunny','Sunny','Rainy','Sunny'],
    'Temp'     : ['Warm','Warm','Cold','Warm'],
    'Humidity' : ['Normal','High','High','High'],
    'Wind'     : ['Strong','Strong','Strong','Weak'],
    'Play'     : ['Yes','Yes','No','Yes']
}

# Create DataFrame
df = pd.DataFrame(data)

# Attributes and Target
X = df.iloc[:,:-1].values
Y = df.iloc[:,-1].values

# Initialize Specific Hypothesis
S = list(X[0])

# Initialize General Hypothesis
G = [['?' for i in range(len(S))] for i in range(len(S))]

# Candidate Elimination Algorithm
for i in range(len(X)):
    
    if Y[i] == 'Yes':      # Positive Example
        for j in range(len(S)):
            if X[i][j] != S[j]:
                S[j] = '?'
                G[j][j] = '?'

    else:                  # Negative Example
        for j in range(len(S)):
            if X[i][j] != S[j]:
                G[j][j] = S[j]
            else:
                G[j][j] = '?'

# Remove useless hypotheses
G = [g for g in G if g != ['?','?','?','?']]

# Output
print("Specific Hypothesis:", S)
print("General Hypothesis:")
for g in G:
    print(g)
