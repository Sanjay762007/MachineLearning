import numpy as np
from sklearn.neural_network import MLPClassifier

# Simple dataset
X = np.array([
    [0,0],
    [0,1],
    [1,0],
    [1,1]
])

y = np.array([0,1,1,0])   # Output

# Create ANN model
model = MLPClassifier(hidden_layer_sizes=(2,), max_iter=5000)

# Train the model
model.fit(X,y)

# Test with new input
pred = model.predict([[1,0]])

print("Prediction:", pred)
