# Expectation Maximization Algorithm

import numpy as np
import matplotlib.pyplot as plt
from sklearn.mixture import GaussianMixture

# Simple dataset
X = np.array([[1],[2],[3],[10],[11],[12]])

# Apply EM using Gaussian Mixture
model = GaussianMixture(n_components=2)
model.fit(X)

# Predict clusters
labels = model.predict(X)

print("Cluster labels:", labels)

# Plot
plt.scatter(X, [0]*len(X), c=labels)
plt.title("Expectation Maximization Clustering")
plt.show()



