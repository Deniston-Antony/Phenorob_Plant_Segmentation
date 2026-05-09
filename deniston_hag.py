import numpy as np


x = np.array([[1,2], [2,3], [3,4], [4,5], [5,6]])
X = np.concatenate((np.ones((x.shape[0], 1)), x), axis=1)
theta = np.zeros((X.shape[1], 1))
print(X.shape[1])
print(np.ones((3,1)))
print(theta)