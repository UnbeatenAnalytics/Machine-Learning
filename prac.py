import numpy as np

a = np.array([1,2,3])
b = np.array([4,5,6])

# print(np.sqrt(np.dot(b-a, b-a)))

X = np.array([[1,2],[2,3],[3,4],[4,5],[5,6]])
cluster_group = np.array([0,1,1,0,0])
for type in np.unique(cluster_group):
    print(type)

print(X[cluster_group == 0].mean(axis = 0))