import numpy as np

# Given:
# Input vectors X: N by p NumPy array where N counts examples and p counts features
# Initial centroids Z: k by p NumPy array where k counts centroids
# Return:
# Final centroids Z output by the k-means algorithm
def kmeans(X, k, max_iter=30, tol=1e-4):
    objectives = []

    N, d = X.shape

    # initialize group representatives
    initial = np.random.choice(N, k, replace=False)
    reps = X[initial, :].astype(float)

    Jprev = np.inf

    for iter in range(max_iter):

        # assign points
        X_sq = np.sum(X**2, axis=1)[:, None]
        reps_sq = np.sum(reps**2, axis=1)[None, :]
        D = X_sq + reps_sq - 2 * X @ reps.T

        assignment = np.argmin(D, axis=1)

        # update representatives
        for j in range(k):
            group = X[assignment == j]
            if len(group) > 0:
                reps[j] = np.mean(group, axis=0)

        # objective
        distances_sq = np.sum((X - reps[assignment])**2, axis=1)
        J = np.sum(distances_sq) / N

        objectives.append(J)

        if np.isfinite(Jprev) and abs(J - Jprev) <= tol * max(1.0, Jprev):
            break

        Jprev = J

    return assignment, reps, objectives


