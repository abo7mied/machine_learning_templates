import numpy as np
from kmeans import kmeans
import matplotlib.pyplot as plt

# take input d-dimensional vectors: x1, x2, ..., xN
rng = np.random.default_rng(215)
N = 5000
p = 4
d = 2
amp = 2
y_int = 10
x_int = 10
rand_coeff = 0.1
num_cycles = 4

if N % (2 * p) != 0:
    raise ValueError("N must be divisible by 2*p.")

x = np.linspace(
    0, num_cycles * 2*np.pi, N // (2 * p), endpoint=False
)
x = np.repeat(x, p)

amp1 = 5.0
amp2 = 2

t = (x - x.min()) / (x.max() - x.min())
amplitude = amp1 + (amp2 - amp1) * t

X1 = np.column_stack([
    x + x_int,
    y_int + amplitude * np.sin(x) + rand_coeff * rng.random(x.size),
])
X2 = np.column_stack([
    x + x_int,
    y_int - amplitude * np.sin(x) + rand_coeff * rng.random(x.size),
])

X = np.vstack([X1, X2]).astype(np.float64)
assert X.shape == (N, d)

K = 2
# form a similarity matrix W such that
# (W)_{ij} = exp(-dist(xi, xj))
# Use normalized coordinates for clustering; keep X for plotting.
Z = X - X.mean(axis=0)
y_scale = np.max(np.abs(Z[:, 1]))

if y_scale == 0:
    raise ValueError("amp=0 makes the two paths identical.")

Z[:, 1] /= y_scale

# Direct differences avoid cancellation caused by large offsets.
delta = Z[:, None, :] - Z[None, :, :]
dist_sq = np.sum(delta**2, axis=2)

k_neighbors = 24
T = np.empty_like(Z)

for i in range(len(Z)):
    # Nearby points, excluding coincident points.
    order = np.argsort(dist_sq[i])
    ids = order[dist_sq[i, order] > 1e-20][:k_neighbors]

    if len(ids) < 3:
        raise ValueError("Too few distinct neighbors to estimate a tangent.")

    V = Z[ids] - Z[i]
    directions = V / np.linalg.norm(V, axis=1, keepdims=True)

    # Perpendicular distances to candidate lines through point i.
    residual_sq = (
        V[:, 0, None] * directions[None, :, 1]
        - V[:, 1, None] * directions[None, :, 0]
    )**2

    # Fit the best-supported half of the neighborhood:
    # near a crossing, avoid averaging both branches.
    m = max(3, len(ids) // 2)
    scores = np.sort(residual_sq, axis=0)[:m].mean(axis=0)
    best = np.argmin(scores)
    selected = np.argsort(residual_sq[:, best])[:m]

    P = np.vstack([Z[i], Z[ids[selected]]])
    P -= P.mean(axis=0)
    _, _, vt = np.linalg.svd(P, full_matrices=False)
    T[i] = vt[0]  # Unit tangent; its sign doesn't matter.
# Penalize nearby points whose tangent directions differ.
# dist_sq must contain ONLY the original squared Euclidean distances.
alignment = np.clip(T @ T.T, -1, 1)

sigma = 0.1
direction_strength = 10.0

W = (
    np.exp(-dist_sq / (2 * sigma**2))
    * np.exp(-direction_strength * (1 - alignment**2))
)
np.fill_diagonal(W, 0)


# form a degree matrix of W: a diagonal matrix D
# whose entries are the rows sums of W:
# D = diag(sum_j (W)_{1j}, ..., sum_j (W)_{Nj})
D = np.diag(np.sum(W, axis=1))

# form the normalized Laplacian L = D^{-1/2}(D - W)D^{-1/2}
D_inv_sqrt = np.diag(1 / np.sqrt(np.diag(D)))

L = D_inv_sqrt @ (D - W) @ D_inv_sqrt

# obtain the eigenpairs of L; let the spectral embeddings
# be the eigenvectors v1, v2, ..., vk corresponding to the smallest eigenvalues
eigenvalues, eigenvectors = np.linalg.eig(L)

# the spectral embeddings are the centroids; 
# do kmeans on those, and
# assign k clusters based on the spectral embeddings
indices = np.argsort(eigenvalues.real)[:K]
U = eigenvectors[:, indices].real

def best_kmeans(X, k, n_runs=30):
    best_assignment = None
    best_reps = None
    best_objective = np.inf

    for _ in range(n_runs):
        assignment, reps, objectives = kmeans(X, k)

        final_objective = objectives[-1]

        if final_objective < best_objective:
            best_assignment = assignment
            best_reps = reps
            best_objective = final_objective

    return best_assignment, best_reps

y_spectral, _ = best_kmeans(U, K)

plt.scatter(X[:, 0], X[:, 1], s=10, c=y_spectral)
plt.margins(x=0.04, y=0.04)
plt.title('Spectral clustering')
plt.tight_layout()
plt.show()