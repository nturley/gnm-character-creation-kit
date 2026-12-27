"""Add the shape corrections to every view of the fitted head."""
import numpy as np
D = dict(np.load("all.npz")); d = np.load("d3.npy"); C0 = np.load("canon.npy"); VN = list(D["vgn"])
G = D["vg"]; G = G if G.shape[0] == len(VN) else G.T; m = G[VN.index("hockey_mask")] > .5
for i in range(len(D["one"])):
    a, b = C0[m], D["one"][i][m]
    U, S, Vt = np.linalg.svd((a - a.mean(0)).T @ (b - b.mean(0))); e = np.sign(np.linalg.det(U @ Vt))
    D["one"][i] += d @ (U @ np.diag([1, 1, e]) @ Vt)
np.savez("shape_v2.npz", **D)
