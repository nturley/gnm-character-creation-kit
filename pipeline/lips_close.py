"""The source images have a closed mouth, but the fitted head can leave a sliver open. Find any inside of the mouth that shows
through the front camera and bring the lips together there. Runs after shape_refine and changes d3.npy.

Blender smooths the head once before rendering, which pulls thin lip edges back, so the gap is measured on the smoothed surface.
Closing the unsmoothed mesh is not enough: the render still showed teeth."""
import ctypes as ct, os
import bpy, cv2, numpy as np

lib = ct.CDLL(os.path.join(os.path.dirname(os.path.abspath(__file__)), "_native", "ras.so")); ptr = lambda a: a.ctypes.data_as(ct.c_void_p)
D = np.load("all.npz"); C0 = np.load("canon.npy"); d0 = np.load("d3.npy"); d = d0.copy(); VN = list(D["vgn"]); G = D["vg"]; G = G if G.shape[0] == len(VN) else G.T; g = lambda k: G[VN.index(k)] > .5
up, lo, skin = g("upper_lip"), g("lower_lip"), g("skin_exterior"); i = list(D["names"]).index("front"); m = g("hockey_mask"); X0, F = D["one"][i], D["F"][i]
a, b = C0[m], X0[m]; U, _, Vt = np.linalg.svd((a - a.mean(0)).T @ (b - b.mean(0))); R = (U @ np.diag([1, 1, np.sign(np.linalg.det(U @ Vt))]) @ Vt).T
W, H, PER_MM = 1600, 1000, 16; px = 1 / PER_MM; near_mouth = np.abs(C0 - C0[up | lo].mean(0)).max(1) < .05
Q = D["quads"]; Q = Q[near_mouth[Q].all(1)]; used, faces = np.unique(Q, return_inverse=True); faces = faces.reshape(Q.shape); lips = up | lo
flat = lambda X: X[:, :2] / X[:, 2:] * F
mid = flat(X0)[lips].mean(0); zoom = PER_MM * 1000 * X0[lips][:, 2].mean() / F[0]
bpy.ops.wm.read_factory_settings(use_empty=True); mesh = bpy.data.meshes.new("mouth"); mesh.from_pydata(X0[used].tolist(), [], faces.tolist())
mesh.attributes.new("outside", "FLOAT", "POINT").data.foreach_set("value", skin[used].astype(np.float32))
ob = bpy.data.objects.new("mouth", mesh); bpy.context.collection.objects.link(ob); ob.modifiers.new("smooth", "SUBSURF").levels = 1   # same as render.py


def opening(d):
    """Pixels where the inside of the mouth shows between the lips, and where each unsmoothed point falls in the same picture."""
    X = X0 + d @ R.T; mesh.vertices.foreach_set("co", X[used].astype(np.float32).ravel()); mesh.update(); dg = bpy.context.evaluated_depsgraph_get(); dg.update(); e = ob.evaluated_get(dg); s = e.to_mesh(); s.calc_loop_triangles()
    v = np.zeros(len(s.vertices) * 3, np.float32); s.vertices.foreach_get("co", v); v = v.reshape(-1, 3); t = np.zeros(len(s.loop_triangles) * 3, np.int32); s.loop_triangles.foreach_get("vertices", t); t = t.reshape(-1, 3); out = np.zeros(len(v), np.float32); s.attributes["outside"].data.foreach_get("value", out); e.to_mesh_clear()
    put = lambda p: (p - mid) * zoom + [W / 2, H / 2]
    xy = np.ascontiguousarray(put(flat(v))[t], np.float32); at = np.ascontiguousarray(np.dstack([v[t][..., 2:], out[t][..., None]]), np.float32)
    o = np.zeros((H, W, 2), np.float32); z = np.full((H, W), 1e9, np.float32); k = np.zeros((H, W), np.uint8); lib.ras(len(xy), ptr(xy), ptr(at), 2, 0, W, H, ptr(o), ptr(z), ptr(k))
    P = put(flat(X)); q = P[lips]; box = np.zeros((H, W), bool); box[int(q[:, 1].min()):int(q[:, 1].max()), int(q[:, 0].min()):int(q[:, 0].max())] = True
    return ((k == 0) | (o[..., 1] < .5)) & box, P


hole, P = opening(d); area = hole.sum() * px * px; print(f"mouth open by up to {hole.sum(0).max() * px:.2f} mm, {area:.2f} square mm showing")
rows = np.arange(H)[:, None]; step = 0
while area >= .05 and step < 40:
    h = hole.sum(0).astype(np.float32); cx = np.nonzero(h)[0]; cy = np.interp(np.arange(W), cx, (hole * rows).sum(0)[cx] / h[cx])
    gap = cv2.GaussianBlur(cv2.dilate(h[None], np.ones((1, 61))), (0, 0), 25)[0]   # a smooth amount along the mouth
    x = np.clip(P[:, 0].round().astype(int), 0, W - 1); near = np.exp(-((P[:, 1] - cy[x]) * px / 5) ** 2 / 2) * np.exp(-np.maximum(np.abs(C0[:, 2] - C0[lips][:, 2].max()) * 1000 - 6, 0) ** 2 / 50) * (skin | g("mouth_sock")) * near_mouth
    down = np.where(up, 1., np.where(lo, -1., np.where(P[:, 1] < cy[x], 1., -1.))); move = (gap[x] * .35 + .8) * px / 1000 * near * -down * (gap[x] > .3)
    d = d + move[:, None] * np.array([[0, 1., 0]]); hole, P = opening(d); area = hole.sum() * px * px; step += 1
most = np.linalg.norm(d - d0, axis=1).max() * 1000; print(f"after {step} steps {area:.2f} square mm showing, largest move {most:.2f} mm")
if area >= .05 or most > 2.5: print("WARNING: the mouth did not close cleanly. Check the lips in out/check_2_shape.jpg.")
np.save("d3.npy", d)
