"""Fit one GNM head to all views. Run as three separate processes so both big models never share memory.
   fit_head.py landmarks | guess | solve"""
import json, sys
from fit_lib import *

names = json.load(open("views.json")); step = sys.argv[1]
cfg = json.load(open(__import__("os").environ["KIT_CHARACTER"], encoding="utf-8")).get("fit", {})
if step == "landmarks":
    pre1(names, "fit_1.pkl")
elif step == "guess":
    pre2("fit_1.pkl", "fit_2.pkl", float(__import__("os").environ.get("KIT_LENS") or cfg.get("lens_scale", 4.0)))
else:
    import gnm.prediction.fitter.forward as fw
    o, p = pickle.load(open("fit_2.pkl", "rb"))
    lmi = np.asarray(o.landmarks.correspondences.indices)
    o, q = fit(o, p, cfg.get("steps", 2000)); pickle.dump((o, q), open("fit.pkl", "wb"))
    I = np.asarray(q.gnm.identity.value).reshape(-1, 253)[0]; E = np.asarray(q.gnm.expression.value).reshape(-1, 383)
    R = np.asarray(q.gnm.rotations.value).reshape(-1, 4, 3); T = np.asarray(q.gnm.translation.value).reshape(-1, 3); Em = E.mean(0)
    head = lambda r, t: np.asarray(gnm_np(identity=I, expression=Em, rotations=r, translation=t))
    J = gnm_jax.GNM.from_gnm(gnm_np); f = fw.landmark_fitting_forward(q, o, gnm_jnp=J)
    d = np.linalg.norm(np.asarray(f.landmarks_2d) - np.asarray(o.points), axis=-1)[0, :, 0]; m = np.asarray(o.landmark_mask)[0, :, 0]
    for n, a, k in zip(names, d, m):
        print(f"{n:6s} median landmark error {np.median(a[k]):.1f} px")
    np.savez("all.npz", names=names, I=I, E=E, Em=Em, R=R, T=T, one=np.stack([head(r, t) for r, t in zip(R, T)]),
             F=np.asarray(q.camera.focal_length.value).reshape(-1, 2), tri=np.asarray(gnm_np.triangles), quads=np.asarray(gnm_np.quads),
             vg=np.asarray(gnm_np.vertex_groups), vgn=[str(x) for x in gnm_np.vertex_group_names], pts=np.asarray(o.points)[0, :, 0])
    np.save("canon.npy", head(np.zeros((4, 3)), np.zeros(3))); np.save("lmi.npy", lmi); np.save("quv.npy", np.asarray(gnm_np.quad_uvs))
