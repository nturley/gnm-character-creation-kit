"""Fit the head again with several lens settings and compare them. The fitter never changes the lens it is given, and a wrong
one shows up as a face that is too long from one side and too short from another.
   lens_test.py 1.6 3.0 4.0      (the lens already in use is included for comparison; needs the fit stage to have run)"""
import json, os, shutil, subprocess, sys
import numpy as np

here = os.getcwd(); pipe = os.environ["PYTHONPATH"].split(os.pathsep)[0]; cfg = json.load(open(os.environ["KIT_CHARACTER"], encoding="utf-8")); now = cfg.get("fit", {}).get("lens_scale", 4.0)


def score(folder):
    D = np.load(os.path.join(folder, "all.npz")); L = np.load(os.path.join(folder, "lmi.npy")); VN = list(D["vgn"]); G = D["vg"]; G = G if G.shape[0] == len(VN) else G.T; g = lambda k: G[VN.index(k)][L] > .5
    left = g("left"); face = g("hockey_mask") & left; diff = []; err = []
    for i in range(len(D["names"])):
        X = D["one"][i]; P = (X[:, :2] / X[:, 2:] * D["F"][i] + [864, 1152])[L]; S = D["pts"][i]; k = D["F"][i][0] / X[:, 2].mean() / 1000
        h = lambda p: p[g("chin_region") & left][:, 1].max() - p[g("left_orbital_region") & left][:, 1].mean(); n = lambda p: p[g("nose_region") & left][:, 1].max() - p[g("left_orbital_region") & left][:, 1].mean()
        e = (P - S)[face]; diff.append([(h(P) - h(S)) / k, (n(P) - n(S)) / k]); err.append(np.linalg.norm(e - np.median(e, 0), axis=1).mean() / k)
    return list(D["names"]), np.array(diff), np.array(err)


rows = [(now, here)]
for lens in [float(a) for a in sys.argv[1:]]:
    d = os.path.join(here, f"lens_{lens:g}"); os.makedirs(d, exist_ok=True)
    if not os.path.exists(os.path.join(d, "all.npz")):
        for f in ("fit_1.pkl", "views.json"): shutil.copy(os.path.join(here, f), d)
        shutil.copytree(os.path.join(here, "fr"), os.path.join(d, "fr"), dirs_exist_ok=True)
        for step in ("guess", "solve"): subprocess.run([sys.executable, os.path.join(pipe, "fit_head.py"), step], cwd=d, env=dict(os.environ, KIT_LENS=str(lens)), check=True)
        for f in ("fit_1.pkl", "fit_2.pkl"): os.remove(os.path.join(d, f))
    rows.append((lens, d))
names = score(here)[0]; print("\nRESULT  face height error in mm by view (model minus image); steadier and nearer 0 is better"); print("  lens  " + " ".join(f"{n:>6s}" for n in names) + "  spread  nose  landmarks")
for lens, d in sorted(rows):
    _, h, e = score(d); print(f"{lens:6g}  " + " ".join(f"{x:+6.1f}" for x in h[:, 0]) + f"{h[:, 0].std():8.2f}{h[:, 1].mean():+6.2f}{e.mean():11.2f}" + ("   <- in use" if d == here else ""))
