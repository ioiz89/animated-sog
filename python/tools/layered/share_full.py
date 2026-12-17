"""Screen share of every splat of some clips of a .trigsbin: the sum of its blending weights over every pixel of
all 32 capture cameras, over every frame the clip is drawn in (its whole active range, cross-fades included, at the
clip's fade). Saved per clip as share_<k>.npy, in the order of the clip's rows in the file (np.nonzero(clip == k)).

    python share_full.py --trigsbin model/ck13_full.trigsbin --cams ref32.json --clips 0-8 --out shares
"""
import argparse, json, time
from pathlib import Path
import numpy as np
import torch
from gsplat import rasterization
from asog import decode, trigs
from asog.motion import bezier2, life_tau, quat_mul, screw, temporal_weight

ap = argparse.ArgumentParser()
ap.add_argument("--trigsbin", required=True)
ap.add_argument("--cams", required=True)
ap.add_argument("--clips", required=True, help="e.g. 0-8 or 3,5")
ap.add_argument("--out", default="shares")
a = ap.parse_args()
out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
dev = torch.device("cuda")
T = lambda x: torch.as_tensor(np.ascontiguousarray(x), dtype=torch.float32, device=dev)
ks = [int(x) for x in a.clips.split(",")] if "-" not in a.clips else list(range(int(a.clips.split("-")[0]), int(a.clips.split("-")[1]) + 1))

full = trigs.read(a.trigsbin)
cams = []
for c in json.loads(Path(a.cams).read_text())["cameras"]:
    v = np.eye(4); v[:3, :3] = np.array(c["R"]); v[:3, 3] = np.array(c["t"])
    fx, fy, cx, cy = c["params"]
    cams.append((T(v)[None], T([[fx, 0, cx], [0, fy, cy], [0, 0, 1]])[None], c["width"], c["height"]))

class Clips:
    def __init__(self, manifest, clip):
        self.manifest, self.clip = manifest, clip
    def weights(self, t):
        return decode.Asog.clip_weights(self, t)

for k in ks:
    if (out / f"share_{k}.npy").exists():
        continue
    t0 = time.time()
    rows = np.nonzero(full.clip == k)[0]
    src = full.take(rows)
    clips = Clips(src.manifest, src.clip)
    sig = np.exp(src.log_durations)
    g = src.manifest["clips"][k]["global"]
    share = np.zeros(len(rows))
    for f in range(g["activeFrameStart"], g["activeFrameEndExclusive"]):
        fade, lt = clips.weights(f / 30.0)
        dt = lt - src.times
        w = np.where(src.static, fade, fade * temporal_weight(dt, sig))
        i = np.nonzero(w > 0)[0]
        if not len(i):
            continue
        tau = life_tau(dt[i], sig[i])
        om, nu = bezier2(tau, src.omega[:, i]), bezier2(tau, src.nu[:, i])
        oo = (om * om).sum(1, keepdims=True); ok = oo >= 1e-8
        nu = np.where(ok, (nu * om).sum(1, keepdims=True) / np.where(ok, oo, 1) * om, nu)
        pos, qr = screw(src.means[i], src.anchors[i], om, nu, dt[i])
        q = quat_mul(qr, src.quats[i]); q /= np.linalg.norm(q, axis=1, keepdims=True)
        args = (T(pos), T(q), T(np.exp(src.log_scales[i])), T(src.opacity[i] * w[i]))
        acc = torch.zeros(len(i), device=dev, dtype=torch.float64)
        for V, K, W, H in cams:
            col = torch.ones(len(i), 1, device=dev, requires_grad=True)
            img, _, _ = rasterization(*args, col, V, K, W, H, sh_degree=None, packed=False,
                                      backgrounds=torch.zeros(1, 1, device=dev))
            img.sum().backward()
            acc += col.grad[:, 0].double()
        share[i] += acc.cpu().numpy()
    np.save(out / f"share_{k}.npy", share)
    print(f"clip {k}: {len(rows)} splats, never seen {100 * (share == 0).mean():.2f} %, {time.time() - t0:.0f} s", flush=True)
print("done", flush=True)
