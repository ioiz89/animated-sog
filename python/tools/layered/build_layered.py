"""A layered .asog v2 (prototype): every clip's splats split by screen share (share_full.py) into layers - the top
60 % (layer 0, the base a player always loads), the next 20 % (1) and the rest (2) - each written as a clip of its
own (clip k*3+L, same timing, manifest clip "layer": L), so each layer is a v2 segment of its own that a player can
fetch by one Range request and draw on top of the others. All layers together are the whole model.

    python build_layered.py --trigsbin model/ck13_full.trigsbin --shares shares --clips 0-8 --out ck13_layered_31s.asog
        [--split 0.6,0.8] [--single ck13_base_31s.asog]

--single also writes the same clips unlayered, for comparison. Encoding: the B combo (qp 2, qa 8, mbits 12,
tbits 10, lsbits 7), no pruning. A 40 % base looked too thin on its own; fitting the base's colour, opacity and
size to the full model helped the base alone (+0.9 dB) but cost 0.4-1 dB with every layer on screen, so it is not done.
"""
import argparse, copy, importlib
from pathlib import Path
import numpy as np
from asog import trigs

E = importlib.import_module("asog.encode")
ap = argparse.ArgumentParser()
ap.add_argument("--trigsbin", required=True)
ap.add_argument("--shares", required=True)
ap.add_argument("--clips", required=True)
ap.add_argument("--split", default="0.6,0.8")
ap.add_argument("--out", required=True)
ap.add_argument("--single")
a = ap.parse_args()
lo, hi = (int(x) for x in a.clips.split("-"))
ks = list(range(lo, hi + 1))
cuts = [float(x) for x in a.split.split(",")]
L = len(cuts) + 1

full = trigs.read(a.trigsbin)
rows = np.concatenate([np.nonzero(full.clip == k)[0] for k in ks])
man = full.manifest
fps = man["timeline"]["frameRate"]
# the excerpt's time starts at 0 where the first clip's core starts (its cross-fade in from the clip before, which is
# not in the file, falls before 0) and loops where the last clip's core ends; a soundtrack starts start / fps later
start = man["clips"][lo]["global"]["coreFrameStart"] if lo > 0 else 0
end = man["clips"][hi]["global"]["coreFrameEndExclusive"] - start
print(f"excerpt: timeline frames {start}..{start + end}, soundtrack offset {start / fps:.4f} s", flush=True)

def shift(c):
    g = c["global"]
    for key in list(g):
        k = key.lower()   # frameStart as well as coreFrameStart
        if k.endswith("framestart") or k.endswith("frameendexclusive"):
            g[key] -= start
        elif k.endswith("timestart") or k.endswith("timeend"):
            g[key] -= start / fps
    return c

def runtime(layered):
    # the whole take: the file's own arrays (a copy of 120M splats would need another ~30 GB)
    sub = full if len(rows) == full.count else full.take(rows)
    m = copy.deepcopy(man)
    m["timeline"] = dict(m["timeline"], totalFrames=end, durationSeconds=end / fps)
    sub.clip = sub.clip - lo if lo else sub.clip   # a splat's clip is the position of its manifest entry: the excerpt's clips from 0
    if not layered:
        m["clips"] = [dict(shift(copy.deepcopy(man["clips"][k])), index=k - lo) for k in ks]
        return sub, m
    layer = np.empty(len(rows), np.int64)
    off = 0
    for k in ks:
        share = np.load(Path(a.shares) / f"share_{k}.npy")
        n = len(share)
        rank = np.empty(n); rank[np.argsort(-share)] = np.arange(n) / n
        layer[off:off + n] = np.searchsorted(cuts, rank, side="right")
        off += n
    sub.clip = sub.clip * L + layer
    clips = []
    for k in ks:
        for l in range(L):
            c = shift(copy.deepcopy(man["clips"][k]))
            c.update(id=f"{c['id']}_L{l}", index=(k - lo) * L + l, layer=l)
            clips.append(c)
    m["clips"] = clips
    return sub, m

def encode(layered, path):
    sub, m = runtime(layered)
    sub.manifest = m
    real = E.trigs.read
    E.trigs.read = lambda p: sub
    try:
        st = E.encode("layered", path, qp=2, qa=8, prune=0, mbits=12, tbits=10, lsbits=7, streaming=True)
    finally:
        E.trigs.read = real
    print(f"{path}: {st.bytes / 1e6:.1f} MB, {st.count} splats", flush=True)

encode(True, a.out)
if a.single:
    encode(False, a.single)
print("done", flush=True)
