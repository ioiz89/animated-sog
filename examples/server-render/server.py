"""Server-side rendering of a TRiGS clip: the browser sends a camera and a time over a WebSocket, the server
evaluates the motion on the GPU, renders with gsplat (the trainer's rasteriser, full float precision from the
.trigsbin) and answers with a JPEG. Nothing but images leaves the server.

    python server.py clip.trigsbin [--port 8800] [--host 127.0.0.1]

Protocol (one request in flight per connection; the client sends the next one when a frame arrives):
  server -> client, on connect: JSON {"type": "info", duration, fps, frames, clips, splats, centre, radius}
  client -> server: JSON {"t": seconds, "w": px, "h": px, "fov": vertical degrees, "eye": [x,y,z],
                          "target": [x,y,z], "up": [x,y,z], "bg": [r,g,b] 0..1, "quality": 1..100}
                    in the display world, which is the file rotated 180 degrees about z (y up), as the web players show it
  server -> client: binary JPEG, then JSON {"type": "frame", "ms": render ms, "splats": drawn}

All clips are held on the GPU (float32, SH degree 1-3 in float16): about 240 bytes a splat.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import logging
import math
import threading
import time
from pathlib import Path

import numpy as np
import torch
import websockets
from gsplat import rasterization
from torchvision.io import encode_jpeg

from asog.container import read_manifest
from asog.motion import TEMPORAL_THRESHOLD
from asog.trigs import MAGIC, ZETA

log = logging.getLogger("render")
DEV = torch.device("cuda")
Z180 = torch.tensor([-1.0, -1.0, 1.0], device=DEV)   # display world = file rotated 180 degrees about z
MAX_PIXELS = 3840 * 2160


class Clip:
    """One clip's splats on the GPU (static and dynamic groups together, static rows flagged)."""

    def __init__(self, f, header, entry, xyzw):
        groups = [(kind, entry[kind]) for kind in ("static", "dynamic") if (entry.get(kind) or {}).get("count", 0) > 0]

        def tensor(t):
            f.seek(header.payload_offset + t["byteOffset"])
            a = np.frombuffer(f.read(t["byteLength"]), dtype=np.dtype(t["dtype"])).reshape(t["shape"])
            return torch.from_numpy(a.astype(np.float32)).to(DEV)

        parts = {k: [] for k in ("means", "scales", "quats", "opacity", "sh", "times", "log_dur", "anchors",
                                 "omega", "nu", "static")}
        for kind, g in groups:
            T, c = g["tensors"], g["count"]
            parts["means"].append(tensor(T["means"]).reshape(c, 3))
            parts["scales"].append(tensor(T["scales"]).reshape(c, 3).exp())
            q = tensor(T["quats"]).reshape(c, 4)
            parts["quats"].append(q[:, [3, 0, 1, 2]] if xyzw else q)
            parts["opacity"].append(torch.sigmoid(tensor(T["opacities"]).reshape(c)))
            sh0 = tensor(T["sh0"]).reshape(c, 1, 3)
            shn = tensor(T["shN"]).reshape(c, -1, 3) if "shN" in T else torch.zeros(c, 15, 3, device=DEV)
            parts["sh"].append(torch.cat([sh0, shn], 1).half())
            static = kind == "static"
            parts["static"].append(torch.full((c,), static, device=DEV))
            zero1, zero3 = torch.zeros(c, device=DEV), torch.zeros(c, 3, device=DEV)
            if static:
                parts["times"].append(zero1); parts["log_dur"].append(zero1); parts["anchors"].append(zero3)
                parts["omega"].append(torch.zeros(3, c, 3, device=DEV)); parts["nu"].append(torch.zeros(3, c, 3, device=DEV))
            else:
                parts["times"].append(tensor(T["times"]).reshape(c))
                parts["log_dur"].append(tensor(T["log_durations"]).reshape(c))
                parts["anchors"].append(tensor(T["anchors"]).reshape(c, 3))
                z = {k: tensor(T[k]).reshape(c, 3) for k in ZETA}
                parts["omega"].append(torch.stack([z["zeta_base_r"] + z[f"zeta_c{k}_r"] for k in range(3)]))
                parts["nu"].append(torch.stack([z["zeta_base_t"] + z[f"zeta_c{k}_t"] for k in range(3)]))
        for k, v in parts.items():
            setattr(self, k, torch.cat(v, 1 if k in ("omega", "nu") else 0))
        self.quats = self.quats / self.quats.norm(dim=1, keepdim=True).clamp_min(1e-12)
        self.sigma = self.log_dur.exp()
        self.count = len(self.means)


def bezier2(tau, c):
    t = tau.reshape(tau.shape + (1,) * (c[0].dim() - 1))
    u = 1 - t
    return u * u * c[0] + 2 * u * t * c[1] + t * t * c[2]


def quat_mul(a, b):
    aw, ax, ay, az = a.unbind(1)
    bw, bx, by, bz = b.unbind(1)
    return torch.stack([aw * bw - ax * bx - ay * by - az * bz, aw * bx + ax * bw + ay * bz - az * by,
                        aw * by - ax * bz + ay * bw + az * bx, aw * bz + ax * by - ay * bx + az * bw], 1)


def screw(x, anchor, omega, nu, dt):
    """asog.motion.screw on the GPU: centres moved about `anchor` by the twist (omega, nu) over `dt`."""
    oo = (omega * omega).sum(1, keepdim=True)
    ok = oo >= 1e-8
    a = torch.where(ok, anchor - (anchor * omega).sum(1, keepdim=True) / torch.where(ok, oo, 1) * omega, anchor)
    w, v = omega * dt[:, None], nu * dt[:, None]
    th = w.norm(dim=1, keepdim=True)
    small = th < 1e-6
    ths = torch.where(small, 1, th)
    sh, ch = torch.sin(0.5 * ths), torch.cos(0.5 * ths)
    A = torch.where(small, 1, 2 * sh * ch / ths)
    B = torch.where(small, 0.5, 2 * sh * sh / ths ** 2)
    C = torch.where(small, 1 / 6, (ths - 2 * sh * ch) / ths ** 3)
    r = x - a
    wr, wv = torch.cross(w, r, dim=1), torch.cross(w, v, dim=1)
    centre = r + A * wr + B * torch.cross(w, wr, dim=1) + a + v + B * wv + C * torch.cross(w, wv, dim=1)
    q = torch.cat([torch.cos(0.5 * th), w * torch.where(small, 0.5, sh / ths)], 1)
    return centre, q


class Scene:
    def __init__(self, path):
        with open(path, "rb") as f:
            self.manifest, header = read_manifest(f, MAGIC)
            if (self.manifest.get("static") or {}).get("count", 0) > 0:
                raise ValueError("a global static group: export with --static-storage per-clip")
            xyzw = self.manifest.get("semantics", {}).get("quaternionOrder") == "xyzw"
            self.clips = []
            for i, entry in enumerate(self.manifest["clips"]):
                t0 = time.time()
                clip = Clip(f, header, entry, xyzw)
                self.clips.append(clip)
                log.info(f"clip {i}: {clip.count:,} splats ({time.time() - t0:.1f} s, "
                         f"GPU {torch.cuda.memory_allocated() / 1e9:.1f} GB)")
        tl = self.manifest["timeline"]
        self.fps = tl["frameRate"]
        self.frames = tl.get("totalFrames") or round(tl["durationSeconds"] * self.fps)
        self.duration = tl.get("durationSeconds") or self.frames / self.fps
        sample = torch.cat([c.means[:: max(1, c.count // 200_000)] for c in self.clips])   # robust bounds
        lo, hi = sample.quantile(0.02, 0), sample.quantile(0.98, 0)
        self.centre = ((lo + hi) / 2 * Z180).tolist()
        self.radius = float((hi - lo).norm() / 2)
        self.lock = threading.Lock()

    def clip_times(self, t):
        """(clip, fade, clip-local time) of the clips active at timeline time t (decode.Asog.clip_weights)."""
        out = []
        for clip, entry in zip(self.clips, self.manifest["clips"]):
            G, L, R = entry["global"], entry["local"], entry.get("render", {})
            if not G["activeTimeStart"] <= t < G["activeTimeEnd"]:
                continue
            fade_in, fade_out = R.get("fadeInFrames", 0) / self.fps, R.get("fadeOutFrames", 0) / self.fps
            fade = 1.0
            if fade_in > 0 and t < G["coreTimeStart"]:
                x = min(max((t - (G["coreTimeStart"] - fade_in)) / fade_in, 0), 1); fade = x * x * (3 - 2 * x)
            elif fade_out > 0 and t >= G["coreTimeEnd"]:
                x = min(max((G["coreTimeEnd"] + fade_out - t) / fade_out, 0), 1); fade = x * x * (3 - 2 * x)
            if fade > 0:
                out.append((clip, fade, t - (G["frameStart"] - L["frameStart"]) / self.fps))
        return out

    @torch.no_grad()
    def splats_at(self, t):
        """Centres, rotations, scales, opacities and SH of every splat drawn at time t (file coordinates)."""
        parts = []
        for c, fade, lt in self.clip_times(t):
            dt = lt - c.times
            gamma = torch.exp(-0.5 * (dt / c.sigma) ** 2)
            w = torch.where(c.static, torch.full_like(dt, fade),
                            fade * ((gamma - TEMPORAL_THRESHOLD) / (1 - TEMPORAL_THRESHOLD)).clamp_min(0))
            m = (w > 0).nonzero().squeeze(1)
            dyn = ~c.static[m]
            pos, q = c.means[m].clone(), c.quats[m].clone()
            md = m[dyn]
            if len(md):
                d = dt[md]
                tau = ((d + 2 * c.sigma[md]) / (4 * c.sigma[md])).clamp(0, 1)
                om, nu = bezier2(tau, c.omega[:, md]), bezier2(tau, c.nu[:, md])
                oo = (om * om).sum(1, keepdim=True)
                ok = oo >= 1e-8
                nu = torch.where(ok, (nu * om).sum(1, keepdim=True) / torch.where(ok, oo, 1) * om, nu)
                p, qrel = screw(c.means[md], c.anchors[md], om, nu, d)
                qq = quat_mul(qrel, c.quats[md])
                pos[dyn], q[dyn] = p, qq / qq.norm(dim=1, keepdim=True)
            parts.append((pos, q, c.scales[m], c.opacity[m] * w[m], c.sh[m]))
        if not parts:
            return None
        return [torch.cat(x) for x in zip(*parts)]

    @torch.no_grad()
    def render(self, req):
        w = int(min(max(int(req.get("w", 1280)), 16), 3840))
        h = int(min(max(int(req.get("h", 720)), 16), 2160))
        if w * h > MAX_PIXELS:
            raise ValueError("frame too large")
        t = float(req.get("t", 0)) % self.duration
        eye = torch.tensor(req["eye"], device=DEV, dtype=torch.float32)
        target = torch.tensor(req["target"], device=DEV, dtype=torch.float32)
        up = torch.tensor(req.get("up", [0, 1, 0]), device=DEV, dtype=torch.float32)
        fwd = target - eye
        fwd = fwd / fwd.norm()
        right = torch.linalg.cross(fwd, up)
        right = right / right.norm()
        down = torch.linalg.cross(fwd, right)
        R = torch.stack([right, down, fwd])             # display world -> camera (OpenCV: x right, y down, z ahead)
        view = torch.eye(4, device=DEV)
        view[:3, :3] = R * Z180[None, :]                # file -> display world is diag(-1, -1, 1)
        view[:3, 3] = -R @ eye
        fy = h / 2 / math.tan(math.radians(float(req.get("fov", 40))) / 2)
        K = torch.tensor([[fy, 0, w / 2], [0, fy, h / 2], [0, 0, 1]], device=DEV)
        bg = torch.tensor(req.get("bg", [0, 0, 0]), device=DEV, dtype=torch.float32)[None]
        with self.lock:
            t0 = time.time()
            s = self.splats_at(t)
            if s is None:
                img = bg.reshape(1, 1, 3).expand(h, w, 3)
                n = 0
            else:
                means, quats, scales, opac, sh = s
                img, _, _ = rasterization(means, quats, scales, opac, sh.float(), view[None], K[None], w, h,
                                          sh_degree=3, packed=False, backgrounds=bg)
                img = img[0]
                n = len(means)
            rgb = (img.clamp(0, 1) * 255 + 0.5).to(torch.uint8).permute(2, 0, 1).contiguous()
            jpeg = encode_jpeg(rgb, quality=int(min(max(int(req.get("quality", 90)), 30), 100)))
            jpeg = (jpeg[0] if isinstance(jpeg, list) else jpeg).cpu().numpy().tobytes()
            torch.cuda.synchronize()
            ms = (time.time() - t0) * 1000
        return jpeg, ms, n


async def handle(ws, scene):
    await ws.send(json.dumps(dict(type="info", duration=scene.duration, fps=scene.fps, frames=scene.frames,
                                  clips=len(scene.clips), splats=sum(c.count for c in scene.clips),
                                  centre=scene.centre, radius=scene.radius)))
    loop = asyncio.get_running_loop()
    async for message in ws:
        try:
            req = json.loads(message)
            jpeg, ms, n = await loop.run_in_executor(None, scene.render, req)
            await ws.send(jpeg)
            await ws.send(json.dumps(dict(type="frame", ms=round(ms, 1), splats=n, t=req.get("t"))))
        except (ValueError, KeyError, TypeError) as e:
            await ws.send(json.dumps(dict(type="error", message=str(e))))


async def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("trigsbin", type=Path)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8800)
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    scene = Scene(a.trigsbin)
    log.info(f"{len(scene.clips)} clips, {sum(c.count for c in scene.clips):,} splats, {scene.duration:.2f} s; "
             f"GPU {torch.cuda.memory_allocated() / 1e9:.1f} GB; listening on ws://{a.host}:{a.port}")
    async with websockets.serve(lambda ws: handle(ws, scene), a.host, a.port, max_size=2 ** 16):
        await asyncio.Future()


if __name__ == "__main__":
    asyncio.run(main())
