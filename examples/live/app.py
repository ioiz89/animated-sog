"""Live server rendering for several viewers at once: each viewer turns their own camera and has their own clock; the
server renders their view on the GPU (server-render/server.py's Scene: TRiGS motion + gsplat), encodes it with NVENC
and publishes it, with the soundtrack, to MediaMTX, which sends it to the browser over WebRTC. WebRTC needs no
certificate (plain http works), and with ICE over TCP (mediamtx.yml) it passes WSL's NAT through one forwarded port.

    python app.py clip.trigsbin [--audio song.mp3 --audio-offset 0.4333] [--max-viewers 5] [--port 8810]

Protocol (WebSocket, JSON):
  client -> server, first: {"w": px, "h": px}                     the size of the video (even, at most 1920x1080)
  server -> client: {"type": "full", "max": n}                    no free place: the connection is closed
                    {"type": "hello", "path": name, "duration", "yaw", "centre", "radius"}   the stream to play
                    {"type": "state", "t", "playing", "viewers", "ms"}                       four times a second
  client -> server: {"cam": {"eye", "target", "up", "fov"}}       display world (y up), vertical fov in degrees
                    {"play": bool}  {"seek": seconds}  {"bg": [r, g, b]} (0..1)
                    {"lead": seconds}   how much longer the browser holds the sound than the picture: the sound is
                                        sent that much ahead, so the two are heard and seen together (0..0.5)

The GPU loads the clip when the first viewer comes and frees it after --idle-unload minutes without one.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import logging
import math
import queue
import sys
import threading
import time
from fractions import Fraction
from pathlib import Path

import av
import numpy as np
import torch
import websockets
from gsplat import rasterization

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "server-render"))
from server import DEV, Scene, Z180  # noqa: E402
from asog.container import read_manifest  # noqa: E402
from asog.trigs import MAGIC  # noqa: E402

log = logging.getLogger("live")
FPS = 30
RATE = 48000
SAMPLES = RATE // FPS          # audio samples per video frame
MAX_W, MAX_H = 1920, 1080
BUDGET = 0.85        # share of a frame's time the pictures may take; the rest is for the sound and the loop


def now():
    """Seconds on the raw hardware clock. In WSL 2 the ordinary monotonic clock (time.sleep, perf_counter) ran about
    5 % fast on the 5090 PC and the wall clock is stepped back to the host's now and then: frames paced by either
    reached the browser faster than real time and its jitter buffer grew by about a second a minute."""
    return time.clock_gettime(time.CLOCK_MONOTONIC_RAW)


def sleep_until(t):
    while (d := t - now()) > 0:
        time.sleep(min(d, 0.005) if d < 0.01 else d * 0.9)


def yuv420(img):
    """[C, h, w, 3] float RGB 0..1 on the GPU -> [C, h*3/2, w] uint8 I420 (BT.709, limited range) on the CPU."""
    r, g, b = img.clamp(0, 1).unbind(-1)
    y = 16 + 219 * (0.2126 * r + 0.7152 * g + 0.0722 * b)
    cb = 128 + 224 * (-0.1146 * r - 0.3854 * g + 0.5 * b)
    cr = 128 + 224 * (0.5 * r - 0.4542 * g - 0.0458 * b)
    C, h, w = y.shape
    pool = lambda c: torch.nn.functional.avg_pool2d(c[:, None], 2)[:, 0].reshape(C, -1)
    out = torch.cat([y.reshape(C, -1), pool(cb), pool(cr)], 1)
    return (out + 0.5).clamp(0, 255).to(torch.uint8).reshape(C, h * 3 // 2, w).cpu().numpy()


def view_matrix(cam, w, h):
    eye, target, up = (torch.tensor(cam[k], device=DEV, dtype=torch.float32) for k in ("eye", "target", "up"))
    fwd = target - eye
    fwd = fwd / fwd.norm()
    right = torch.linalg.cross(fwd, up)
    right = right / right.norm().clamp_min(1e-6)
    down = torch.linalg.cross(fwd, right)
    R = torch.stack([right, down, fwd])
    view = torch.eye(4, device=DEV)
    view[:3, :3] = R * Z180[None, :]
    view[:3, 3] = -R @ eye
    fy = h / 2 / math.tan(math.radians(cam["fov"]) / 2)
    K = torch.tensor([[fy, 0, w / 2], [0, fy, h / 2], [0, 0, 1]], device=DEV)
    return view, K


def clean_cam(c):
    vec = lambda v: [float(x) for x in v][:3] if len(v) == 3 and all(math.isfinite(float(x)) for x in v) else None
    eye, target, up = vec(c["eye"]), vec(c["target"]), vec(c.get("up", [0, 1, 0]))
    if None in (eye, target, up) or math.dist(eye, target) < 1e-4:
        raise ValueError("bad camera")
    return dict(eye=eye, target=target, up=up, fov=min(max(float(c.get("fov", 40)), 5.0), 120.0))


class Viewer:
    """One browser: its camera and clock, and a thread that encodes its frames and publishes them to MediaMTX."""

    def __init__(self, slot, w, h, app):
        self.slot, self.path, self.w, self.h, self.app = slot, f"live{slot}", w, h, app
        c, r = app.centre, app.radius
        y = math.radians(app.yaw)
        self.cam = dict(eye=[c[0] + 3.3 * r * math.sin(y), c[1] + 0.4, c[2] + 3.3 * r * math.cos(y)],
                        target=list(c), up=[0, 1, 0], fov=40.0)
        self.bg = [1.0, 1.0, 1.0]
        self.pos = app.offset_samples       # song sample at the frame shown; model time = pos / RATE - offset
        self.playing = True
        self.lead = 0                       # audio samples sent ahead of the picture (see "lead")
        self.frames = queue.Queue()         # (I420 picture or None, sound) a frame; the sound is never dropped
        self.skipped = 0                    # pictures left out because the encoder was behind
        self.encode_ms = 0.0
        self.alive = True
        self.thread = threading.Thread(target=self._publish, name=self.path, daemon=True)
        self.thread.start()

    def t(self):
        return self.pos / RATE - self.app.offset

    def seek(self, t):
        self.pos = int(round((min(max(t, 0.0), self.app.duration - 1 / FPS) + self.app.offset) * RATE))

    def advance(self):
        if self.playing:
            self.pos += SAMPLES
            if self.t() >= self.app.duration - 1 / FPS:   # the end: stop on the last frame (play then starts over)
                self.seek(self.app.duration)
                self.playing = False

    def play(self, playing):
        if playing and not self.playing and self.t() >= self.app.duration - 1.5 / FPS:
            self.seek(0)
        self.playing = playing

    def close(self):
        self.alive = False
        self.frames.put(None)

    def _publish(self):
        out = None
        try:
            out = av.open(f"rtsp://127.0.0.1:{self.app.rtsp_port}/{self.path}", "w", format="rtsp",
                          options={"rtsp_transport": "tcp"})
            v = out.add_stream("h264_nvenc", rate=FPS)
            v.width, v.height, v.pix_fmt = self.w, self.h, "yuv420p"
            v.bit_rate = self.app.bitrate
            v.options = {"preset": "p4", "tune": "ull", "zerolatency": "1", "bf": "0", "g": str(FPS),
                         "profile": "baseline", "rc": "cbr", "colorspace": "bt709", "color_primaries": "bt709",
                         "color_trc": "bt709"}
            a = out.add_stream("libopus", rate=RATE, layout="stereo")
            a.bit_rate = 128000
            n = 0
            while self.alive:
                item = self.frames.get()
                if item is None:
                    break
                yuv, pcm = item
                t0 = now()
                if yuv is not None:
                    f = av.VideoFrame.from_ndarray(yuv, format="yuv420p")
                    f.pts, f.time_base = n, Fraction(1, FPS)
                    for p in v.encode(f):
                        out.mux(p)
                af = av.AudioFrame.from_ndarray(pcm.reshape(1, -1), format="s16", layout="stereo")
                af.sample_rate, af.pts, af.time_base = RATE, n * SAMPLES, Fraction(1, RATE)
                for p in a.encode(af):
                    out.mux(p)
                self.encode_ms += ((now() - t0) * 1000 - self.encode_ms) * 0.05
                n += 1
        except Exception as e:  # MediaMTX gone, encoder refused, ...: the viewer's socket is told and closed
            log.warning(f"{self.path}: publishing stopped: {e}")
            self.alive = False
        finally:
            if out is not None:
                try:
                    out.close()
                except Exception:
                    pass


class App:
    def __init__(self, a):
        self.a = a
        self.max, self.bitrate, self.rtsp_port, self.yaw = a.max_viewers, a.bitrate * 1_000_000, a.rtsp_port, a.yaw
        self.offset = a.audio_offset
        self.offset_samples = int(round(self.offset * RATE))
        self.scene = None
        self.loading = threading.Lock()
        self.viewers: dict[int, Viewer] = {}
        self.lock = threading.Lock()
        self.last_viewer = time.time()
        self.render_ms = 0.0
        with open(a.trigsbin, "rb") as f:   # the duration without loading the clip
            m, _ = read_manifest(f, MAGIC)
        tl = m["timeline"]
        self.duration = tl.get("durationSeconds") or tl["totalFrames"] / tl["frameRate"]
        self.centre, self.radius = a.centre, a.radius
        self.song = self._song(a.audio)

    def _song(self, path):
        """The soundtrack as interleaved int16 stereo at RATE (silence without one)."""
        n = int((self.duration + self.offset + 1) * RATE)
        pcm = np.zeros((n, 2), np.int16)
        if path:
            with av.open(path) as c:
                rs = av.AudioResampler(format="s16", layout="stereo", rate=RATE)
                chunks = [f.to_ndarray().reshape(-1, 2) for fr in c.decode(audio=0) for f in rs.resample(fr)]
            s = np.concatenate(chunks)[:n]
            pcm[:len(s)] = s
        return pcm

    def ensure_scene(self):
        with self.loading:
            if self.scene is None:
                t0 = time.time()
                self.scene = Scene(self.a.trigsbin)
                log.info(f"loaded {len(self.scene.clips)} clips in {time.time() - t0:.0f} s, "
                         f"GPU {torch.cuda.memory_allocated() / 1e9:.1f} GB")
            return self.scene

    def unload(self):
        with self.loading, self.lock:
            if self.scene is not None and not self.viewers:
                self.scene = None
                torch.cuda.empty_cache()
                log.info("no viewer: clip unloaded, GPU freed")

    @torch.no_grad()
    def render_loop(self):
        """Every 1/FPS s each viewer gets one frame of sound, always, so their clock and sound keep real time. Their
        pictures are rendered in a turning order while the frame's time budget lasts; a viewer whose picture does not
        fit this time gets the sound alone (their picture holds one frame longer)."""
        next_tick = now()
        turn = 0
        while True:
            with self.lock:
                viewers = [v for v in self.viewers.values() if v is not None and v.alive]
            if not viewers or self.scene is None:
                time.sleep(0.05)
                next_tick = now()
                continue
            t0 = now()
            budget = t0 + BUDGET / FPS
            turn += 1
            order = viewers[turn % len(viewers):] + viewers[:turn % len(viewers)]
            groups = {}
            for v in order:
                groups.setdefault((int(round(v.t() * FPS)), v.w, v.h), []).append(v)
            pictures = {}
            cache = {}
            for (frame, w, h), vs in groups.items():
                if now() > budget:
                    break
                if frame not in cache:
                    cache[frame] = self.scene.splats_at(min(frame / FPS, self.duration - 1e-3))
                s = cache[frame]
                if s is None:
                    imgs = torch.stack([torch.tensor(v.bg, device=DEV).expand(h, w, 3) for v in vs])
                else:
                    means, quats, scales, opac, sh = s
                    mats = [view_matrix(v.cam, w, h) for v in vs]
                    imgs, _, _ = rasterization(means, quats, scales, opac, sh.float(),
                                               torch.stack([m[0] for m in mats]), torch.stack([m[1] for m in mats]),
                                               w, h, sh_degree=3, packed=False,
                                               backgrounds=torch.tensor([v.bg for v in vs], device=DEV))
                for v, yuv in zip(vs, yuv420(imgs)):
                    pictures[v.slot] = yuv
            for v in viewers:
                yuv = pictures.get(v.slot)
                if yuv is None or v.frames.qsize() > 3:     # out of time, or the encoder is behind: sound only
                    yuv = None
                    v.skipped += 1
                i = v.pos + v.lead
                pcm = self.song[i:i + SAMPLES] if v.playing else np.zeros((SAMPLES, 2), np.int16)
                if len(pcm) < SAMPLES:
                    pcm = np.concatenate([pcm, np.zeros((SAMPLES - len(pcm), 2), np.int16)])
                v.frames.put((yuv, np.ascontiguousarray(pcm)))
                v.advance()
            self.render_ms += ((now() - t0) * 1000 - self.render_ms) * 0.05
            next_tick += 1 / FPS
            if next_tick > now():
                sleep_until(next_tick)
            elif now() - next_tick > 0.5:
                next_tick = now()                   # far behind (a stall): start the clock again from here

    async def handle(self, ws):
        loop = asyncio.get_running_loop()
        try:
            hello = json.loads(await asyncio.wait_for(ws.recv(), 10))
            w = int(min(max(int(hello.get("w", 1280)), 64), MAX_W)) // 2 * 2
            h = int(min(max(int(hello.get("h", 720)), 64), MAX_H)) // 2 * 2
        except Exception:
            return
        with self.lock:
            free = [i for i in range(self.max) if i not in self.viewers]
            slot = free[0] if free else None
            if slot is not None:
                self.viewers[slot] = None     # reserved while the clip loads
        if slot is None:
            await ws.send(json.dumps(dict(type="full", max=self.max)))
            return
        v = None
        try:
            if self.scene is None:
                await ws.send(json.dumps(dict(type="loading")))
            await loop.run_in_executor(None, self.ensure_scene)
            v = Viewer(slot, w, h, self)
            with self.lock:
                self.viewers[slot] = v
            log.info(f"viewer {slot} joined ({w}x{h}); {len(self.viewers)} watching")
            await ws.send(json.dumps(dict(type="hello", path=v.path, duration=self.duration, yaw=self.yaw,
                                          centre=self.centre, radius=self.radius, fps=FPS)))
            state = asyncio.create_task(self._state(ws, v))
            try:
                async for message in ws:
                    try:
                        m = json.loads(message)
                        if "cam" in m:
                            v.cam = clean_cam(m["cam"])
                        if "play" in m:
                            v.play(bool(m["play"]))
                        if "seek" in m:
                            v.seek(float(m["seek"]))
                        if "lead" in m:
                            v.lead = int(round(min(max(float(m["lead"]), 0.0), 0.5) * RATE))
                        if "bg" in m and len(m["bg"]) == 3:
                            v.bg = [min(max(float(x), 0.0), 1.0) for x in m["bg"]]
                    except (ValueError, KeyError, TypeError):
                        pass
                    if not v.alive:
                        break
            finally:
                state.cancel()
        finally:
            if v is not None:
                v.close()
            with self.lock:
                self.viewers.pop(slot, None)
                self.last_viewer = time.time()
            log.info(f"viewer {slot} left; {len(self.viewers)} watching")

    async def _state(self, ws, v):
        while v.alive:
            await ws.send(json.dumps(dict(type="state", t=round(v.t(), 3), playing=v.playing,
                                          viewers=len(self.viewers), max=self.max, ms=round(self.render_ms, 1))))
            await asyncio.sleep(0.25)
        await ws.close(1011, "stream stopped")

    async def main(self):
        threading.Thread(target=self.render_loop, name="render", daemon=True).start()
        async with websockets.serve(self.handle, self.a.host, self.a.port, max_size=2 ** 16):
            log.info(f"listening on ws://{self.a.host}:{self.a.port}; clip {self.duration:.2f} s, "
                     f"up to {self.max} viewers")
            while True:
                await asyncio.sleep(30)
                vs = [v for v in self.viewers.values() if v is not None]
                if vs:
                    log.info(f"{len(vs)} watching; render {self.render_ms:.1f} ms a frame; encode " +
                             ", ".join(f"{v.slot}: {v.encode_ms:.1f} ms ({v.skipped} skipped)" for v in vs) +
                             f"; GPU {torch.cuda.memory_reserved() / 1e9:.1f} GB reserved")
                if self.a.idle_unload > 0 and self.scene is not None and not self.viewers \
                        and time.time() - self.last_viewer > self.a.idle_unload * 60:
                    await asyncio.get_running_loop().run_in_executor(None, self.unload)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("trigsbin", type=Path)
    ap.add_argument("--audio", help="soundtrack (any format ffmpeg reads)")
    ap.add_argument("--audio-offset", type=float, default=0.0, help="seconds into the soundtrack at clip time 0")
    ap.add_argument("--max-viewers", type=int, default=5)
    ap.add_argument("--bitrate", type=float, default=8, help="video Mbit/s per viewer")
    ap.add_argument("--yaw", type=float, default=0.0, help="start view direction (degrees; 180 = from -z)")
    ap.add_argument("--centre", type=float, nargs=3, default=[0.0, 0.95, 0.0], help="orbit target, display world")
    ap.add_argument("--radius", type=float, default=1.2, help="the subject's radius (start distance 3.3x)")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8810)
    ap.add_argument("--rtsp-port", type=int, default=8554)
    ap.add_argument("--idle-unload", type=float, default=10, help="minutes without a viewer before the GPU is freed")
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    asyncio.run(App(a).main())


if __name__ == "__main__":
    main()
