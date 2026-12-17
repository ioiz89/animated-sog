// Animated SOG viewer: PlayCanvas from the CDN (import map), the library from ../../js/src.
import * as pc from "playcanvas";
import { AsogPlayer } from "../../js/src/playcanvas/index.js";

const params = new URLSearchParams(location.search);
const src = params.get("src") ?? "../../test-data/rubloff-6s-4k.asog";
const useWebgpu = params.has("webgpu") ? params.get("webgpu") !== "0" : !!navigator.gpu;
const soundVolume = params.has("volume") ? Number(params.get("volume")) : 1;
// v2 streaming: load the segments that start within this many seconds (player default 4)
const lookahead = params.has("lookahead") ? Number(params.get("lookahead")) : undefined;
// upgrade=<url>: a v2 file of the same clip with more splats, fetched in the background, kept in the browser and
// swapped in segment by segment (AsogPlayer option upgrade); the clip starts at src's quality. cache=1: src itself is
// kept in the browser, so later plays and visits play it without the network
const upgrade = params.get("upgrade") ?? (params.get("cache") === "1" ? src : undefined);
// audio=<url of a sound file>&audioOffset=<seconds into it at clip time 0>: a soundtrack kept in sync with the clip
const soundtrack = params.get("audio") ?? undefined;
const soundtrackOffset = Number(params.get("audioOffset") ?? 0);
// start view (optional): target=x,y,z and cam=x,y,z in the clip's own coordinates (cam sets distance and angles),
// zoom=<factor on the framed distance>, yaw=<deg>, pitch=<deg>, spin=0 stops the idle auto-rotate,
// fov=<vertical deg> (default 50), or focal=<px>: the fov follows the canvas so that a pixel of a capture camera with
// this focal length (its fy) is one screen pixel; with that camera's cam= the take starts at the resolution it was filmed in
// maxZoom=<how much closer than the start view the wheel may go> (default 1.5: closer, the splats break up; 0: no limit)
const vec3Param = (name) => params.get(name)?.split(",").map(Number);
const spin = params.get("spin") !== "0";
const fov = params.has("fov") ? Number(params.get("fov")) : 50;
const focal = Number(params.get("focal") ?? 0);
const maxZoom = params.has("maxZoom") ? Number(params.get("maxZoom")) : 1.5;

const $ = (id) => document.getElementById(id);
const info = $("info"), playButton = $("play"), scrub = $("scrub"), clockLabel = $("clock"), soundButton = $("sound");
const loader = $("loader"), loaderPct = $("loader-pct"), loaderFill = $("loader-fill");

// ---------------------------------------------------------------- app
const canvas = $("canvas");
const device = await pc.createGraphicsDevice(canvas, {
    deviceTypes: useWebgpu ? [pc.DEVICETYPE_WEBGPU, pc.DEVICETYPE_WEBGL2] : [pc.DEVICETYPE_WEBGL2],
    antialias: false,
});
device.maxPixelRatio = Math.min(window.devicePixelRatio, 2);
const app = new pc.Application(canvas, { graphicsDevice: device });
app.setCanvasFillMode(pc.FILLMODE_FILL_WINDOW);
app.setCanvasResolution(pc.RESOLUTION_AUTO);
window.addEventListener("resize", () => app.resizeCanvas());
app.start();
// the engine skips splats under minPixelSize px radius or minContribution px of opacity x area (defaults 2 and 3, as
// the WebGPU renderer applies them): with millions of small splats, and faint ones while they fade in and out, that
// dropped the fine detail (on a held-out camera 26.2 dB against 28.4 dB without, WebGL 28.4). Off by default here.
app.scene.gsplat.minPixelSize = params.has("minPixelSize") ? Number(params.get("minPixelSize")) : 0;
app.scene.gsplat.minContribution = params.has("minContribution") ? Number(params.get("minContribution")) : 0;

const camera = new pc.Entity("camera");
camera.addComponent("camera", { clearColor: new pc.Color(0, 0, 0), fov, nearClip: 0.01, farClip: 500 });
camera.addComponent("audiolistener");
app.root.addChild(camera);

// ---------------------------------------------------------------- background: bg=<rrggbb> or bg=random, the button picks a random one
const bgButton = $("bg");
function setBackground(hex) {
    const v = parseInt(hex, 16);
    camera.camera.clearColor = new pc.Color((v >> 16 & 255) / 255, (v >> 8 & 255) / 255, (v & 255) / 255);
    bgButton.textContent = `BG #${hex}`;
}
const randomHex = () => Math.floor(Math.random() * 0x1000000).toString(16).padStart(6, "0");
const bgParam = params.get("bg")?.replace(/^#/, "");
setBackground(bgParam === "random" ? randomHex() : /^[0-9a-f]{6}$/i.test(bgParam ?? "") ? bgParam : "ffffff");
bgButton.addEventListener("click", () => setBackground(randomHex()));

// ---------------------------------------------------------------- clock: play / pause / scrub
const clock = {
    playing: true,
    base: 0,
    start: performance.now() / 1000,
    now() {
        return this.playing ? this.base + performance.now() / 1000 - this.start : this.base;
    },
    set(t) {
        this.base = t;
        this.start = performance.now() / 1000;
    },
};
let range = null; // the clips' active range, once the file is open
// 0 while the file loads: a clock running meanwhile showed a frame seconds in, then jumped back to the start and held
const clipTime = () => range ? range.start + Math.max(0, clock.now()) : 0;
// the clip at its end; the clock too (it runs ahead of the player while that buffers, and starts over first on Play)
const ended = (p) => p.time >= range.start + range.length - 0.01 && clock.now() >= range.length - 0.01;

// the part of the timeline the clips are active in (format.md 5): a file cut from a longer take (e.g. frames 500-620 of
// it) is empty before that, so the clock plays only this range, and stops at its end. The whole timeline for most files.
function activeRange(players) {
    let start = Infinity, end = -Infinity;
    for (const p of players) {
        for (const clip of p.manifest.clips) {
            start = Math.min(start, Math.max(0, clip.global?.activeTimeStart ?? 0));
            end = Math.max(end, Math.min(p.duration, clip.global?.activeTimeEnd ?? p.duration));
        }
    }
    return end > start ? { start, length: end - start } : { start: 0, length: Math.max(...players.map((p) => p.duration)) };
}

// ---------------------------------------------------------------- orbit camera
const orbit = { yaw: 0, pitch: -5, distance: 3, minDistance: 0.05, maxDistance: 200, target: new pc.Vec3(0, 1, 0), idleSince: 0 };
let drag = null;
canvas.addEventListener("contextmenu", (e) => e.preventDefault());
canvas.addEventListener("pointerdown", (e) => {
    drag = { x: e.clientX, y: e.clientY, button: e.button };
    canvas.setPointerCapture(e.pointerId);
});
canvas.addEventListener("pointermove", (e) => {
    if (!drag) return;
    const dx = e.clientX - drag.x, dy = e.clientY - drag.y;
    drag.x = e.clientX;
    drag.y = e.clientY;
    if (drag.button === 2) {
        orbit.target.y += dy * orbit.distance * 0.0015;
    } else {
        orbit.yaw -= dx * 0.3;
        orbit.pitch = Math.max(-85, Math.min(85, orbit.pitch - dy * 0.3));
    }
    orbit.idleSince = performance.now();
});
canvas.addEventListener("pointerup", () => {
    drag = null;
    orbit.idleSince = performance.now();
});
canvas.addEventListener("wheel", (e) => {
    e.preventDefault();
    orbit.distance = Math.max(orbit.minDistance, Math.min(orbit.maxDistance, orbit.distance * Math.exp(e.deltaY * 0.001)));
    orbit.idleSince = performance.now();
}, { passive: false });

const camRotation = new pc.Quat();
const camOffset = new pc.Vec3();
const fovNow = () => focal > 0 ? 2 * Math.atan(device.height / 2 / focal) * 180 / Math.PI : fov;
function updateCamera(dt) {
    camera.camera.fov = fovNow();
    if (spin && !drag && performance.now() - orbit.idleSince > 2500) orbit.yaw += 8 * dt; // slow auto-rotate
    camRotation.setFromEulerAngles(orbit.pitch, orbit.yaw, 0);
    camRotation.transformVector(pc.Vec3.BACK, camOffset).mulScalar(orbit.distance);
    camera.setPosition(camOffset.add(orbit.target));
    camera.setRotation(camRotation);
}

// ---------------------------------------------------------------- UI
const fmt = (t) => t.toFixed(2);
let scrubbing = false;
playButton.addEventListener("click", () => {
    const t = !clock.playing && viewer.player && ended(viewer.player) ? 0 : clock.now(); // Play at the end: from the start
    clock.playing = !clock.playing;
    clock.set(t);
    playButton.textContent = clock.playing ? "Pause" : "Play";
});
scrub.addEventListener("pointerdown", () => (scrubbing = true));
scrub.addEventListener("pointerup", () => (scrubbing = false));
scrub.addEventListener("input", () => clock.set(Number(scrub.value) - (range?.start ?? 0)));

let fps = 0, frames = 0, fpsStart = performance.now();
const viewer = { app, device: device.isWebGPU ? "WebGPU" : "WebGL 2", clock, orbit, player: null, fps: 0, longTasks: window.asogLongTasks };
window.asogViewer = viewer;

function showInfo() {
    const p = viewer.player;
    const lines = [`${viewer.device}`];
    if (p?.stats) {
        lines[0] = `${p.numSplats.toLocaleString("en")} splats · ${(p.stats.fileBytes / 1e6).toFixed(1)} MB · loaded in ${Math.round(p.stats.loadMs)} ms`
            + ` (decode ${Math.round(p.stats.decodeMs)} ms) · ${fps} fps · ${viewer.device}`;
        if (p.segmented) {
            const r = p.resident;
            lines.push(`streaming ${p.manifest.segments.length} segments${p.ranges ? " (Range)" : ""}: first frame after `
                + `${(p.stats.firstFrameBytes / 1e6).toFixed(1)} MB · holding ${r.segments.length} (${r.splats.toLocaleString("en")} splats)`
                + `${r.loading.length ? ` · loading ${r.loading.join(", ")}` : ""}${p.buffering ? " · buffering" : ""}`
                + `${p.streamError ? ` · ${p.streamError.message}` : ""}`);
            const layers = p.layersShown;
            if (layers.length > 1) lines.push(`layers on screen ${layers.map((on) => (on ? "■" : "□")).join("")} (base first, then refinements)`);
        }
        if (p.hasAudio && soundtrack) {
            const ctx = app.systems.sound.context;
            lines.push(`audio drift ${Math.round(p.audioDrift * 1000)} ms · seeks ${p.audioSeeks}`
                + ` · output latency ${Math.round(((ctx.baseLatency || 0) + (ctx.outputLatency || 0)) * 1000)} ms · ${ctx.sampleRate} Hz`);
        }
        if (p.sortStats?.ms) {
            lines.push(`sort ${Math.round(p.sortStats.ms)} ms · order on screen ${Math.round(p.sortStats.latency * 1000)} ms after its job`);
        }
        const u = p.upgrade;
        if (u) {
            lines.push(`${u.own ? "kept in the browser" : "full quality"}: ${u.stored}/${u.segments} segments stored`
                + ` (${(u.bytesStored / 1e9).toFixed(2)} / ${(u.bytesTotal / 1e9).toFixed(2)} GB)`
                + `${u.fetching ? " · fetching" : ""}${u.full ? " · browser storage full" : ""}${u.own ? "" : ` · on screen ${u.shownUpgraded}/${u.shown} full`}`);
        } else if (upgrade && p.upgradeError) {
            lines.push(`browser storage unavailable: ${p.upgradeError.message}`);
        }
    }
    info.textContent = lines.join("\n");
}

app.on("update", (dt) => {
    updateCamera(dt);
    frames++;
    const now = performance.now();
    if (now - fpsStart >= 1000) {
        fps = viewer.fps = Math.round(frames * 1000 / (now - fpsStart));
        frames = 0;
        fpsStart = now;
        if (viewer.player?.stats) showInfo();
    }
    const p = viewer.player;
    if (p?.stats) {
        if (clock.playing && ended(p)) {
            // the end: stop there (the player holds the last frame) rather than start over
            clock.set(clock.now());
            clock.playing = false;
            playButton.textContent = "Play";
        }
        if (!scrubbing) scrub.value = String(p.time);
        clockLabel.textContent = `${fmt(p.time)} / ${fmt(range.start + range.length)} s`;
    }
});

// ---------------------------------------------------------------- load
showInfo();
$("loader-name").textContent = `${decodeURIComponent(src.split("/").pop())} · ${viewer.device}`;
loader.hidden = false; // hidden in the page, so a cached older script or an early failure leaves no stuck loader
try {
    const player = await AsogPlayer.load(app, src, app.root, {
        getTime: clipTime,
        loop: false,
        volume: 0, // muted until "Enable sound"
        ...(lookahead > 0 ? { lookahead } : {}),
        ...(params.has("layers") ? { maxLayers: Number(params.get("layers")) } : {}), // layered files: 1 = the base only
        // WebGL: sorter=engine sorts as before the player's own sort worker (AsogPlayer option sorter), to compare
        ...(params.has("sorter") ? { sorter: params.get("sorter") } : {}),
        ...(params.has("sortLead") ? { sortLead: Number(params.get("sortLead")) } : {}),
        ...(params.has("centersRate") ? { centersRate: Number(params.get("centersRate")) } : {}),
        ...(upgrade ? { upgrade } : {}),
        ...(soundtrack ? { soundtrack, soundtrackOffset, positional: false } : {}), // music: not quieter with distance
        onProgress: (p) => {
            loaderPct.textContent = `${Math.round(p * 100)} %`;
            loaderFill.style.width = `${p * 100}%`;
        },
    });
    viewer.player = player;
    range = activeRange([player]);
    clock.set(0);
    scrub.min = String(range.start);
    scrub.max = String(range.start + range.length);
    // frame the clip: its robust bounds, in world space (the player turns it y up)
    const { min, max } = player.bounds;
    const centre = new pc.Vec3((min[0] + max[0]) / 2, (min[1] + max[1]) / 2, (min[2] + max[2]) / 2);
    player.entity.getWorldTransform().transformPoint(centre, orbit.target);
    const size = Math.max(max[0] - min[0], max[1] - min[1], max[2] - min[2]);
    // from in front of what is nearest the camera: two dancers can stand a metre apart in depth
    orbit.distance = size / (2 * Math.tan(fovNow() / 2 * Math.PI / 180)) * 1.25 + Math.max(max[0] - min[0], max[2] - min[2]) / 2;
    const toWorld = (v) => player.entity.getWorldTransform().transformPoint(new pc.Vec3(...v), new pc.Vec3());
    const target = vec3Param("target"), cam = vec3Param("cam");
    if (target) orbit.target.copy(toWorld(target));
    if (cam) {
        // the orbit puts the camera at target + R(pitch, yaw) * BACK * distance
        const d = toWorld(cam).sub(orbit.target);
        orbit.distance = d.length();
        orbit.yaw = Math.atan2(d.x, d.z) * 180 / Math.PI;
        orbit.pitch = -Math.asin(d.y / orbit.distance) * 180 / Math.PI;
    }
    if (params.has("zoom")) orbit.distance *= Number(params.get("zoom"));
    if (params.has("yaw")) orbit.yaw += Number(params.get("yaw"));
    if (params.has("pitch")) orbit.pitch += Number(params.get("pitch"));
    if (maxZoom > 0) orbit.minDistance = orbit.distance / maxZoom;
    if (player.hasAudio) {
        const ctx = app.systems.sound.context;
        let chosen = false; // the button was used: leave the sound as it was set
        const setSound = (on) => {
            player.volume = on ? soundVolume : 0;
            soundButton.textContent = on ? "Mute" : "Enable sound";
        };
        soundButton.hidden = false;
        soundButton.addEventListener("click", async () => {
            chosen = true;
            const unmute = player.volume === 0;
            if (unmute) await ctx.resume();
            setSound(unmute);
        });
        // sound from the start: browsers allow it after a click on the page that opened this one (same site), else
        // it starts at the first click, touch or key here
        const GESTURES = ["pointerdown", "pointerup", "touchend", "keydown", "click"];
        const tryStart = (e) => {
            if (e?.target !== soundButton) ctx.resume();
        };
        const started = () => {
            if (ctx.state !== "running") return;
            for (const g of GESTURES) window.removeEventListener(g, tryStart, true);
            ctx.removeEventListener("statechange", started);
            if (!chosen) setSound(true);
        };
        for (const g of GESTURES) window.addEventListener(g, tryStart, true);
        ctx.addEventListener("statechange", started);
        tryStart();
        started();
    }
    if (player.audioError) console.error("soundtrack:", player.audioError);
    loader.hidden = true;
    showInfo();
} catch (e) {
    loader.hidden = true;
    info.innerHTML = "";
    const err = document.createElement("span");
    err.id = "error";
    err.textContent = `Could not load ${src}: ${e.message}`;
    info.append(err);
    throw e;
}
