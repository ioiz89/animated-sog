// Animated SOG compare: two clips, one camera and one clock, split by a line. Each clip runs in its own PlayCanvas
// app on its own canvas; the top canvas (B) is clipped at the line, so A shows left of it and B right of it.
import * as pc from "playcanvas";
import { AsogPlayer } from "../../js/src/playcanvas/index.js";

const params = new URLSearchParams(location.search);
const srcA = params.get("a") ?? "../../test-data/rubloff-6s.asog";
const srcB = params.get("b") ?? "https://ugc.arrival.space/56323439/rubloff-ultra.asog";
const titleA = params.get("la") ?? (params.has("a") ? fileName(srcA) : "Before");
const titleB = params.get("lb") ?? (params.has("b") ? fileName(srcB) : "After");
const useWebgpu = params.has("webgpu") ? params.get("webgpu") !== "0" : !!navigator.gpu;
const soundVolume = params.has("volume") ? Number(params.get("volume")) : 1;
const soundtrack = params.get("audio"); // audio=<url>&audioOffset=<s>: a soundtrack in sync with the clips (played by B)
const soundtrackOffset = Number(params.get("audioOffset") ?? 0);
const listSrc = params.get("list"); // JSON [{ label, src, note? }]: two menus to pick A and B
// cache=1: each v2 clip keeps its segments in the browser as they stream (as the viewer's cache=1), so a second play
// or visit plays from storage when the network cannot feed both clips; lookahead=<s> as in the viewer
const cache = params.get("cache") === "1";
const lookahead = params.has("lookahead") ? Number(params.get("lookahead")) : undefined;

const $ = (id) => document.getElementById(id);
const touch = $("touch"), line = $("line"), canvasB = $("canvas-b");
const playButton = $("play"), modeButton = $("mode"), bgButton = $("bg"), speedButton = $("speed"), scrub = $("scrub"), clockLabel = $("clock"), soundButton = $("sound");
const loader = $("loader"), loaderPct = $("loader-pct"), loaderFill = $("loader-fill");

function fileName(src) {
    return decodeURIComponent(src.split("/").pop().replace(/\.asog$/i, ""));
}

// ---------------------------------------------------------------- shared clock and camera
const clock = {
    playing: true,
    rate: 1, // slow motion: 0.5, 0.25
    base: 0,
    start: performance.now() / 1000,
    now() {
        return this.playing ? this.base + (performance.now() / 1000 - this.start) * this.rate : this.base;
    },
    set(t) {
        this.base = t;
        this.start = performance.now() / 1000;
    },
    setRate(rate) {
        const t = this.now();
        this.rate = rate;
        this.set(t);
    },
};
let range = null; // the clips' active range (both files), once they are open
// 0 while the files load: a clock running meanwhile showed a frame seconds in, then jumped back to the start and held
const clipTime = () => range ? range.start + Math.max(0, clock.now()) : 0;
const ended = () => clock.now() >= range.length - 0.01;

// the part of the timeline the clips are active in (format.md 5): a file cut from a longer take (e.g. frames 500-620 of
// it) is empty before that, so the clock plays only this range and stops at its end. The whole timeline for most files.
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

// zoom 0 = the whole performer, 1 = the face; the target and distance follow it
const view = { yaw: Number(params.get("yaw") ?? 0), pitch: Number(params.get("pitch") ?? -4), zoom: 0, body: new pc.Vec3(0, 1, 0), head: new pc.Vec3(0, 1.6, 0), headTop: 1.75, headR: 0.13, far: 3 };
const camTarget = new pc.Vec3(), camRotation = new pc.Quat(), camOffset = new pc.Vec3();

const TAN_V = Math.tan(25 * Math.PI / 180); // half the camera's vertical field of view (fov 50)

function placeCamera(camera) {
    const z = Math.min(Math.max(view.zoom, 0), 1);
    const ease = z * z * (3 - 2 * z);
    // closest: the whole head fits, also across a narrow (portrait) screen
    const tan = TAN_V * Math.min(1, window.innerWidth / window.innerHeight);
    const near = (1.2 * view.headR) / tan;
    const distance = Math.exp(Math.log(view.far) + (Math.log(Math.min(near, view.far)) - Math.log(view.far)) * z);
    camTarget.lerp(view.body, view.head, ease);
    // never cut the face: aim high enough that the top of the head stays in the picture
    const top = view.headTop + 0.25 * view.headR;
    camTarget.y = Math.min(Math.max(camTarget.y, top - distance * TAN_V), Math.max(view.head.y, camTarget.y));
    camRotation.setFromEulerAngles(view.pitch, view.yaw, 0);
    camRotation.transformVector(pc.Vec3.BACK, camOffset).mulScalar(distance);
    camera.setPosition(camOffset.add(camTarget));
    camera.setRotation(camRotation);
}

// ---------------------------------------------------------------- two apps
async function makeApp(canvas) {
    const device = await pc.createGraphicsDevice(canvas, {
        deviceTypes: useWebgpu ? [pc.DEVICETYPE_WEBGPU, pc.DEVICETYPE_WEBGL2] : [pc.DEVICETYPE_WEBGL2],
        antialias: false,
    });
    device.maxPixelRatio = Math.min(window.devicePixelRatio, 2);
    const app = new pc.Application(canvas, { graphicsDevice: device });
    app.setCanvasFillMode(pc.FILLMODE_FILL_WINDOW);
    app.setCanvasResolution(pc.RESOLUTION_AUTO);
    window.addEventListener("resize", () => app.resizeCanvas());
    const camera = new pc.Entity("camera", app);
    camera.addComponent("camera", { clearColor: new pc.Color(0, 0, 0), fov: 50, nearClip: 0.01, farClip: 500 });
    app.root.addChild(camera);
    app.on("update", () => placeCamera(camera));
    // the engine skips splats under minPixelSize px radius or minContribution px of opacity x area (as in the viewer):
    // that drops fine detail, which is what a comparison looks at. Off by default here too.
    app.scene.gsplat.minPixelSize = params.has("minPixelSize") ? Number(params.get("minPixelSize")) : 0;
    app.scene.gsplat.minContribution = params.has("minContribution") ? Number(params.get("minContribution")) : 0;
    app.start();
    return { app, camera, device: device.isWebGPU ? "WebGPU" : "WebGL 2" };
}

const A = await makeApp($("canvas-a"));
const B = await makeApp(canvasB);
B.camera.addComponent("audiolistener");

// ---------------------------------------------------------------- background: bg=<rrggbb> or bg=random, the button picks a random one
function setBackground(hex) {
    const v = parseInt(hex, 16);
    for (const { camera } of [A, B]) camera.camera.clearColor = new pc.Color((v >> 16 & 255) / 255, (v >> 8 & 255) / 255, (v & 255) / 255);
    bgButton.textContent = `BG #${hex}`;
}
const randomHex = () => Math.floor(Math.random() * 0x1000000).toString(16).padStart(6, "0");
const bgParam = params.get("bg")?.replace(/^#/, "");
setBackground(bgParam === "random" ? randomHex() : /^[0-9a-f]{6}$/i.test(bgParam ?? "") ? bgParam : "ffffff");
bgButton.addEventListener("click", () => setBackground(randomHex()));

// ---------------------------------------------------------------- the line; mode "A" / "B" shows one clip over the whole screen
let split = 0.5, mode = "split";
function setSplit(x) {
    split = Math.min(Math.max(x / window.innerWidth, 0), 1);
    applyMode();
}
function applyMode() {
    const pct = mode === "A" ? "100%" : mode === "B" ? "0%" : `${(split * 100).toFixed(3)}%`;
    line.hidden = mode !== "split";
    line.style.left = pct;
    canvasB.style.clipPath = `inset(0 0 0 ${pct})`;
    modeButton.textContent = mode === "split" ? "A | B" : `${mode} only`;
}
const MODES = ["split", "A", "B"];
function setMode(m) {
    mode = m;
    applyMode();
}
modeButton.addEventListener("click", () => setMode(MODES[(MODES.indexOf(mode) + 1) % MODES.length]));
// keys: 1 = A only, 2 = B only, 3 = split, space = A <-> B (flicker between the two at the same moment)
window.addEventListener("keydown", (e) => {
    if (e.target instanceof HTMLSelectElement) return;
    if (e.key === "1") setMode("A");
    else if (e.key === "2") setMode("B");
    else if (e.key === "3") setMode("split");
    else if (e.key === " ") {
        e.preventDefault();
        setMode(mode === "A" ? "B" : "A");
    }
});

// ---------------------------------------------------------------- input: mouse moves the line, drag turns, wheel / pinch zooms
const pointers = new Map();
let turning = null, lineDrag = false, pinch = null;
touch.addEventListener("contextmenu", (e) => e.preventDefault());
touch.addEventListener("pointerdown", (e) => {
    touch.setPointerCapture(e.pointerId);
    pointers.set(e.pointerId, { x: e.clientX, y: e.clientY });
    if (pointers.size === 2) {
        const [p, q] = [...pointers.values()];
        pinch = { d: Math.hypot(p.x - q.x, p.y - q.y), zoom: view.zoom };
        turning = null;
        lineDrag = false;
        return;
    }
    // touch / pen: grabbing near the line moves it, anywhere else turns; a mouse always turns (the line follows hover)
    if (e.pointerType !== "mouse" && mode === "split" && Math.abs(e.clientX - split * window.innerWidth) < 40) lineDrag = true;
    else {
        turning = { x: e.clientX, y: e.clientY };
        touch.classList.add("turning");
    }
});
touch.addEventListener("pointermove", (e) => {
    if (pointers.has(e.pointerId)) pointers.set(e.pointerId, { x: e.clientX, y: e.clientY });
    if (pinch && pointers.size === 2) {
        const [p, q] = [...pointers.values()];
        view.zoom = Math.min(Math.max(pinch.zoom + Math.log(Math.hypot(p.x - q.x, p.y - q.y) / pinch.d) * 0.8, 0), 1);
    } else if (turning) {
        view.yaw -= (e.clientX - turning.x) * 0.3;
        view.pitch = Math.max(-80, Math.min(80, view.pitch - (e.clientY - turning.y) * 0.3));
        turning = { x: e.clientX, y: e.clientY };
    } else if (mode === "split" && (lineDrag || (e.pointerType === "mouse" && e.buttons === 0))) {
        setSplit(e.clientX);
    }
});
function release(e) {
    pointers.delete(e.pointerId);
    if (pointers.size < 2) pinch = null;
    if (pointers.size === 0) {
        turning = null;
        lineDrag = false;
        touch.classList.remove("turning");
    }
}
touch.addEventListener("pointerup", release);
touch.addEventListener("pointercancel", release);
touch.addEventListener("wheel", (e) => {
    e.preventDefault();
    view.zoom = Math.min(Math.max(view.zoom - e.deltaY * 0.0012, 0), 1);
}, { passive: false });

// ---------------------------------------------------------------- UI
const fmt = (t) => t.toFixed(2);
let scrubbing = false;
playButton.addEventListener("click", () => {
    const t = !clock.playing && range && ended() ? 0 : clock.now(); // Play at the end: from the start
    clock.playing = !clock.playing;
    clock.set(t);
    playButton.textContent = clock.playing ? "Pause" : "Play";
});
scrub.addEventListener("pointerdown", () => (scrubbing = true));
scrub.addEventListener("pointerup", () => (scrubbing = false));
scrub.addEventListener("input", () => {
    holdFrom = null;
    clock.set(Number(scrub.value) - (range?.start ?? 0));
});

// slow motion: 1x -> 1/2x -> 1/4x; the soundtrack pauses while slowed (the player would keep re-syncing it)
const SPEEDS = [1, 0.5, 0.25];
let sound = null, soundOn = false;
function applySound() {
    if (sound) sound[0].volume = soundOn && clock.rate === 1 ? soundVolume : 0;
    soundButton.textContent = soundOn ? "Mute" : "Enable sound";
}
function setSpeed(rate) {
    clock.setRate(rate);
    speedButton.textContent = rate === 1 ? "1×" : rate === 0.5 ? "½×" : "¼×";
    speedButton.title = rate === 1 ? "Slow motion" : `Slow motion: ${rate}× speed`;
    applySound();
}
speedButton.addEventListener("click", () => setSpeed(SPEEDS[(SPEEDS.indexOf(clock.rate) + 1) % SPEEDS.length]));
setSpeed(SPEEDS.find((x) => x === Number(params.get("speed"))) ?? 1);

const viewer = { A, B, clock, view, players: [], setSplit };
window.asogCompare = viewer;
// streamed v2 clips: while either waits for a segment the shared clock holds, so both stay at the same moment (each
// player alone holds only its own clock, and the clip with the slower stream fell seconds behind the other)
let holdFrom = null;
B.app.on("update", () => {
    const p = viewer.players[1] ?? viewer.players[0];
    if (!p || !range) return;
    const waiting = viewer.players.some((q) => q.buffering);
    for (const q of viewer.players) q._held = 0;
    if (waiting && clock.playing && holdFrom === null) holdFrom = clock.now();
    if (holdFrom !== null) {
        if (waiting && clock.playing) clock.set(holdFrom);
        else holdFrom = null;
    }
    if (clock.playing && ended()) {
        // the end: stop there (the players hold the last frame) rather than start over
        clock.set(range.length);
        clock.playing = false;
        playButton.textContent = "Play";
    }
    if (!scrubbing) scrub.value = String(p.time);
    clockLabel.textContent = `${fmt(p.time)} / ${fmt(range.start + range.length)} s`;
});

function setLabel(id, title, player) {
    const el = $(id);
    el.querySelector("b").textContent = title;
    el.querySelector("span").textContent = `${(player.stats.fileBytes / 1e6).toFixed(0)} MB · ${(player.numSplats / 1e6).toFixed(2)}M splats`;
}

// ---------------------------------------------------------------- menus: list=<json> picks A and B (the page reloads with them)
if (listSrc) {
    try {
        const list = await (await fetch(listSrc)).json();
        const base = new URL(listSrc, location.href);
        const abs = (src) => new URL(src, base).href;
        for (const [id, key, src] of [["pick-a", "a", srcA], ["pick-b", "b", srcB]]) {
            const select = $(id);
            const current = new URL(src, location.href).href;
            for (const item of list) {
                const option = new Option(item.note ? `${item.label} · ${item.note}` : item.label, abs(item.src));
                option.dataset.label = item.label;
                option.selected = option.value === current;
                select.add(option);
            }
            select.hidden = false;
            select.addEventListener("change", () => {
                const option = select.selectedOptions[0];
                params.set(key, option.value);
                params.set(key === "a" ? "la" : "lb", option.dataset.label);
                location.search = params.toString();
            });
        }
    } catch (e) {
        console.warn(`list ${listSrc}: ${e.message}`);
    }
}

// ---------------------------------------------------------------- load both
$("loader-name").textContent = `${fileName(srcA)} | ${fileName(srcB)} · ${B.device}`;
loader.hidden = false;
const progress = [0, 0];
const showProgress = () => {
    const p = (progress[0] + progress[1]) / 2;
    loaderPct.textContent = `${Math.round(p * 100)} %`;
    loaderFill.style.width = `${p * 100}%`;
};
try {
    const load = (app, src, i) => AsogPlayer.load(app, src, app.root, {
        getTime: clipTime,
        loop: false,
        ...(cache ? { upgrade: src } : {}),
        ...(lookahead > 0 ? { lookahead } : {}),
        ...(soundtrack && i === 1 ? { soundtrack, soundtrackOffset, positional: false } : {}),
        volume: 0, // muted until "Enable sound"
        onProgress: (p) => {
            progress[i] = p;
            showProgress();
        },
    });
    const [pa, pb] = await Promise.all([load(A.app, srcA, 0), load(B.app, srcB, 1)]);
    viewer.players = [pa, pb];
    range = activeRange([pa, pb]);
    clock.set(0);
    scrub.min = String(range.start);
    scrub.max = String(range.start + range.length);
    setLabel("label-a", titleA, pa);
    setLabel("label-b", titleB, pb);

    // where the performer is: B's robust bounds in world space (the player turns the clip y up)
    const { min, max } = pb.bounds;
    const m = pb.entity.getWorldTransform();
    const c0 = m.transformPoint(new pc.Vec3(min[0], min[1], min[2]));
    const c1 = m.transformPoint(new pc.Vec3(max[0], max[1], max[2]));
    const lo = new pc.Vec3(Math.min(c0.x, c1.x), Math.min(c0.y, c1.y), Math.min(c0.z, c1.z));
    const hi = new pc.Vec3(Math.max(c0.x, c1.x), Math.max(c0.y, c1.y), Math.max(c0.z, c1.z));
    const height = hi.y - lo.y, size = Math.max(hi.x - lo.x, height, hi.z - lo.z);
    view.body.set((lo.x + hi.x) / 2, (lo.y + hi.y) / 2, (lo.z + hi.z) / 2);
    view.head.set(view.body.x, hi.y - 0.08 * height, view.body.z);
    view.headTop = hi.y;
    view.headR = 0.085 * height; // half the head's height, hair included
    // fit the height and width, from in front of the nearest performer (two dancers can stand a metre apart in depth)
    view.far = size / (2 * Math.tan(25 * Math.PI / 180)) * 1.15 + Math.max(hi.x - lo.x, hi.z - lo.z) / 2;

    sound = pb.hasAudio ? [pb, B.app] : pa.hasAudio ? [pa, A.app] : null;
    if (sound) {
        soundButton.hidden = false;
        soundButton.addEventListener("click", async () => {
            soundOn = !soundOn;
            if (soundOn) await sound[1].systems.sound.context.resume();
            applySound();
        });
    }
    loader.hidden = true;
} catch (e) {
    loader.hidden = true;
    const err = $("error");
    err.hidden = false;
    err.textContent = `Could not load: ${e.message}`;
    throw e;
}
