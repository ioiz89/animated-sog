// Server render viewer: sends the orbit camera and the clip time to server.py, draws the JPEG it answers.
// Up to MAX_IN_FLIGHT requests are out at once (the network round trip overlaps the next render); each carries
// the camera and time of the moment it is sent.
const params = new URLSearchParams(location.search);
const wsUrl = params.get("ws") ?? `${location.protocol === "https:" ? "wss" : "ws"}://${location.host}/render/ws`;
// the render server runs only while someone watches: with no server, the page asks wake.py to start it
const wakeUrl = params.has("ws") ? null : `${location.origin}/render/wake`;
const renderScale = Number(params.get("scale") ?? 1);
const quality = Number(params.get("quality") ?? 90);
const spin = params.get("spin") === "1";
const MAX_IN_FLIGHT = Number(params.get("inflight") ?? 2);
// start view (optional), as the web viewer: target=x,y,z and cam=x,y,z in the file's coordinates, fov=<vertical deg>,
// or focal=<px>: the fov follows the page so that a pixel of a capture camera with this focal length (its fy) is one
// screen pixel (device pixels, at most 2 a CSS pixel, as the web viewer); maxZoom=<how much closer than the start view
// the wheel may go> (default 1.5: closer, the splats break up; 0: no limit)
const vec3Param = (name) => params.get(name)?.split(",").map(Number);
const focal = Number(params.get("focal") ?? 0);
const maxZoom = params.has("maxZoom") ? Number(params.get("maxZoom")) : 1.5;
// audio=<url of a sound file>&audioOffset=<seconds into it at clip time 0>: a soundtrack in sync with the frames shown
const audioSrc = params.get("audio");
const audioOffset = Number(params.get("audioOffset") ?? 0);

const $ = (id) => document.getElementById(id);
const canvas = $("canvas"), ctx = canvas.getContext("2d"), info = $("info"), status = $("status");
const playButton = $("play"), scrub = $("scrub"), clockLabel = $("clock"), bgButton = $("bg"), soundButton = $("sound");

// ---------------------------------------------------------------- clock
// the clip stops at its end (Play then starts it over). It starts with the first frame shown: a clock running from the
// page load started the clip a second or two in
const clock = {
    playing: false, offset: 0, start: performance.now() / 1000, duration: Infinity, // until the server's info
    now() {
        if (!this.playing) return this.offset;
        const t = performance.now() / 1000 - this.start + this.offset;
        if (t < this.duration) return t;
        this.seek(this.duration - 1e-3);
        this.playing = false;
        playButton.textContent = "Play";
        return this.offset;
    },
    seek(t) { this.offset = t; this.start = performance.now() / 1000; },
    toggle() { this.seek(!this.playing && this.offset >= this.duration - 0.01 ? 0 : this.now()); this.playing = !this.playing; },
};
playButton.addEventListener("click", () => { clock.toggle(); playButton.textContent = clock.playing ? "Pause" : "Play"; dirty = true; });
scrub.addEventListener("input", () => { clock.seek(Number(scrub.value)); dirty = true; });

// ---------------------------------------------------------------- soundtrack
// A frame shows the time it was asked for, a round trip later: the sound follows the clock minus that delay (smoothed
// over the frames) and pauses with the clock. The delay of a frame varies on Wi-Fi: a seek at every swing of it chopped
// the sound, so a drift up to MAX_DRIFT is made up by playing up to RATE_STEP faster or slower (pitch kept), and only a
// larger one seeks. What is heard left the audio
// graph the output latency ago (an AudioContext made on the click reports it), so the sound is that much ahead.
// Browsers play sound only after a click: on the page that opened this one (same site), or here.
const MAX_DRIFT = 0.5;
const RATE_STEP = 0.04;
const audio = audioSrc ? new Audio(audioSrc) : null;
let soundOn = false, chosen = false, frameDelay = 0, lastAudioTarget = 0, latencyContext = null;
const sent = [];   // send times of the requests in flight, oldest first
if (audio) {
    audio.preload = "auto";
    soundButton.hidden = false;
    soundButton.addEventListener("click", () => {
        chosen = true; // the button was used: leave the sound as it was set
        setSound(!soundOn);
    });
    // sound from the start where the browser allows it, else from the first click, touch or key here
    const GESTURES = ["pointerdown", "pointerup", "touchend", "keydown", "click"];
    const tryStart = (e) => {
        if (chosen || e?.target === soundButton) return;
        audio.play().then(() => {
            for (const g of GESTURES) window.removeEventListener(g, tryStart, true);
            if (!chosen) setSound(true);
        }, () => {});
    };
    for (const g of GESTURES) window.addEventListener(g, tryStart, true);
    tryStart();
}
function setSound(on) {
    soundOn = on;
    soundButton.textContent = on ? "Mute" : "Enable sound";
    if (on && !latencyContext && typeof AudioContext !== "undefined") latencyContext = new AudioContext();
    if (!on) audio.pause();
}
function syncAudio() {
    if (!audio || !soundOn) return;
    if (!clock.playing) {
        if (!audio.paused) audio.pause();
        return;
    }
    const d = clock.duration;
    const latency = latencyContext ? (latencyContext.baseLatency || 0) + (latencyContext.outputLatency || 0) : 0;
    const target = ((clock.now() - frameDelay + latency) % d + d) % d + audioOffset;
    const wrapped = target < lastAudioTarget - 0.5; // the clip started over: so does the sound
    lastAudioTarget = target;
    if (audio.paused) {
        audio.currentTime = target;
        audio.play().catch(() => {});
        return;
    }
    const drift = target - audio.currentTime;
    if (wrapped || Math.abs(drift) > MAX_DRIFT) {
        audio.currentTime = target;
        audio.playbackRate = 1;
        return;
    }
    // within 20 ms: play on at the normal speed; beyond: catch up over about 2 s
    const rate = Math.abs(drift) < 0.02 ? 1 : 1 + Math.max(-RATE_STEP, Math.min(RATE_STEP, drift / 2));
    if (Math.abs(audio.playbackRate - rate) > 0.005) audio.playbackRate = rate;
}

// ---------------------------------------------------------------- background
let bg = [0, 0, 0];
function setBackground(hex) {
    const v = parseInt(hex, 16);
    bg = [(v >> 16 & 255) / 255, (v >> 8 & 255) / 255, (v & 255) / 255];
    bgButton.textContent = `BG #${hex}`;
    dirty = true;
}
const randomHex = () => Math.floor(Math.random() * 0x1000000).toString(16).padStart(6, "0");
const bgParam = params.get("bg")?.replace(/^#/, "");
bgButton.addEventListener("click", () => setBackground(randomHex()));

// ---------------------------------------------------------------- orbit camera (display world: y up)
// yaw -90 looks along +x, the direction of the capture's front cameras
const orbit = { yaw: -90 + Number(params.get("yaw") ?? 0), pitch: 12 + Number(params.get("pitch") ?? 0),
                distance: 4, minDistance: 0.05, target: [0, 1, 0], fov: Number(params.get("fov") ?? 40) };
let drag = null, dirty = true, idleSince = 0;
canvas.addEventListener("pointerdown", (e) => { drag = { x: e.clientX, y: e.clientY, button: e.button }; canvas.setPointerCapture(e.pointerId); });
canvas.addEventListener("pointerup", () => { drag = null; idleSince = performance.now(); });
canvas.addEventListener("contextmenu", (e) => e.preventDefault());
canvas.addEventListener("pointermove", (e) => {
    if (!drag) return;
    const dx = e.clientX - drag.x, dy = e.clientY - drag.y;
    drag.x = e.clientX; drag.y = e.clientY;
    if (drag.button === 2) orbit.target[1] += dy * orbit.distance * 0.0015;
    else { orbit.yaw -= dx * 0.3; orbit.pitch = Math.max(-85, Math.min(85, orbit.pitch + dy * 0.3)); }
    dirty = true;
});
canvas.addEventListener("wheel", (e) => {
    e.preventDefault();
    orbit.distance = Math.max(orbit.minDistance, Math.min(200, orbit.distance * Math.exp(e.deltaY * 0.001)));
    dirty = true;
}, { passive: false });

const fovForFocal = () => 2 * Math.atan(canvas.clientHeight * Math.min(devicePixelRatio, 2) / 2 / focal) * 180 / Math.PI;
function camera() {
    const y = orbit.yaw * Math.PI / 180, p = orbit.pitch * Math.PI / 180, d = orbit.distance, [tx, ty, tz] = orbit.target;
    return { eye: [tx + d * Math.sin(y) * Math.cos(p), ty + d * Math.sin(p), tz + d * Math.cos(y) * Math.cos(p)],
             target: orbit.target, up: [0, 1, 0], fov: focal > 0 ? fovForFocal() : orbit.fov };
}

// ---------------------------------------------------------------- frames
function resize() {
    const w = Math.round(canvas.clientWidth * devicePixelRatio * renderScale);
    const h = Math.round(canvas.clientHeight * devicePixelRatio * renderScale);
    const s = Math.min(1, Math.sqrt(3840 * 2160 / (w * h)));   // the server's limit
    if (canvas.width !== Math.round(w * s) || canvas.height !== Math.round(h * s)) {
        canvas.width = Math.round(w * s); canvas.height = Math.round(h * s); dirty = true;
    }
}
window.addEventListener("resize", resize);

let started = false; // the first frame is shown
let ws, inFlight = 0, last = { ms: 0, splats: 0 }, frames = 0, fps = 0, fpsSince = performance.now();
function request() {
    if (!ws || ws.readyState !== WebSocket.OPEN || inFlight >= MAX_IN_FLIGHT) return;
    if (spin && !drag && performance.now() - idleSince > 2500) { orbit.yaw += 0.4; dirty = true; }
    if (!dirty && !clock.playing) return;
    dirty = false;
    inFlight++;
    sent.push(performance.now());
    const t = clock.now();
    ws.send(JSON.stringify({ t, w: canvas.width, h: canvas.height, ...camera(), bg, quality }));
}
function tick() {
    resize();
    request();
    const t = clock.now();
    scrub.value = String(t);
    clockLabel.textContent = `${t.toFixed(2)} / ${isFinite(clock.duration) ? clock.duration.toFixed(2) : "…"} s`;
    syncAudio();
    requestAnimationFrame(tick);
}

function connect() {
    ws = new WebSocket(wsUrl);
    ws.binaryType = "blob";
    ws.onmessage = async (e) => {
        if (typeof e.data !== "string") {
            const bitmap = await createImageBitmap(e.data);
            ctx.drawImage(bitmap, 0, 0, canvas.width, canvas.height);
            bitmap.close();
            if (!started) {
                started = true;
                clock.seek(0);
                clock.playing = true;
            }
            return;
        }
        const m = JSON.parse(e.data);
        if (m.type === "info") {
            clock.duration = m.duration;
            scrub.max = String(m.duration);
            orbit.target = m.centre;
            orbit.distance = 3.3 * m.radius * Number(params.get("zoom") ?? 1);
            const target = vec3Param("target"), cam = vec3Param("cam");
            const display = ([x, y, z]) => [-x, -y, z];   // file -> display world (server.py Z180)
            if (target) orbit.target = display(target);
            if (cam) {
                // camera() puts the eye at target + d (sin yaw cos pitch, sin pitch, cos yaw cos pitch)
                const e = display(cam), d = e.map((v, i) => v - orbit.target[i]);
                orbit.distance = Math.hypot(...d);
                orbit.yaw = Math.atan2(d[0], d[2]) * 180 / Math.PI;
                orbit.pitch = Math.asin(d[1] / orbit.distance) * 180 / Math.PI;
            }
            if (maxZoom > 0) orbit.minDistance = orbit.distance / maxZoom;
            status.hidden = true;
            info.dataset.clip = `${m.splats.toLocaleString("en")} splats · ${m.clips} clips · ${m.duration.toFixed(2)} s`;
            dirty = true;
        } else if (m.type === "frame") {
            inFlight = Math.max(0, inFlight - 1);
            const at = sent.shift();
            if (at !== undefined) frameDelay += ((performance.now() - at) / 1000 - frameDelay) * 0.02;
            last = m;
            frames++;
            const now = performance.now();
            if (now - fpsSince > 1000) { fps = frames * 1000 / (now - fpsSince); frames = 0; fpsSince = now; }
            info.textContent = `${info.dataset.clip}\n${canvas.width}×${canvas.height} · ${fps.toFixed(0)} fps · `
                + `render ${m.ms} ms · ${m.splats.toLocaleString("en")} drawn`;
        } else if (m.type === "error") {
            inFlight = Math.max(0, inFlight - 1);
            sent.shift();
            console.error("server:", m.message);
        }
    };
    ws.onclose = () => {
        inFlight = 0;
        sent.length = 0;
        status.hidden = false;
        if (!wakeUrl) status.textContent = "Disconnected - retrying…";
        else fetch(wakeUrl, { method: "POST" }).then((r) => r.json()).then(({ state }) => {
            status.textContent = state === "running" ? "Disconnected - retrying…" : "서버를 켜는 중입니다 (약 1분)…";
        }, () => (status.textContent = "Disconnected - retrying…"));
        setTimeout(connect, 2000);
    };
}

window.serverViewer = { clock, audio, get frameDelay() { return frameDelay; }, get latencyContext() { return latencyContext; } };
setBackground(bgParam === "random" ? randomHex() : /^[0-9a-f]{6}$/i.test(bgParam ?? "") ? bgParam : "ffffff");
connect();
tick();
