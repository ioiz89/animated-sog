// Server render viewer: sends the orbit camera and the clip time to server.py, draws the JPEG it answers.
// Up to MAX_IN_FLIGHT requests are out at once (the network round trip overlaps the next render); each carries
// the camera and time of the moment it is sent.
const params = new URLSearchParams(location.search);
const wsUrl = params.get("ws") ?? `${location.protocol === "https:" ? "wss" : "ws"}://${location.host}/render/ws`;
const renderScale = Number(params.get("scale") ?? 1);
const quality = Number(params.get("quality") ?? 90);
const spin = params.get("spin") === "1";
const MAX_IN_FLIGHT = Number(params.get("inflight") ?? 2);
// audio=<url of a sound file>&audioOffset=<seconds into it at clip time 0>: a soundtrack in sync with the frames shown
const audioSrc = params.get("audio");
let audioOffset = Number(params.get("audioOffset") ?? 0);
// [ and ] shift the soundtrack by 10 ms (with shift 100 ms) to line it up by ear; the info line shows the offset
window.addEventListener("keydown", (e) => {
    if (!audio || (e.key !== "[" && e.key !== "]" && e.key !== "{" && e.key !== "}")) return;
    audioOffset = Math.round((audioOffset + (e.shiftKey ? 0.1 : 0.01) * (e.key === "]" || e.key === "}" ? 1 : -1)) * 1000) / 1000;
});

const $ = (id) => document.getElementById(id);
const canvas = $("canvas"), ctx = canvas.getContext("2d"), info = $("info"), status = $("status");
const playButton = $("play"), scrub = $("scrub"), clockLabel = $("clock"), bgButton = $("bg"), soundButton = $("sound");

// ---------------------------------------------------------------- clock
const clock = {
    playing: true, offset: 0, start: performance.now() / 1000, duration: 1,
    now() { return this.playing ? (performance.now() / 1000 - this.start + this.offset) % this.duration : this.offset; },
    seek(t) { this.offset = t; this.start = performance.now() / 1000; },
    toggle() { this.seek(this.now()); this.playing = !this.playing; },
};
playButton.addEventListener("click", () => { clock.toggle(); playButton.textContent = clock.playing ? "Pause" : "Play"; dirty = true; });
scrub.addEventListener("input", () => { clock.seek(Number(scrub.value)); dirty = true; });

// ---------------------------------------------------------------- soundtrack
// A frame shows the time it was asked for, a round trip later: the sound follows the clock minus that delay (smoothed
// over the frames), seeks when it drifts more than MAX_DRIFT and pauses with the clock. What is heard left the audio
// graph the output latency ago (an AudioContext made on the click reports it), so the sound is that much ahead.
// Browsers play sound only after a click: "Enable sound".
const MAX_DRIFT = 0.06;
const audio = audioSrc ? new Audio(audioSrc) : null;
let soundOn = false, frameDelay = 0, lastAudioTarget = 0, latencyContext = null;
const sent = [];   // send times of the requests in flight, oldest first
if (audio) {
    audio.preload = "auto";
    soundButton.hidden = false;
    soundButton.addEventListener("click", () => {
        soundOn = !soundOn;
        soundButton.textContent = soundOn ? "Mute" : "Enable sound";
        if (soundOn && !latencyContext && typeof AudioContext !== "undefined") latencyContext = new AudioContext();
        if (!soundOn) audio.pause();
    });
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
    const wrapped = target < lastAudioTarget - 0.5; // the clip looped: start the sound over
    lastAudioTarget = target;
    if (audio.paused) {
        audio.currentTime = target;
        audio.play().catch(() => {});
        return;
    }
    if (wrapped || Math.abs(audio.currentTime - target) > MAX_DRIFT) audio.currentTime = target;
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
                distance: 4, target: [0, 1, 0], fov: 40 };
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
    orbit.distance = Math.max(0.05, Math.min(200, orbit.distance * Math.exp(e.deltaY * 0.001)));
    dirty = true;
}, { passive: false });

function camera() {
    const y = orbit.yaw * Math.PI / 180, p = orbit.pitch * Math.PI / 180, d = orbit.distance, [tx, ty, tz] = orbit.target;
    return { eye: [tx + d * Math.sin(y) * Math.cos(p), ty + d * Math.sin(p), tz + d * Math.cos(y) * Math.cos(p)],
             target: orbit.target, up: [0, 1, 0], fov: orbit.fov };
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
    clockLabel.textContent = `${t.toFixed(2)} / ${clock.duration.toFixed(2)} s`;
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
            return;
        }
        const m = JSON.parse(e.data);
        if (m.type === "info") {
            clock.duration = m.duration;
            scrub.max = String(m.duration);
            orbit.target = m.centre;
            orbit.distance = 3.3 * m.radius * Number(params.get("zoom") ?? 1);
            status.hidden = true;
            info.dataset.clip = `${m.splats.toLocaleString("en")} splats · ${m.clips} clips · ${m.duration.toFixed(2)} s`;
            dirty = true;
        } else if (m.type === "frame") {
            inFlight = Math.max(0, inFlight - 1);
            const at = sent.shift();
            if (at !== undefined) frameDelay += ((performance.now() - at) / 1000 - frameDelay) * 0.1;
            last = m;
            frames++;
            const now = performance.now();
            if (now - fpsSince > 1000) { fps = frames * 1000 / (now - fpsSince); frames = 0; fpsSince = now; }
            info.textContent = `${info.dataset.clip}\n${canvas.width}×${canvas.height} · ${fps.toFixed(0)} fps · `
                + `render ${m.ms} ms · ${m.splats.toLocaleString("en")} drawn`
                + (audio ? `\naudio offset ${audioOffset.toFixed(3)} s ([ / ] ±10 ms, shift ±100 ms: larger = sound earlier)` : "");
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
        status.textContent = "Disconnected - retrying…";
        setTimeout(connect, 2000);
    };
}

window.serverViewer = { clock, audio, get frameDelay() { return frameDelay; }, get latencyContext() { return latencyContext; } };
setBackground(bgParam === "random" ? randomHex() : /^[0-9a-f]{6}$/i.test(bgParam ?? "") ? bgParam : "000000");
connect();
tick();
