// Live viewer for app.py: the camera is turned here and sent over a WebSocket; the server renders it and sends the
// picture (with the soundtrack) back as a WebRTC stream from MediaMTX (WHEP, through the same web server).
// URL parameters: ?ws=<websocket url> (default ws(s)://<host>/live/ws)  ?whep=<base url> (default /live/whep/)
//                 ?scale=<video size / window size, default: device pixels, at most 1920x1080>
const params = new URLSearchParams(location.search);
const wsUrl = params.get("ws") ?? `${location.protocol === "https:" ? "wss" : "ws"}://${location.host}/live/ws`;
const whepBase = params.get("whep") ?? "/live/whep/";

const $ = (id) => document.getElementById(id);
const stage = $("stage"), video = $("video"), overlay = $("overlay"), message = $("message"), startButton = $("start");
const bar = $("bar"), playButton = $("play"), scrub = $("scrub"), clockLabel = $("clock"), countLabel = $("count");

let ws = null, pc = null, duration = 1, playing = true, scrubbing = false;

function show(text, button) {
    message.textContent = text;
    startButton.hidden = !button;
    if (button) startButton.textContent = button;
    overlay.hidden = false;
}
const fmt = (t) => `${Math.floor(t / 60)}:${String(Math.floor(t % 60)).padStart(2, "0")}`;

// ---------------------------------------------------------------- orbit camera (display world: y up)
// eye = target + distance (sin yaw cos pitch, sin pitch, cos yaw cos pitch)
const orbit = { yaw: 0, pitch: 8, distance: 4, target: [0, 0.95, 0], fov: 40, minDistance: 0.6, maxDistance: 15 };
let home = null, camDirty = true;
function camera() {
    const y = orbit.yaw * Math.PI / 180, p = orbit.pitch * Math.PI / 180, d = orbit.distance, [tx, ty, tz] = orbit.target;
    return { eye: [tx + d * Math.sin(y) * Math.cos(p), ty + d * Math.sin(p), tz + d * Math.cos(y) * Math.cos(p)],
             target: [...orbit.target], up: [0, 1, 0], fov: orbit.fov };
}
function pan(dx, dy) {
    // move the target in the picture plane, as far as the pointer moved at the target's distance
    const y = orbit.yaw * Math.PI / 180, p = orbit.pitch * Math.PI / 180;
    const px = 2 * orbit.distance * Math.tan(orbit.fov * Math.PI / 360) / stage.clientHeight;
    const right = [Math.cos(y), 0, -Math.sin(y)];
    const up = [-Math.sin(y) * Math.sin(p), Math.cos(p), -Math.cos(y) * Math.sin(p)];
    for (let i = 0; i < 3; i++) orbit.target[i] += (-dx * right[i] + dy * up[i]) * px;
    orbit.target[1] = Math.max(-1, Math.min(4, orbit.target[1]));
}
const zoom = (f) => { orbit.distance = Math.max(orbit.minDistance, Math.min(orbit.maxDistance, orbit.distance * f)); };
function resetView() { if (home) Object.assign(orbit, structuredClone(home)); camDirty = true; }

const pointers = new Map();
let pinch = null;
stage.addEventListener("pointerdown", (e) => {
    stage.setPointerCapture(e.pointerId);
    pointers.set(e.pointerId, { x: e.clientX, y: e.clientY, button: e.button, shift: e.shiftKey });
    stage.classList.add("dragging");
    pinch = null;
});
const release = (e) => {
    pointers.delete(e.pointerId);
    pinch = null;
    if (!pointers.size) stage.classList.remove("dragging");
};
stage.addEventListener("pointerup", release);
stage.addEventListener("pointercancel", release);
stage.addEventListener("contextmenu", (e) => e.preventDefault());
stage.addEventListener("pointermove", (e) => {
    const p = pointers.get(e.pointerId);
    if (!p) return;
    const dx = e.clientX - p.x, dy = e.clientY - p.y;
    p.x = e.clientX; p.y = e.clientY;
    if (pointers.size >= 2) {
        // two fingers: pinch zooms, moving both pans
        const [a, b] = [...pointers.values()];
        const dist = Math.hypot(a.x - b.x, a.y - b.y), mid = [(a.x + b.x) / 2, (a.y + b.y) / 2];
        if (pinch) {
            zoom(pinch.dist / Math.max(dist, 1));
            pan(mid[0] - pinch.mid[0], mid[1] - pinch.mid[1]);
        }
        pinch = { dist, mid };
    } else if (p.button === 2 || p.button === 1 || p.shift) {
        pan(dx, dy);
    } else {
        orbit.yaw -= dx * 0.3;
        orbit.pitch = Math.max(-80, Math.min(85, orbit.pitch + dy * 0.3));
    }
    camDirty = true;
});
stage.addEventListener("wheel", (e) => { e.preventDefault(); zoom(Math.exp(e.deltaY * 0.0012)); camDirty = true; },
                       { passive: false });
stage.addEventListener("dblclick", resetView);

// ---------------------------------------------------------------- controls
const send = (m) => { if (ws?.readyState === WebSocket.OPEN) ws.send(JSON.stringify(m)); };
let playSentAt = 0;
function setPlaying(p) { playing = p; playSentAt = performance.now(); playButton.textContent = p ? "일시정지" : "재생"; send({ play: p }); }
playButton.addEventListener("click", () => setPlaying(!playing));
scrub.addEventListener("input", () => { scrubbing = true; clockLabel.textContent = `${fmt(+scrub.value)} / ${fmt(duration)}`; });
scrub.addEventListener("change", () => { send({ seek: Number(scrub.value) }); setTimeout(() => { scrubbing = false; }, 600); });
$("bg").addEventListener("click", () => {
    // a random colour each click, as the other viewers' bg=random
    const bg = [Math.random(), Math.random(), Math.random()];
    document.body.style.background = `rgb(${bg.map((c) => Math.round(c * 255)).join(", ")})`;
    send({ bg });
});
$("full").addEventListener("click", () => {
    if (document.fullscreenElement) document.exitFullscreen();
    else document.documentElement.requestFullscreen?.().catch(() => {});
});
window.addEventListener("keydown", (e) => {
    if (e.code === "Space" && overlay.hidden) { e.preventDefault(); setPlaying(!playing); }
});

function tick() {
    if (camDirty && ws?.readyState === WebSocket.OPEN) { camDirty = false; send({ cam: camera() }); }
    requestAnimationFrame(tick);
}

// ---------------------------------------------------------------- stream
function videoSize() {
    // the window's device pixels (or ?scale), the long side at most 1920 and the short one 1080, even numbers
    const scale = Number(params.get("scale") ?? Math.min(devicePixelRatio || 1, 2));
    let w = stage.clientWidth * scale, h = stage.clientHeight * scale;
    const s = Math.min(1, 1920 / Math.max(w, h), 1080 / Math.min(w, h));
    w = Math.max(64, Math.round(w * s / 2) * 2); h = Math.max(64, Math.round(h * s / 2) * 2);
    return { w, h };
}

// The browser holds the picture back to play it with the sound, whose buffer is deeper (~120 ms on ICE-TCP): a turn
// of the camera then showed 0.3 s late. The sound is put in a stream of its own (no lip sync), the picture is shown as
// it comes, and the server sends the sound ahead by the difference of the two buffers, measured here.
function unsyncAudio(sdp) {
    return sdp.split(/(?=^m=)/m).map((s) => s.startsWith("m=audio") ? s.replace(/msid:\S+/g, "msid:live-audio") : s).join("");
}
let delayTimer = null;
function watchDelays() {
    clearInterval(delayTimer);
    let prev = null, lead = null, sent = -1;
    delayTimer = setInterval(async () => {
        if (!pc) return;
        const now = {};
        for (const r of (await pc.getStats()).values()) {
            if (r.type === "inbound-rtp") now[r.kind] = [r.jitterBufferDelay, r.jitterBufferEmittedCount];
        }
        if (prev?.audio && prev?.video && now.audio && now.video) {
            const d = (k) => (now[k][0] - prev[k][0]) / Math.max(1, now[k][1] - prev[k][1]);
            const diff = Math.max(0, d("audio") - d("video"));
            lead = lead === null ? diff : lead + (diff - lead) * 0.3;
            if (Math.abs(lead - sent) > 0.015) { sent = lead; send({ lead }); }
        }
        prev = now;
    }, 1000);
}

async function playStream(path) {
    pc?.close();
    pc = new RTCPeerConnection();
    pc.addTransceiver("video", { direction: "recvonly" });
    pc.addTransceiver("audio", { direction: "recvonly" });
    const stream = new MediaStream();
    pc.ontrack = (e) => {
        // as little buffering as the network allows: a turn of the camera should show at once
        if ("jitterBufferTarget" in e.receiver) e.receiver.jitterBufferTarget = 0;
        else if ("playoutDelayHint" in e.receiver) e.receiver.playoutDelayHint = 0;
        stream.addTrack(e.track);
        if (video.srcObject !== stream) video.srcObject = stream;
        // with sound where the browser allows it (after a click on the same-site page that opened this one), else
        // muted until the first click, touch or key here
        video.play().catch(() => {
            video.muted = true;
            video.play().catch(() => {});
            const GESTURES = ["pointerdown", "touchend", "keydown", "click"];
            const unmute = () => {
                for (const g of GESTURES) window.removeEventListener(g, unmute, true);
                video.muted = false;
                video.play().catch(() => {});
            };
            for (const g of GESTURES) window.addEventListener(g, unmute, true);
        });
    };
    pc.onconnectionstatechange = () => {
        if (pc?.connectionState === "failed") show("영상 연결이 끊겼습니다.", "다시 연결");
    };
    await pc.setLocalDescription(await pc.createOffer());
    // no trickle: wait for this side's candidates (the server's arrive in its answer)
    await new Promise((resolve) => {
        if (pc.iceGatheringState === "complete") return resolve();
        pc.addEventListener("icegatheringstatechange", () => pc.iceGatheringState === "complete" && resolve());
        setTimeout(resolve, 1500);
    });
    // the server starts publishing as the viewer joins: retry until MediaMTX has the stream
    for (let i = 0; i < 20; i++) {
        const r = await fetch(`${whepBase}${path}/whep`, { method: "POST", headers: { "Content-Type": "application/sdp" },
                                                          body: pc.localDescription.sdp });
        if (r.ok) {
            await pc.setRemoteDescription({ type: "answer", sdp: unsyncAudio(await r.text()) });
            watchDelays();
            return;
        }
        await new Promise((res) => setTimeout(res, 400));
    }
    throw new Error("stream not available");
}

function connect() {
    show("연결하는 중…");
    const { w, h } = videoSize();
    ws = new WebSocket(wsUrl);
    ws.onopen = () => ws.send(JSON.stringify({ w, h }));
    ws.onmessage = async (e) => {
        const m = JSON.parse(e.data);
        if (m.type === "full") {
            show(`지금 ${m.max}명이 보고 있어서 자리가 없습니다. 잠시 후 다시 시도해 주세요.`, "다시 시도");
        } else if (m.type === "loading") {
            show("서버에서 모델을 GPU에 올리는 중입니다 (처음 한 번, 1분 정도)…");
        } else if (m.type === "hello") {
            duration = m.duration;
            scrub.max = String(m.duration);
            if (!home) {
                // the pair fills a landscape frame at 3.3 radii; a narrower one (a phone held upright) starts
                // farther away so that both stay in from side to side
                const aspect = stage.clientWidth / Math.max(stage.clientHeight, 1);
                home = { yaw: m.yaw, pitch: 8, distance: 3.3 * m.radius * Math.max(1, 0.8 / aspect),
                         target: [...m.centre], fov: 40 };
                resetView();
            }
            camDirty = true;
            try {
                await playStream(m.path);
                overlay.hidden = true;
                bar.hidden = false;
                $("hint").hidden = false;
                setTimeout(() => { $("hint").hidden = true; }, 8000);
            } catch (err) {
                show(`영상을 받지 못했습니다 (${err.message}).`, "다시 시도");
            }
        } else if (m.type === "state") {
            // the server stopped the clip at its end (a state sent before the last click is not that)
            if (m.playing === false && playing && performance.now() - playSentAt > 1000) {
                playing = false;
                playButton.textContent = "재생";
            }
            if (!scrubbing) {
                scrub.value = String(m.t);
                clockLabel.textContent = `${fmt(m.t)} / ${fmt(duration)}`;
            }
            // the places as dots: filled = taken
            countLabel.textContent = "●".repeat(Math.min(m.viewers, m.max)) + "○".repeat(Math.max(m.max - m.viewers, 0));
            countLabel.setAttribute("aria-label", `${m.viewers}/${m.max}`);
        }
    };
    ws.onclose = () => {
        pc?.close();
        pc = null;
        if (overlay.hidden) show("서버와 연결이 끊겼습니다.", "다시 연결");
        else if (startButton.hidden) show("서버에 연결할 수 없습니다.", "다시 시도");
    };
}

startButton.addEventListener("click", () => {
    ws?.close();
    connect();
});
connect(); // no button to press first: the button is only for trying again
window.live = { orbit, get pc() { return pc; }, get ws() { return ws; } };
tick();
