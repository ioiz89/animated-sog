/**
 * AsogPlayer: plays an Animated SOG (.asog) clip in PlayCanvas (engine 2.22.6+).
 *
 * The file is decoded while it downloads (core decodeAsog), each texture uploaded and its data freed
 * as soon as it is complete, so the whole clip is never held in memory at once. The splats render
 * through the engine's GSplatSogResource (SOG v2, SH included); the motion runs in a work-buffer
 * modifier (chunks.js) re-evaluated every frame from two motion textures.
 *
 * A v1 file is one resource. A v2 file (streaming segments, format spec 8) is one resource per segment:
 * the player reads the shared tables (SH palette, soundtrack) first, then keeps loading the segments the
 * clock reaches within `lookahead` seconds, most urgent first: by HTTP Range requests when the server
 * answers them, else front to back from one download (a new one when the loop wraps). A segment joins the
 * scene `preroll` seconds before it starts (its splats have weight 0 until then) and is freed once it has
 * played, so only the segments of now and the next few seconds are in memory. load() resolves when the
 * segments of the current time are shown; a segment that is late (slow network, a seek) is simply missing
 * until it arrives, the others keep playing.
 *
 * Depth order: on WebGPU the engine sorts the moved work buffer on the GPU by itself. WebGL 2 sorts
 * on the CPU from resource.centers, which a worker re-evaluates for the current time (core
 * sortWorkerSource) and swaps in (centersVersion); segments without moving splats keep their centres.
 *
 * Upgrade (v2, option `upgrade`): a second v2 file of the same clip with more splats (the same segments, e.g. the
 * uncapped encode of a capped file) is fetched segment by segment in the background, while the stream has what it
 * needs, and kept in the browser (IndexedDB, core/store.js) across loops and visits. A segment whose upgrade is
 * stored loads from it; one already shown is rebuilt from it and swapped in within one frame. So the clip starts at
 * the light file's quality and reaches the full one once everything has been fetched.
 *
 * The clip is shown y up: the player's entity is rotated 180° about z (TRiGS files are y down).
 */
import * as pc from "playcanvas";
import { decodeAsog, decodeSegment, decodeShared, openAsog } from "../core/decode.js";
import { openRange, openReader, SliceReader } from "../core/reader.js";
import { isWholeTimeline, timeUntilSegment } from "../core/segments.js";
import { openSegmentStore } from "../core/store.js";
import { centerBounds } from "../core/splats.js";
import { sortWorkerSource } from "../core/worker.js";
import { asogSortWorkerSource } from "./sort-worker.js";
import { ASOG_CHUNK_GLSL, ASOG_CHUNK_WGSL } from "./chunks.js";

const UPLOAD_BAND = 16 * 1024 * 1024; // bytes per WebGPU texture write, each copied into the GPU process
const AUDIO_MAX_DRIFT = 0.06;          // seconds the sound may drift from the clip before it seeks
// WebGL: the engine copies all centres (12 bytes a splat) for its sort worker on every update; at ~1 GB/s
// (3M splats every frame) that allocation fails, the frame's splat update is lost and the sorter has no
// centres. Updates are paced to this many bytes a second: every frame up to ~300k splats, ~6/s at 3M.
// Each update is also a new engine world state and sort job, so none is made while the engine's sorter
// has more than one job: faster updates queue jobs without end (each state holding its resources).
const CENTERS_COPY_RATE = 240e6;
const IDLE_MS = 50;     // v2: how often the loader looks again when there is nothing to load
const RETRY_MS = 2000;  // v2: wait before loading a segment again whose load failed
const UPGRADE_WAIT_MS = 200; // upgrade: how often the fetcher looks again while the stream needs the network
// v2: once the clip holds for a missing segment, it plays on only when the segments of the next this many seconds are
// in (at most 3/4 of lookahead): resuming as soon as the current one arrived held again at the next, many short
// stops that chop the soundtrack
const REBUFFER_SECONDS = 3;
// Layered files (a manifest clip's "layer": 0 the base, 1.. refinements of the same moment, drawn on top): only the
// base is waited for. Every base segment within lookahead loads before any refinement, and a refinement still
// loading gives way when a base segment is missing within the rebuffer window.
const LAYER_RANK = 1e6;
// ... except at the start: the first frame also waits up to this long for the refinements of its moment (they load
// right after its base), so it does not open on the base and sharpen twice within a second
const FIRST_REFINE_WAIT_MS = 1500;

const PIXEL_FORMATS = {
    rgba8: pc.PIXELFORMAT_RGBA8,
    rgba32u: pc.PIXELFORMAT_RGBA32U,
    rgba16f: pc.PIXELFORMAT_RGBA16F,
    rgba32f: pc.PIXELFORMAT_RGBA32F,
};

/**
 * @typedef {object} AsogPlayerOptions
 * @property {() => number} [getTime] - the clock in seconds; the clip plays at getTime() modulo its
 *   duration (option loop). Default performance.now() / 1000. A clock shared between viewers (server time) shows
 *   everyone the same frame.
 * @property {boolean} [loop] - false: the clip stops at its end instead of starting over - a getTime() past the
 *   duration holds the last frame (and the soundtrack pauses), one before it plays from there (default true)
 * @property {boolean} [audio] - play the soundtrack, if the file has one (default true). Browsers start
 *   audio only after a user gesture: resume app.systems.sound.context (or app.soundManager) on one.
 * @property {number} [volume] - soundtrack volume (default 1)
 * @property {boolean} [positional] - soundtrack as a positional sound at the clip (default true)
 * @property {number} [refDistance] - positional: full volume within (default 3)
 * @property {number} [maxDistance] - positional: silent beyond (default 30)
 * @property {number[]} [layers] - layer ids for the gsplat component (default: the component's default)
 * @property {(progress: number) => void} [onProgress] - load progress 0..1: of the file (v1), of the bytes
 *   the first frame needs (v2)
 * @property {string} [name] - asset name (default "asog")
 * @property {number} [lookahead] - v2: load the segments that start within this many seconds (default 4)
 * @property {number} [maxLayers] - layered files: load only this many layers (1: the base only), to see what each adds
 * @property {number} [preroll] - v2: add a segment to the scene this many seconds before it starts (default 0.5)
 * @property {"clip" | "engine"} [sorter] - WebGL: "clip" (default): the engine's CPU sorter sorts with a worker of the
 *   player's (sort-worker.js) that evaluates the moving splats itself at the clip time of each sort job, one job after
 *   the other while the clip plays; "engine": the engine's own worker sorts the centres the player evaluates and
 *   hands it a few times a second (paced by centersRate), the order up to a quarter second behind the motion
 * @property {number} [sortLead] - WebGL: while the clip plays, sort by the centres this many seconds ahead of the clip
 *   time: an order reaches the screen some time after its centres and stays there until the next (default: "clip",
 *   1.5 times the measured time from a job to its order at the clip's rate; "engine", 0)
 * @property {number} [centersRate] - WebGL, sorter "engine": bytes a second of centres given to the engine's sorter
 *   (default 240e6)
 * @property {string | URL} [upgrade] - v2: URL of a v2 file of the same clip with more splats and the same segments
 *   (times and clips); fetched in the background, stored in the browser and swapped in segment by segment. The
 *   clip's own URL keeps its own segments in the browser: later loops and visits play them without the network
 * @property {string | URL} [soundtrack] - URL of a sound file to play with the clip, kept in sync like an embedded
 *   soundtrack (used when the file has none)
 * @property {number} [soundtrackOffset] - seconds into the soundtrack at clip time 0 (default 0): a clip that starts
 *   after the song does (e.g. 13 frames: 0.4333). The sound is cut where the clip loops.
 */

/**
 * One GSplat resource: a whole v1 file, or one v2 segment.
 * @typedef {object} Part
 * @property {number} index - the segment (0 for a v1 file)
 * @property {{ timeStart: number, timeEnd: number, count: number, byteOffset?: number, byteLength?: number }} seg
 * @property {"idle" | "loading" | "ready"} state
 * @property {number} retryAt - performance.now() before which a failed load is not tried again
 * @property {pc.Entity | null} entity
 * @property {pc.Asset | null} asset
 * @property {any} sog - GSplatSogData while it is built (owns the SOG textures until the resource does)
 * @property {pc.Texture[]} textures - the motion textures
 * @property {import("../core/reader.js").ByteReader | null} reader - its own (Range) reader while loading
 * @property {{ min: number[], max: number[] } | null} bounds
 * @property {boolean} moving - WebGL: has dynamic splats, so the worker re-evaluates its centres
 * @property {number} sortId - worker id of its centres (0: none)
 * @property {number} motionId - sorter "clip": the engine resource id its motion is sorted under (0: none)
 * @property {boolean} sortBusy
 * @property {number} sortTime - the time of the centres last asked of the worker
 * @property {ArrayBuffer | null} spare - the centres buffer the worker gives back between jobs
 * @property {boolean} hq - built from the upgrade file
 * @property {Part | null} replacement - upgrade: the same segment from the upgrade file, being built to replace it
 * @property {boolean} sorted - WebGL: the worker has given its centres for a time at least once
 */

export class AsogPlayer {
    /**
     * Downloads (or reads) an .asog clip and starts playing it under `parent`.
     * @param {pc.AppBase} app
     * @param {string | URL | Response | Blob | ArrayBuffer | ArrayBufferView} source
     * @param {pc.Entity} parent
     * @param {AsogPlayerOptions} [options]
     * @returns {Promise<AsogPlayer>}
     */
    static async load(app, source, parent, options) {
        const player = new AsogPlayer(app, options);
        await player.load(source, parent);
        return player;
    }

    /**
     * @param {pc.AppBase} app
     * @param {AsogPlayerOptions} [options]
     */
    constructor(app, options = {}) {
        this.app = app;
        /** @type {Required<Omit<AsogPlayerOptions, "layers" | "onProgress">> & AsogPlayerOptions} */
        this.options = {
            getTime: () => performance.now() / 1000,
            audio: true, volume: 1, positional: true, refDistance: 3, maxDistance: 30, name: "asog",
            lookahead: 4, preroll: 0.5, loop: true,
            ...options,
        };
        /** @type {pc.Entity | null} the clip's entity (child of the parent passed to load) */
        this.entity = null;
        /** @type {import("../core/container.js").AsogManifest | null} */
        this.manifest = null;
        this.duration = 0;
        /** splats in the whole file */
        this.numSplats = 0;
        /** a v2 file, played segment by segment */
        this.segmented = false;
        /** v2: the server answers Range requests (else the segments are read front to back) */
        this.ranges = false;
        /** current clip time (seconds) */
        this.time = 0;
        /** v2: the clock is held because a segment of the current time has not loaded yet */
        this.buffering = false;
        this._held = 0;           // v2: seconds the clip has been held behind getTime() while buffering
        this._holdAt = null;      // v2: the clip time the first load waits at (the clock stands still until it shows)
        this._rebuffering = false; // v2: holding until REBUFFER_SECONDS are in
        this._lastWall = NaN;     // getTime() on the last frame
        /** @type {{ fileBytes: number, decodeMs: number, halfOverflow: number, loadMs: number, firstFrameBytes: number, segmentLoads: number } | null} */
        this.stats = null;
        /** @type {{ min: number[], max: number[] } | null} model-space box of most splats' centres (centerBounds; v2: of
         *  the moving segments shown first, or of the first segments if none moves) */
        this.bounds = null;
        /** @type {Error | null} v2: the last failed segment load (it is tried again) */
        this.streamError = null;
        /** soundtrack: the drift from the clip measured on the last frame (seconds), and the seeks made */
        this.audioDrift = 0;
        this.audioSeeks = 0;
        /** @type {Error | null} why the soundtrack could not be played (the clip plays without it) */
        this.audioError = null;

        this._abort = new AbortController();
        this._destroyed = false;
        this._started = false;
        /** @type {Part[]} */
        this._parts = [];
        /** @type {pc.Texture[]} player-wide textures (clip table, v2 SH palette) */
        this._textures = [];
        this._file = null;
        this._source = null;
        this._seq = null;         // v2 without Range: the front-to-back reader
        this._shTex = null;       // v2: the SH palette every segment shares
        this._clipTex = null;
        this._audioAsset = null;
        this._audioSlot = null;
        this._audioTarget = 0;    // the sound position asked for on the last frame
        this._soundOffset = 0;    // seconds into the sound at clip time 0 (option soundtrackOffset)
        this._worker = null;
        this._sortIds = 0;
        /** @type {Map<number, Part>} */
        this._sortParts = new Map();
        this._nextSortAt = 0;     // performance.now() before which no new centres are asked for (CENTERS_COPY_RATE)
        // WebGL, sorter "clip": the engine sorters that sort with a worker of ours, the moving parts' motion (by engine
        // resource id: the message, until a sorter has it; null after) and the measured time from a sort job to its order
        this._clipSort = !app.graphicsDevice.isWebGPU && this.options.sorter !== "engine";
        this._sorters = [];
        /** @type {Map<number, any>} */
        this._motion = new Map();
        this._sortPostedAt = 0;
        this._sortAsked = NaN;    // the clip time of the last sort job
        this._sortLatency = 0.05;
        this._rate = 1;           // clip seconds a wall second, measured
        /** WebGL, sorter "clip": the last sort job's worker time (ms), and job to order (s) */
        this.sortStats = { ms: 0, latency: 0 };
        this._prevTime = NaN;
        this._modelInv = new pc.Mat4();
        this._onUpdate = this._update.bind(this);
        this._firstFrame = null;  // v2: { resolve, reject } until the segments of the current time are ready
        this._baseReadyAt = null; // v2: when the base of the first frame was in (performance.now())
        this._onPartProgress = (part, progress) => {}; // v2: load progress of the first frame's segments
        this._onPartDone = (part) => {};
        /** @type {{ file: any, manifest: any, source: string, own: boolean, shTex: pc.Texture, clipTex: pc.Texture, store: import("../core/store.js").SegmentStore, prefix: string, stored: Set<number>, retryAt: number[], reader: any, full: boolean } | null} */
        this._hq = null;
        /** @type {Error | null} upgrade: why it stopped or the last failed fetch (playing goes on) */
        this.upgradeError = null;
    }

    /**
     * Loads a clip and starts playing it under `parent`. Rejects (and cleans up) on failure or when
     * destroy() is called while loading.
     * @param {string | URL | Response | Blob | ArrayBuffer | ArrayBufferView} source
     * @param {pc.Entity} parent
     */
    async load(source, parent) {
        try {
            await this._load(source, parent);
        } catch (e) {
            this.destroy();
            throw e;
        }
        return this;
    }

    async _load(source, parent) {
        const t0 = performance.now();
        const onProgress = this.options.onProgress;
        // v1 reports the file's download; v2 its own progress (the bytes of the first frame)
        const file = await openAsog(source, { onProgress: onProgress && ((p) => this.segmented || onProgress(p)) });
        const { manifest } = file;
        this._file = file;
        this._source = source;
        this.manifest = manifest;
        this.duration = manifest.timeline.durationSeconds;
        this.numSplats = manifest.count;
        this.segmented = manifest.version === 2;

        this.entity = new pc.Entity("AsogClip", this.app); // the app, not the last one created: pages may run several
        this.entity.setLocalEulerAngles(0, 0, 180);
        parent.addChild(this.entity);
        this._clipTex = this._makeTexture("asogClips", 2, manifest.clips.length, pc.PIXELFORMAT_RGBA32F);
        this._textures.push(this._clipTex);

        const audio = this.segmented ? await this._loadSegmented(file, t0) : await this._loadWhole(file, t0);
        this._started = true;
        this._update();
        this.app.on("update", this._onUpdate);
        const soundtrack = !audio && this.options.soundtrack && this.options.audio && !!this.app.systems.sound;
        if (audio || soundtrack) {
            try {
                if (soundtrack) {
                    const resp = await fetch(this.options.soundtrack, { signal: this._abort.signal });
                    if (!resp.ok) throw new Error(`asog: soundtrack download failed, HTTP ${resp.status}`);
                    this._soundOffset = this.options.soundtrackOffset ?? 0;
                    await this._startAudio(new Uint8Array(await resp.arrayBuffer()));
                } else {
                    await this._startAudio(audio.data);
                }
            } catch (e) {
                if (this._destroyed) throw e;
                this.audioError = e;
            }
        }
    }

    // v1: the whole file is one resource
    async _loadWhole(file, t0) {
        const part = this._newPart(0, { timeStart: 0, timeEnd: this.duration, count: file.manifest.count });
        this._parts = [part];
        part.state = "loading";
        const data = await this._buildPart(part, (options) => decodeAsog(file, {
            ...options, audio: this.options.audio && !!this.app.systems.sound,
        }));
        part.state = "ready";
        await this._upload(this._clipTex, data.clips);
        this.bounds = part.bounds;
        this.stats = { ...data.stats, loadMs: performance.now() - t0, firstFrameBytes: data.stats.fileBytes, segmentLoads: 1 };
        return data.audio;
    }

    // v2: the shared tables, then the segments the clock needs, until those of the current time are ready
    async _loadSegmented(file, t0) {
        const { manifest, header } = file;
        const signal = this._abort.signal;
        this.ranges = file.reader.ranges;
        if (!this.ranges) this._seq = file.reader;
        this._parts = manifest.segments.map((seg, k) => this._newPart(k, seg, manifest.clips?.[seg.clips?.[0]]?.layer ?? 0));
        // the clock waits where the load started: a running clock would pass the segments while they download (on a
        // slow network for ever, else the first ones play late with the next still missing)
        this._holdAt = this._clock();
        const t = this._holdAt;
        const first = this._parts.filter((p) => p.layer === 0 && timeUntilSegment(p.seg, t, this.duration) === 0);
        const sharedEnd = header.payloadOffset + Math.min(...manifest.segments.map((s) => s.byteOffset));
        const firstBytes = sharedEnd + first.reduce((sum, p) => sum + p.seg.byteLength, 0);
        let doneBytes = 0;
        const progress = (bytes) => this.options.onProgress?.(Math.min(1, (doneBytes + bytes) / firstBytes));
        this._onPartProgress = (part, p) => first.includes(part) && progress(p * part.seg.byteLength);
        this._onPartDone = (part) => {
            if (!first.includes(part)) return;
            doneBytes += part.seg.byteLength;
            progress(0);
        };

        const upgrade = this.options.upgrade && this.ranges ? this._openUpgrade().catch((e) => {
            this.upgradeError = e;
        }) : null;
        const shared = await decodeShared(file, {
            signal,
            audio: this.options.audio && !!this.app.systems.sound,
            onArray: async (name, array, { width, height, format }) => {
                this._shTex = this._makeTexture(name, width, height, PIXEL_FORMATS[format]);
                this._textures.push(this._shTex);
                await this._upload(this._shTex, array);
            },
        });
        doneBytes = sharedEnd;
        progress(0);
        if (this.ranges) file.reader.cancel(); // the segments come by Range requests
        await this._upload(this._clipTex, shared.clips);
        this.stats = { ...shared.stats, loadMs: 0, firstFrameBytes: firstBytes, segmentLoads: 0 };
        await upgrade; // segments stored on an earlier visit can then show from the first frame

        await new Promise((resolve, reject) => {
            this._firstFrame = { resolve, reject };
            this._stream().catch(reject);
        });
        this._firstFrame = null;
        this._lastWall = this.options.getTime();
        this._held = this._lastWall - this._holdAt; // play on from where the load started
        this._holdAt = null;
        this.stats.loadMs = performance.now() - t0;
        if (this._hq) {
            this._fetchUpgrades().catch((e) => this._destroyed || (this.upgradeError = e));
            this._swapUpgrades().catch((e) => this._destroyed || (this.upgradeError = e));
        }
        // frame what moves (the subject), not the shared background, as v1's bounds of all splats mostly do
        const shown = this._parts.filter((p) => p.state === "ready" && p.bounds && timeUntilSegment(p.seg, this._clock(), this.duration) === 0);
        const moving = shown.filter((p) => !isWholeTimeline(p.seg, this.duration));
        const boxes = (moving.length ? moving : shown).map((p) => p.bounds);
        if (boxes.length) {
            this.bounds = {
                min: [0, 1, 2].map((c) => Math.min(...boxes.map((b) => b.min[c]))),
                max: [0, 1, 2].map((c) => Math.max(...boxes.map((b) => b.max[c]))),
            };
        }
        return shared.audio;
    }

    // v2 loader: frees what has played, loads the most urgent segment the clock reaches within `lookahead`
    async _stream() {
        while (!this._destroyed) {
            const t = this._clock();
            const now = performance.now();
            for (const part of this._parts) {
                if (part.state === "ready" && !this._wanted(part, t)) this._release(part);
            }
            // the most urgent; front to back (no Range), the first one still ahead of the download if any
            let next = null, ahead = null, best = Infinity;
            const position = this._seq?.position ?? Infinity;
            for (const part of this._parts) {
                if (part.state !== "idle" || now < part.retryAt || !this._wanted(part, t)) continue;
                const now0 = timeUntilSegment(part.seg, t, this.duration);
                const until = now0 + part.layer * (this._firstFrame && now0 === 0 ? 1e-3 : LAYER_RANK);
                if (until < best) {
                    best = until;
                    next = part;
                }
                if (!this.ranges && this._start(part) >= position && (!ahead || part.seg.byteOffset < ahead.seg.byteOffset)) ahead = part;
            }
            next = ahead ?? next;
            if (!next) {
                this._checkFirstFrame(t);
                await new Promise((resolve) => setTimeout(resolve, IDLE_MS));
                continue;
            }
            if (ahead) {
                // skip one segment at a time, so what is needed is decided again while the download runs on
                const boundary = Math.min(...this._parts.map((p) => this._start(p)).filter((s) => s > position));
                if (boundary < this._start(ahead)) {
                    try {
                        await this._seq.read(boundary, 0);
                    } catch (e) {
                        if (this._destroyed) return;
                        this._seq?.cancel();
                        this._seq = null;
                        this.streamError = e;
                    }
                    continue;
                }
            }
            try {
                await this._loadSegment(next);
                this.stats.segmentLoads++;
                this._onPartDone(next);
            } catch (e) {
                this._discardBuild(next);
                if (this._destroyed) return;
                if (next.yielded) {
                    next.yielded = false; // gave way to a base segment: idle again, loads when its turn comes
                    continue;
                }
                if (this._wanted(next, this._clock())) {
                    // still needed: a real failure, not a load cancelled by a seek
                    this.streamError = e;
                    next.retryAt = performance.now() + RETRY_MS;
                    if (this._firstFrame) throw e;
                }
            }
            this._checkFirstFrame(this._clock());
        }
    }

    _checkFirstFrame(t) {
        if (!this._firstFrame) return;
        const ready = (layers) => this._parts.every((p) => !layers(p.layer) || p.state === "ready" || !this._wanted(p, t)
            || timeUntilSegment(p.seg, t, this.duration) > 0);
        if (!ready((l) => l === 0)) return;
        if (this._baseReadyAt === null) {
            this._baseReadyAt = performance.now();
            setTimeout(() => this._checkFirstFrame(this._clock()), FIRST_REFINE_WAIT_MS);
        }
        if (ready(() => true) || performance.now() - this._baseReadyAt >= FIRST_REFINE_WAIT_MS) this._firstFrame.resolve();
    }

    _wanted(part, t) {
        if (part.layer >= (this.options.maxLayers ?? Infinity)) return false;
        return timeUntilSegment(part.seg, t, this.duration) <= this.options.lookahead;
    }

    // file position of a segment's first byte
    _start(part) {
        return this._file.header.payloadOffset + part.seg.byteOffset;
    }

    async _loadSegment(part) {
        if (this._hq?.stored.has(part.index)) {
            try {
                await this._loadStored(part);
                return;
            } catch (e) {
                this._discardBuild(part);
                if (this._destroyed) throw e;
                this._hq.stored.delete(part.index); // unreadable: fetched again, and the light one plays meanwhile
                this.upgradeError = e;
            }
        }
        part.seg = this.manifest.segments[part.index];
        part.hq = false;
        part.state = "loading";
        const start = this._start(part);
        let reader;
        if (this.ranges) {
            reader = await openRange(this._source, start, part.seg.byteLength, {
                fetchOptions: { signal: this._abort.signal },
                onProgress: (p) => this._onPartProgress(part, p),
            });
            part.reader = reader;
            const hq = this._hq;
            if (hq?.own && !hq.full && !hq.stored.has(part.index)) {
                // the clip's own file kept in the browser: keep what this load downloads (a separate fetch for the
                // store would wait for an idle network, which a heavy clip never leaves)
                const bytes = await reader.read(start, part.seg.byteLength);
                hq.store.put(hq.prefix + part.index, bytes).then(() => hq.stored.add(part.index), (e) => {
                    hq.full = true;
                    this.upgradeError = e;
                });
                reader = new SliceReader(bytes, start);
            }
        } else {
            if (!this._seq || this._seq.position > start) {
                // behind the download (the loop wrapped, or a seek back): download the file again
                this._seq?.cancel();
                this._seq = null;
                this._seq = await openReader(this._source, { fetchOptions: { signal: this._abort.signal } });
            }
            reader = this._seq;
        }
        try {
            if (part.seg.count > 0) {
                const data = await this._buildPart(part, (options) => decodeSegment(this._file, part.index, { ...options, reader }), this._shTex);
                this.stats.decodeMs += data.stats.decodeMs;
                this.stats.halfOverflow += data.stats.halfOverflow;
            }
        } catch (e) {
            if (reader === this._seq) {
                this._seq.cancel(); // stopped part-way: the next load downloads again
                this._seq = null;
            }
            throw e;
        } finally {
            if (part.reader) part.reader.cancel();
            part.reader = null;
        }
        part.state = "ready";
    }

    /**
     * @param {number} index
     * @param {Part["seg"]} seg
     * @returns {Part}
     */
    _newPart(index, seg, layer = 0) {
        return {
            index, seg, layer, yielded: false, state: "idle", retryAt: 0, entity: null, asset: null, sog: null, textures: [], reader: null,
            bounds: null, moving: false, sortId: 0, sortBusy: false, sortTime: NaN, spare: null, motionId: 0,
            hq: false, replacement: null, sorted: false,
        };
    }

    // ---------------------------------------------------------------- upgrade (v2)

    // opens the upgrade file and the store, reads its shared tables and which of its segments are stored
    async _openUpgrade() {
        const source = new URL(this.options.upgrade, typeof location !== "undefined" ? location.href : undefined).href;
        const [file, store] = await Promise.all([openAsog(source, { fetchOptions: { signal: this._abort.signal } }), openSegmentStore()]);
        try {
            const m = file.manifest, own = this.manifest;
            if (m.version !== 2 || !file.reader.ranges) throw new Error("asog: the upgrade must be a v2 file served with byte ranges");
            if (!store) throw new Error("asog: no browser storage (IndexedDB) for the upgrade");
            const same = m.segments.length === own.segments.length && Math.abs(m.timeline.durationSeconds - this.duration) < 1e-6
                && m.segments.every((s, k) => s.timeStart === own.segments[k].timeStart && s.timeEnd === own.segments[k].timeEnd
                    && JSON.stringify(s.clips) === JSON.stringify(own.segments[k].clips));
            if (!same) throw new Error("asog: the upgrade file has other segments than this one");
            let shTex = null;
            const shared = await decodeShared(file, {
                signal: this._abort.signal,
                audio: false,
                onArray: async (name, array, { width, height, format }) => {
                    shTex = this._makeTexture(`${name}-upgrade`, width, height, PIXEL_FORMATS[format]);
                    this._textures.push(shTex);
                    await this._upload(shTex, array);
                },
            });
            file.reader.cancel();
            const clipTex = this._makeTexture("asogClips-upgrade", 2, m.clips.length, pc.PIXELFORMAT_RGBA32F);
            this._textures.push(clipTex);
            await this._upload(clipTex, shared.clips);
            // one entry per segment, keyed by the file's URL and identity (a re-encoded file stores anew)
            const prefix = `${source}|${m.count}|${m.segments.reduce((sum, s) => sum + s.byteLength, 0)}|`;
            const stored = new Set((await store.keys(prefix)).map((key) => Number(key.slice(prefix.length))));
            if (this._destroyed) throw new Error("AsogPlayer destroyed while loading");
            // the clip's own file: stored segments only spare the network, nothing to swap
            const isOwn = source === new URL(this._source, typeof location !== "undefined" ? location.href : undefined).href;
            this._hq = { file, manifest: m, source, own: isOwn, shTex, clipTex, store, prefix, stored, retryAt: m.segments.map(() => 0), reader: null, full: false };
        } catch (e) {
            file.reader.cancel();
            store?.close();
            throw e;
        }
    }

    // builds a part from its stored upgrade segment
    async _loadStored(part) {
        const hq = this._hq;
        const seg = hq.manifest.segments[part.index];
        part.state = "loading";
        const bytes = await hq.store.get(hq.prefix + part.index);
        if (!bytes || bytes.length !== seg.byteLength) throw new Error(`asog: stored upgrade segment ${part.index} is missing`);
        part.seg = seg;
        part.hq = true;
        if (seg.count > 0) {
            const reader = new SliceReader(bytes, hq.file.header.payloadOffset + seg.byteOffset);
            const data = await this._buildPart(part, (options) => decodeSegment(hq.file, part.index, { ...options, reader }), hq.shTex, hq);
            this.stats.decodeMs += data.stats.decodeMs;
            this.stats.halfOverflow += data.stats.halfOverflow;
        }
        part.state = "ready";
    }

    // fetches the upgrade segments one at a time while the stream has what it needs: the soonest one that can still
    // arrive before it plays (from the measured rate), else the soonest; stores each
    async _fetchUpgrades() {
        const hq = this._hq;
        const segs = hq.manifest.segments;
        let rate = 0; // bytes a second of the last fetch
        while (!this._destroyed && !hq.full) {
            const t = this._clock();
            const now = performance.now();
            const streamBusy = this.buffering || this._parts.some((p) => p.state !== "ready" && !hq.stored.has(p.index) && this._wanted(p, t));
            const todo = segs.map((s, k) => k).filter((k) => !hq.stored.has(k) && now >= hq.retryAt[k] && this._parts[k].state !== "loading");
            if (streamBusy || !todo.length) {
                if (!todo.length && hq.stored.size === segs.length) return;
                await new Promise((resolve) => setTimeout(resolve, UPGRADE_WAIT_MS));
                continue;
            }
            const until = (k) => timeUntilSegment(segs[k], t, this.duration);
            todo.sort((a, b) => until(a) - until(b));
            const k = todo.find((j) => !rate || until(j) >= segs[j].byteLength / rate * 1.3 + 1) ?? todo[todo.length - 1];
            const seg = segs[k];
            const start = hq.file.header.payloadOffset + seg.byteOffset;
            const t0 = performance.now();
            let bytes;
            try {
                hq.reader = await openRange(hq.source, start, seg.byteLength, { fetchOptions: { signal: this._abort.signal } });
                bytes = await hq.reader.read(start, seg.byteLength);
            } catch (e) {
                if (this._destroyed) return;
                hq.retryAt[k] = performance.now() + RETRY_MS; // also a fetch cancelled for the stream (_update)
                continue;
            } finally {
                hq.reader?.cancel();
                hq.reader = null;
            }
            rate = seg.byteLength / Math.max(0.05, (performance.now() - t0) / 1000);
            try {
                await hq.store.put(hq.prefix + k, bytes);
            } catch (e) {
                hq.full = true; // the browser refuses more (quota): what is stored keeps being used
                this.upgradeError = e;
                return;
            }
            hq.stored.add(k);
        }
    }

    // rebuilds the parts in memory whose upgrade is stored; _update swaps each in when it is ready
    async _swapUpgrades() {
        const hq = this._hq;
        if (hq.own) return;
        while (!this._destroyed) {
            const t = this._clock();
            const part = this._parts.find((p) => p.state === "ready" && !p.hq && !p.replacement && hq.stored.has(p.index) && this._wanted(p, t));
            if (!part) {
                if (hq.stored.size === hq.manifest.segments.length && !this._parts.some((p) => p.state === "ready" && !p.hq)) {
                    // all stored and none light left in memory: the loader builds every later one from the store
                    if (this._parts.every((p) => p.state !== "loading" || p.hq)) return;
                }
                await new Promise((resolve) => setTimeout(resolve, UPGRADE_WAIT_MS));
                continue;
            }
            const next = this._newPart(part.index, part.seg, part.layer);
            part.replacement = next;
            try {
                await this._loadStored(next);
            } catch (e) {
                this._discardBuild(next);
                if (part.replacement === next) part.replacement = null;
                if (this._destroyed) return;
                hq.stored.delete(part.index);
                this.upgradeError = e;
                continue;
            }
            if (part.replacement !== next || part.state !== "ready" || this._parts[part.index] !== part) {
                // the light part was freed meanwhile (played, or a seek): the loader takes the stored one next time
                if (part.replacement === next) part.replacement = null;
                this._release(next);
                continue;
            }
            if (next.moving && this._worker) {
                // WebGL: centres for the current time before it is shown
                next.sortBusy = true;
                next.sortTime = this.time;
                const out = next.spare;
                next.spare = null;
                this._worker.postMessage({ id: next.sortId, time: this.time, out }, [out]);
            }
            while (!this._destroyed && part.replacement === next) {
                if (part.state !== "ready") {
                    part.replacement = null; // freed before the swap
                    this._release(next);
                    break;
                }
                await new Promise((resolve) => setTimeout(resolve, IDLE_MS));
            }
        }
    }

    /** upgrade (v2): progress of the background fetch, or null without an upgrade */
    get upgrade() {
        const hq = this._hq;
        if (!hq) return null;
        const segs = hq.manifest.segments;
        const ready = this._parts.filter((p) => p.state === "ready" && p.entity?.enabled);
        return {
            /** the clip's own file (stored only to spare the network) */
            own: hq.own,
            segments: segs.length,
            stored: hq.stored.size,
            bytesStored: [...hq.stored].reduce((sum, k) => sum + segs[k].byteLength, 0),
            bytesTotal: segs.reduce((sum, s) => sum + s.byteLength, 0),
            fetching: !!hq.reader,
            full: hq.full,
            /** of the segments in the scene now, how many are upgraded */
            shownUpgraded: ready.filter((p) => p.hq).length,
            shown: ready.length,
        };
    }

    /**
     * Decodes a part (decode: decodeAsog or decodeSegment with the given options), uploads its textures as
     * they complete and makes its resource and entity (disabled: _update adds it to the scene).
     * @param {Part} part
     * @param {(options: import("../core/decode.js").AsogDecodeOptions) => Promise<import("../core/decode.js").AsogData>} decode
     * @param {pc.Texture | null} [shTex] - the shared SH palette (v2)
     * @param {{ manifest: any, clipTex: pc.Texture }} [from] - the file it comes from (the upgrade file's tables)
     */
    async _buildPart(part, decode, shTex = null, from = { manifest: this.manifest, clipTex: this._clipTex }) {
        const device = this.app.graphicsDevice;
        const manifest = from.manifest;
        const n = part.seg.count;
        // only WebGL's CPU sorter needs the centres and the motion on the CPU (in the worker)
        const cpuSort = !device.isWebGPU;
        const sog = new pc.GSplatSogData();
        sog.meta = { version: 2, count: n, means: manifest.means, scales: manifest.scales, sh0: manifest.sh0, shN: manifest.shN };
        sog.numSplats = n;
        part.sog = sog;
        /** @type {Record<string, pc.Texture>} */
        const motion = {};
        const data = await decode({
            signal: this._abort.signal,
            keep: cpuSort ? ["centers", "motionA", "motionB"] : [],
            onArray: async (name, array, { width, height, format }) => {
                if (name === "centers") {
                    part.bounds = centerBounds(/** @type {Float32Array} */ (array));
                    return;
                }
                const tex = this._makeTexture(name, width, height, PIXEL_FORMATS[format]);
                if (name === "motionA" || name === "motionB") {
                    motion[name] = tex;
                    part.textures.push(tex);
                } else {
                    sog[name] = tex;
                }
                await this._upload(tex, array);
            },
        });
        if (this._destroyed) throw new Error("AsogPlayer destroyed while loading");

        if (shTex) sog.sh_centroids = shTex;
        sog.shBands = pc.GSplatSogData.calcBands(sog.sh_centroids?.width);
        sog.prepareCodebook();
        const resource = new pc.GSplatSogResource(device, sog, { prepareCenters: false });
        part.sog = null; // the resource owns the SOG textures now
        part.asset = new pc.Asset(`${this.options.name}-${part.index}`, "gsplat", null);
        part.asset.resource = resource;
        part.asset.loaded = true;
        this.app.assets.add(part.asset);

        const entity = new pc.Entity(`AsogSegment${part.index}`, this.app);
        entity.enabled = false;
        entity.addComponent("gsplat", {
            asset: part.asset,
            unified: true,
            ...(this.options.layers ? { layers: this.options.layers } : {}),
        });
        const gs = entity.gsplat;
        gs.setWorkBufferModifier({ glsl: ASOG_CHUNK_GLSL, wgsl: ASOG_CHUNK_WGSL });
        gs.setParameter("uAsogA", motion.motionA);
        gs.setParameter("uAsogB", motion.motionB);
        gs.setParameter("uAsogClips", from.clipTex);
        gs.workBufferUpdate = pc.WORKBUFFER_UPDATE_ALWAYS;
        this.entity.addChild(entity);
        part.entity = entity;

        if (cpuSort) {
            resource.centers = data.centers;
            const A = data.motion.A;
            for (let i = 0; i < n && !part.moving; i++) part.moving = (A[i * 4 + 3] & 0x10000) === 0;
            if (part.moving && this._clipSort) {
                part.motionId = resource.id;
                part.sorted = true;
                this._sendMotion({
                    command: "asogInit", id: resource.id, n, centers: data.centers.slice(), A, B: data.motion.B, clips: data.clips.slice(),
                });
            } else if (part.moving) {
                if (!this._worker) {
                    this._worker = new Worker(URL.createObjectURL(new Blob([sortWorkerSource()], { type: "application/javascript" })));
                    this._worker.onmessage = (e) => this._onSorted(e.data);
                }
                part.sortId = ++this._sortIds;
                this._sortParts.set(part.sortId, part);
                const canonical = data.centers.slice();
                const clips = data.clips.slice();
                this._worker.postMessage({
                    init: true, id: part.sortId, n, centers: canonical.buffer, A: A.buffer, B: data.motion.B.buffer, clips: clips.buffer,
                }, [canonical.buffer, A.buffer, data.motion.B.buffer, clips.buffer]);
                part.spare = new Float32Array(n * 3).buffer;
            }
        }
        return data;
    }

    // a failed or cancelled build: free what it made
    _discardBuild(part) {
        part.reader?.cancel();
        part.reader = null;
        part.sog?.destroy();
        part.sog = null;
        if (part.entity || part.asset) this._release(part);
        for (const t of part.textures) t.destroy();
        part.textures = [];
        part.state = "idle";
    }

    // takes a part out of the scene now and frees it two frames later (see destroy()); it can load again
    _release(part) {
        const { entity, asset, textures, sortId, motionId } = part;
        Object.assign(part, {
            state: "idle", entity: null, asset: null, textures: [], bounds: null, moving: false,
            sortId: 0, sortBusy: false, sortTime: NaN, spare: null, sorted: false, motionId: 0,
        });
        if (motionId) {
            this._motion.delete(motionId);
            for (const sorter of this._sorters) sorter.worker?.postMessage({ command: "asogRelease", id: motionId });
        }
        if (sortId) {
            this._sortParts.delete(sortId);
            this._worker?.postMessage({ release: true, id: sortId });
        }
        entity?.parent?.removeChild(entity);
        this.app.once("frameend", () => this.app.once("frameend", () => this._free(entity, asset, textures)));
    }

    _free(entity, asset, textures) {
        entity?.destroy();
        if (asset) {
            const data = asset.resource?.gsplatData;
            // shared: freed with the player
            if (data && (data.sh_centroids === this._shTex || data.sh_centroids === this._hq?.shTex)) data.sh_centroids = null;
            asset.unload();
            this.app.assets.remove(asset);
        }
        for (const t of textures) t.destroy();
    }

    /**
     * Layered files: for each layer, whether every segment of it at the current time is in the scene (one entry
     * for a file without layers).
     * @returns {boolean[]}
     */
    get layersShown() {
        const now = this._parts.filter((p) => timeUntilSegment(p.seg, this.time, this.duration) === 0);
        const n = Math.max(0, ...this._parts.map((p) => p.layer)) + 1;
        return Array.from({ length: n }, (_, l) => now.filter((p) => p.layer === l).every((p) => p.state === "ready"));
    }

    /** v2: the segments in memory now (decoded, with their textures), and their splats */
    get resident() {
        const ready = this._parts.filter((p) => p.state === "ready");
        return {
            segments: ready.map((p) => p.index),
            inScene: ready.filter((p) => p.entity?.enabled).map((p) => p.index),
            splats: ready.reduce((sum, p) => sum + p.seg.count, 0),
            loading: this._parts.filter((p) => p.state === "loading").map((p) => p.index),
        };
    }

    /** soundtrack volume */
    get volume() {
        return this.options.volume;
    }

    set volume(value) {
        this.options.volume = value;
        if (this._audioSlot) this._audioSlot.volume = value;
    }

    /** true once the soundtrack is decoded and attached */
    /** seconds into the soundtrack at clip time 0 (option soundtrackOffset; may be changed while playing) */
    get soundtrackOffset() {
        return this._soundOffset;
    }

    set soundtrackOffset(value) {
        this._soundOffset = value;
    }

    get hasAudio() {
        return !!this._audioSlot;
    }

    // The soundtrack plays on the entity, cut to the clip's length, and is restarted with every loop of
    // the clip (_syncAudio). Not a looping sound: a sound file is rarely exactly as long as the clip
    // (an mp3 of a 7.1 s clip decodes to 7.082 s), and a looping one would run ahead by the difference
    // every loop.
    async _startAudio(bytes) {
        const buffer = await this.app.systems.sound.context.decodeAudioData(bytes.buffer);
        if (this._destroyed) return;
        const o = this.options;
        this._audioAsset = new pc.Asset(`${o.name}-audio`, "audio", null);
        this._audioAsset.resource = new pc.Sound(buffer);
        this._audioAsset.loaded = true;
        this.app.assets.add(this._audioAsset);
        this.entity.addComponent("sound", {
            positional: o.positional,
            refDistance: o.refDistance,
            maxDistance: o.maxDistance,
            distanceModel: pc.DISTANCE_LINEAR,
        });
        this._audioSlot = this.entity.sound.addSlot("track", {
            asset: this._audioAsset.id,
            loop: false,
            autoPlay: false,
            duration: this.duration + this._soundOffset,
            volume: o.volume,
        });
    }

    _syncAudio() {
        const slot = this._audioSlot;
        // the audio clock stands still until a user gesture unlocks audio, and an instance started
        // before that does not survive it
        const context = this.app.systems.sound.context;
        if (!slot || !this.entity.enabled || context.state !== "running") return;
        // a clock that stands still (paused) pauses the sound
        if (this.time === this._prevTime) {
            if (slot.isPlaying) slot.pause();
            return;
        }
        if (slot.isPaused) slot.resume();
        // what is heard now left the audio graph outputLatency ago
        const target = (this.time + (context.baseLatency || 0) + (context.outputLatency || 0)) % this.duration + this._soundOffset;
        const wrapped = target < this._audioTarget; // the clip looped (or was scrubbed back): start over
        this._audioTarget = target;
        // slot.duration: the sound's length, at most the clip's; a shorter sound is silent for the rest of the loop
        if (target >= slot.duration) return;
        if (wrapped) slot.stop();
        if (!slot.isPlaying) {
            slot.play().currentTime = target;
            return;
        }
        const instance = slot.instances[0];
        const drift = target - instance.currentTime;
        this.audioDrift = drift;
        if (Math.abs(drift) > AUDIO_MAX_DRIFT) {
            instance.currentTime = target;
            this.audioSeeks++;
        }
    }

    _makeTexture(name, width, height, format) {
        return new pc.Texture(this.app.graphicsDevice, {
            name, width, height, format,
            mipmaps: false,
            minFilter: pc.FILTER_NEAREST,
            magFilter: pc.FILTER_NEAREST,
            addressU: pc.ADDRESS_CLAMP_TO_EDGE,
            addressV: pc.ADDRESS_CLAMP_TO_EDGE,
        });
    }

    // Uploads a texture's whole RGBA data. The texture keeps no CPU copy (that would only serve a
    // lost WebGL context, which this player does not recover from). WebGPU gets it in bands, as each
    // write is copied into the GPU process before it is done (engine 2.22 has no Texture.write for it).
    async _upload(tex, data) {
        const device = this.app.graphicsDevice;
        if (!device.isWebGPU) {
            tex._levels[0] = data;
            tex.upload();
            tex._levels[0] = null;
            return;
        }
        const rowLength = tex.width * 4;
        const rows = Math.max(1, Math.floor(UPLOAD_BAND / (rowLength * data.BYTES_PER_ELEMENT)));
        for (let y = 0; y < tex.height; y += rows) {
            const h = Math.min(rows, tex.height - y);
            device.wgpu.queue.writeTexture({ texture: tex.impl.gpuTexture, origin: [0, y, 0] },
                data.subarray(y * rowLength, (y + h) * rowLength),
                { bytesPerRow: rowLength * data.BYTES_PER_ELEMENT, rowsPerImage: h }, [tex.width, h, 1]);
            await device.wgpu.queue.onSubmittedWorkDone();
        }
    }

    _clock() {
        if (this._holdAt !== null) return this._holdAt;
        const d = this.duration;
        const t = this.options.getTime() - this._held;
        if (!this.options.loop && t >= d) return d - 1e-3; // the last frame
        return ((t % d) + d) % d;
    }

    _update() {
        this._prevTime = this.time;
        // v2: a segment of the current time that has not loaded would leave its splats out (the moving person gone, the
        // room showing the hole where she stood), so the clip waits for it as a video buffers: the clock holds. A jump
        // of the clock (the first frame, a seek, a loop of getTime) plays from where the clock says.
        const wall = this.options.getTime();
        const step = wall - this._lastWall;
        const running = step >= 0 && step < 1;
        if (!running) this._held = 0;
        this._lastWall = wall;
        this.time = this._clock();
        if (this.segmented) {
            const missing = (ahead) => this._parts.some((p) => p.layer === 0 && p.state !== "ready" && timeUntilSegment(p.seg, this.time, this.duration) <= ahead);
            if (missing(0)) this._rebuffering = true;
            else if (this._rebuffering && !missing(Math.min(REBUFFER_SECONDS, this.options.lookahead * 0.75))) this._rebuffering = false;
            if (missing(Math.min(REBUFFER_SECONDS, this.options.lookahead * 0.75))) {
                for (const p of this._parts) {
                    if (p.layer > 0 && p.state === "loading" && p.reader && !p.yielded) {
                        p.yielded = true;
                        p.reader.cancel();
                    }
                }
            }
        }
        this.buffering = this.segmented && this._rebuffering;
        if (this.buffering && running) {
            this._held += step;
            this.time = this._clock();
        }
        // the clip's rate (slow motion), from steps that are play (not a seek, a loop or the end of a hold)
        const advance = this.time - this._prevTime;
        if (running && step > 0 && advance > 0 && advance < 4 * step) this._rate += (advance / step - this._rate) * 0.1;
        this._modelInv.copy(this.entity.getWorldTransform()).invert();
        if (this._hq) this._swapReady();
        const now = performance.now();
        const sortDue = this._worker && now >= this._nextSortAt;
        let sortBytes = 0;
        for (const part of this._parts) {
            // a Range load that a seek made unnecessary
            if (part.state === "loading" && part.reader && !this._wanted(part, this.time)) part.reader.cancel();
            if (part.state !== "ready" || !part.entity) continue;
            if (this.segmented && !this._wanted(part, this.time)) {
                this._release(part); // played (the loader does it too, but only between two loads)
                continue;
            }
            const show = timeUntilSegment(part.seg, this.time, this.duration) <= this.options.preroll;
            if (part.entity.enabled !== show) part.entity.enabled = show;
            if (!show) continue;
            const gs = part.entity.gsplat;
            gs.setParameter("uAsogTime", this.time);
            gs.setParameter("uAsogModelInv", this._modelInv.data);
            // new centres only when the time moved (the sorter re-sorts camera moves by itself)
            if (sortDue && part.moving && !part.sortBusy && this.time !== part.sortTime && this._cpuSorterIdle(part)) {
                part.sortBusy = true;
                part.sortTime = this.time;
                const out = part.spare;
                part.spare = null;
                const lead = this.time !== this._prevTime && !this.buffering ? (this.options.sortLead ?? 0) : 0;
                this._worker.postMessage({ id: part.sortId, time: Math.min(this.time + lead, this.duration), out }, [out]);
                sortBytes += part.seg.count * 12;
            }
        }
        if (sortBytes) this._nextSortAt = now + sortBytes / (this.options.centersRate ?? CENTERS_COPY_RATE) * 1000;
        if (this._clipSort) this._driveSorters();
        if (this._audioSlot) this._syncAudio();
    }

    // upgrade: replaces each part whose upgraded build is ready (WebGL: with centres for a time), within this frame;
    // a background fetch gives way to a stream that is buffering
    _swapReady() {
        for (let k = 0; k < this._parts.length; k++) {
            const old = this._parts[k], next = old.replacement;
            if (!next || old.state !== "ready" || next.state !== "ready" || (next.moving && this._worker && !next.sorted)) continue;
            old.replacement = null;
            this._parts[k] = next;
            if (old.entity && next.entity) next.entity.enabled = old.entity.enabled;
            this._release(old);
        }
        if (this.buffering) this._hq.reader?.cancel();
    }

    // WebGL, sorter "clip": each engine CPU sorter (the unified renderer's, one for each camera and layer; engine
    // internals) sorts with a worker of ours, and while the clip plays it sorts again as soon as its last job is back
    _driveSorters() {
        // once more when it stops: the last job sorted ahead of the time it stopped at
        const due = this.time !== this._prevTime || this._sortAsked !== this.time;
        for (const camData of this.app.renderer.gsplatDirector?.camerasMap?.values() ?? []) {
            for (const layerData of camData.layersMap?.values() ?? []) {
                const manager = layerData.gsplatManager, sorter = manager?.cpuSorter;
                if (!sorter) continue;
                if (!sorter.asogPlayer) this._adoptSorter(manager, sorter);
                if (sorter.asogPlayer === this && due && this._motion.size) manager.sortNeeded = true;
            }
        }
    }

    _adoptSorter(manager, sorter) {
        const worker = new Worker(URL.createObjectURL(new Blob([asogSortWorkerSource()], { type: "application/javascript" })));
        const post = worker.postMessage.bind(worker);
        worker.postMessage = (msg, transfer) => {
            if (msg?.command === "sort") {
                msg.asogTime = this._sortAsked = this._sortTimeAhead();
                this._sortPostedAt = performance.now();
            }
            post(msg, transfer);
        };
        worker.addEventListener("message", (e) => {
            const latency = (performance.now() - this._sortPostedAt) / 1000;
            this._sortLatency += (latency - this._sortLatency) * 0.2;
            this.sortStats = { ms: e.data.sortTime, latency, ahead: e.data.asogTime - this.time };
        });
        worker.addEventListener("message", sorter.onSorted.bind(sorter));
        // the engine's worker goes, with its job (its order buffer is lost; the sorter makes another)
        sorter.worker.terminate();
        sorter.worker = worker;
        sorter.asogPlayer = this;
        sorter.jobsInFlight = 0;
        sorter.hasNewVersion = false;
        sorter.pendingSorted = null;
        sorter.centersSet.clear();
        for (const [id, msg] of this._motion) {
            if (!msg) continue;
            post(msg, [msg.centers.buffer, msg.A.buffer, msg.B.buffer, msg.clips.buffer]);
            this._motion.set(id, null);
        }
        const state = manager.world?.getState(manager.world.lastWorldStateVersion);
        if (state) {
            sorter.updateCentersForSplats(state.splats);
            state.sortParametersSet = false;
        }
        manager.sortNeeded = true;
        this._sorters.push(sorter);
    }

    // a moving part's motion to the sorters' workers, given (not copied: 50 bytes a splat) to the first; kept until there
    // is one. A sorter made later (another camera or layer) sorts the parts it missed by their canonical centres.
    _sendMotion(msg) {
        const [first, ...rest] = this._sorters.filter((s) => s.worker);
        if (!first) {
            this._motion.set(msg.id, msg);
            return;
        }
        this._motion.set(msg.id, null);
        for (const sorter of rest) sorter.worker.postMessage(msg);
        first.worker.postMessage(msg, [msg.centers.buffer, msg.A.buffer, msg.B.buffer, msg.clips.buffer]);
    }

    // the clip time a sort job asked for now sorts at: ahead while the clip plays, by when its order is on screen
    _sortTimeAhead() {
        if (this.time === this._prevTime || this.buffering) return this.time;
        const lead = this.options.sortLead ?? Math.min(1.5 * this._sortLatency * this._rate, 0.5);
        return Math.min(this.time + lead, this.duration);
    }

    // Is a CPU sorter drawing this part, and has none of those that do more than one sort job? (engine internals: the
    // unified renderer's sorter for each camera and layer)
    _cpuSorterIdle(part) {
        const id = part.asset.resource.id;
        let used = false;
        for (const camData of this.app.renderer.gsplatDirector?.camerasMap?.values() ?? []) {
            for (const layerData of camData.layersMap?.values() ?? []) {
                const sorter = layerData.gsplatManager?.cpuSorter;
                if (!sorter?.centersSet?.has(id)) continue;
                if (sorter.jobsInFlight > 1) return false;
                used = true;
            }
        }
        return used;
    }

    _onSorted({ id, out }) {
        const part = this._sortParts.get(id);
        if (!part) return; // released meanwhile
        part.sortBusy = false;
        part.sorted = true;
        part.spare = out;
        const res = part.asset?.resource;
        if (!res) return;
        res.centers.set(new Float32Array(out));
        res.centersVersion++;
    }

    /** Stops playing and frees everything (also while loading: load() then rejects). */
    destroy() {
        if (this._destroyed) return;
        this._destroyed = true;
        this._abort.abort(new Error("AsogPlayer destroyed while loading"));
        this._firstFrame?.reject(new Error("AsogPlayer destroyed while loading"));
        this.app.off("update", this._onUpdate);
        this._worker?.terminate();
        this._worker = null;
        for (const id of this._motion.keys()) for (const sorter of this._sorters) sorter.worker?.postMessage({ command: "asogRelease", id });
        this._motion.clear();
        this._seq?.cancel();
        this._file?.reader.cancel();
        this._hq?.reader?.cancel();
        this._hq?.store.close();
        this._audioSlot = null;
        const { entity, _audioAsset: audioAsset } = this;
        const parts = this._parts.flatMap((p) => (p.replacement ? [p, p.replacement] : [p])).map((p) => {
            p.reader?.cancel();
            p.sog?.destroy(); // SOG textures made before the resource was
            const owned = [p.entity, p.asset, p.textures];
            Object.assign(p, { sog: null, entity: null, asset: null, textures: [] });
            return owned;
        });
        const textures = this._textures;
        this.entity = this._audioAsset = null;
        this._parts = [];
        this._textures = [];
        const release = () => {
            for (const [e, a, t] of parts) this._free(e, a, t);
            entity?.destroy();
            if (audioAsset) this.app.assets.remove(audioAsset);
            for (const t of textures) t.destroy();
        };
        if (!entity) {
            release();
            return;
        }
        // Engine 2.22.6: destroying a gsplat entity nulls its placement's resource at once, while the
        // unified renderer still lists the placement until it next reconciles the layer; with the CPU
        // sorter (WebGL) its streaming update then throws every frame. So the clip leaves the scene
        // first and is freed two frames later, when the renderer has let go of it and its textures
        // (one frame is not enough on WebGPU: the next frame's submit still binds them).
        entity.parent?.removeChild(entity);
        this.app.once("frameend", () => this.app.once("frameend", release));
    }
}
