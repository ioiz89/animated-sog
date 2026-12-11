/**
 * Byte readers over an .asog source. Both read whole byte ranges front to back
 * (`read(offset, length)` with increasing offsets), so a file is decoded while it downloads
 * and never held whole in memory. `openRange` opens a reader on one byte range of a source (an HTTP
 * Range request for a URL), for players that fetch v2 segments out of order.
 */

/**
 * @typedef {object} ByteReader
 * @property {(offset: number, length: number) => Promise<Uint8Array>} read - a new array the caller owns
 * @property {() => void} cancel - stops the download
 * @property {number} position - file position of the next byte a front-to-back read can start at
 * @property {boolean} ranges - the source can also be read out of order (openRange): an HTTP server that
 *   answered a Range request, a Blob, bytes in memory
 */

/**
 * @typedef {string | URL | Response | Blob | ReadableStream<Uint8Array> | ArrayBuffer | ArrayBufferView} AsogSource
 */

/**
 * Reads a ReadableStream (a fetch body) front to back, skipping what lies between ranges.
 * @implements {ByteReader}
 */
export class StreamReader {
    /**
     * @param {ReadableStream<Uint8Array>} stream
     * @param {number} total - byte size for progress, 0 if unknown
     * @param {(progress: number) => void} [onProgress]
     * @param {number} [start] - file position of the stream's first byte
     * @param {boolean} [ranges] - see ByteReader
     */
    constructor(stream, total, onProgress, start = 0, ranges = false) {
        this._reader = stream.getReader();
        this._chunk = new Uint8Array(0);
        this._at = 0;        // read position in _chunk
        this._received = 0;
        this._pos = start;   // file position of the next byte
        this._total = total;
        this._onProgress = onProgress;
        this.ranges = ranges;
    }

    get position() {
        return this._pos;
    }

    async _next() {
        const { done, value } = await this._reader.read();
        if (done) throw new Error("asog: the file ends early");
        this._chunk = value;
        this._at = 0;
        this._received += value.length;
        if (this._total) this._onProgress?.(Math.min(1, this._received / this._total));
    }

    /**
     * @param {number} offset
     * @param {number} length
     * @returns {Promise<Uint8Array>}
     */
    async read(offset, length) {
        if (offset < this._pos) throw new Error("asog: data out of file order");
        while (this._pos < offset) {
            if (this._at === this._chunk.length) await this._next();
            const k = Math.min(offset - this._pos, this._chunk.length - this._at);
            this._at += k;
            this._pos += k;
        }
        const out = new Uint8Array(length);
        for (let o = 0; o < length;) {
            if (this._at === this._chunk.length) await this._next();
            const k = Math.min(length - o, this._chunk.length - this._at);
            out.set(this._chunk.subarray(this._at, this._at + k), o);
            this._at += k;
            this._pos += k;
            o += k;
        }
        return out;
    }

    cancel() {
        this._reader.cancel().catch(() => {});
    }
}

/**
 * Reads a file that is already in memory. Returns copies, so the decoder may free what it reads.
 * @implements {ByteReader}
 */
export class BufferReader {
    /**
     * @param {Uint8Array} bytes
     * @param {(progress: number) => void} [onProgress]
     */
    constructor(bytes, onProgress) {
        this._bytes = bytes;
        this._onProgress = onProgress;
        this.position = 0;
        this.ranges = true;
    }

    /**
     * @param {number} offset
     * @param {number} length
     * @returns {Promise<Uint8Array>}
     */
    async read(offset, length) {
        if (offset + length > this._bytes.length) throw new Error("asog: the file ends early");
        this._onProgress?.((offset + length) / this._bytes.length);
        this.position = offset + length;
        return this._bytes.slice(offset, offset + length);
    }

    cancel() {}
}

/**
 * Reads one byte range of a file that is in memory (a v2 segment kept in a cache): file positions
 * [start, start + bytes.length). Returns copies, so the decoder may free what it reads.
 * @implements {ByteReader}
 */
export class SliceReader {
    /**
     * @param {Uint8Array} bytes
     * @param {number} start - file position of bytes[0]
     */
    constructor(bytes, start) {
        this._bytes = bytes;
        this._start = start;
        this.position = start;
        this.ranges = true;
    }

    /**
     * @param {number} offset
     * @param {number} length
     * @returns {Promise<Uint8Array>}
     */
    async read(offset, length) {
        const at = offset - this._start;
        if (at < 0 || at + length > this._bytes.length) throw new Error("asog: read outside the cached range");
        this.position = offset + length;
        return this._bytes.slice(at, at + length);
    }

    cancel() {}
}

/**
 * Opens a reader on a URL, a fetch Response, a Blob, a ReadableStream or bytes in memory.
 *
 * A URL is fetched with `Range: bytes=0-` (a CORS-safelisted header, so no preflight), which tells
 * whether the server serves byte ranges (`ranges`: it answered 206) while the reader still reads the
 * whole file front to back. A fetch that fails with the header is tried once more without it.
 * @param {AsogSource} source
 * @param {{ onProgress?: (progress: number) => void, fetchOptions?: RequestInit }} [options]
 * @returns {Promise<ByteReader>}
 */
export async function openReader(source, { onProgress, fetchOptions } = {}) {
    if (typeof source === "string" || source instanceof URL) {
        let resp;
        try {
            resp = await fetch(source, withRange(fetchOptions, "bytes=0-"));
        } catch (e) {
            if (fetchOptions?.signal?.aborted) throw e;
            resp = await fetch(source, fetchOptions);
        }
        if (!resp.ok) throw new Error(`asog: download failed, HTTP ${resp.status} ${source}`);
        return responseReader(resp, onProgress);
    }
    if (source instanceof ArrayBuffer) return new BufferReader(new Uint8Array(source), onProgress);
    if (ArrayBuffer.isView(source)) {
        return new BufferReader(new Uint8Array(source.buffer, source.byteOffset, source.byteLength), onProgress);
    }
    if (typeof Response !== "undefined" && source instanceof Response) return responseReader(source, onProgress);
    if (typeof Blob !== "undefined" && source instanceof Blob) return new StreamReader(source.stream(), source.size, onProgress, 0, true);
    if (source && typeof (/** @type {any} */ (source).getReader) === "function") {
        return new StreamReader(/** @type {ReadableStream<Uint8Array>} */ (source), 0, onProgress);
    }
    throw new TypeError("asog: unsupported source (expected a URL, Response, Blob, ReadableStream or bytes)");
}

/**
 * Opens a reader on the bytes [offset, offset + length) of a source that can be read out of order
 * (ByteReader.ranges): an HTTP Range request for a URL, a slice of a Blob, the bytes in memory. The reader
 * takes file positions, like one from openReader.
 * @param {AsogSource} source - the source passed to openReader
 * @param {number} offset
 * @param {number} length
 * @param {{ fetchOptions?: RequestInit, onProgress?: (progress: number) => void }} [options] - onProgress: of the range
 * @returns {Promise<ByteReader>}
 */
export async function openRange(source, offset, length, { fetchOptions, onProgress } = {}) {
    if (typeof source === "string" || source instanceof URL) {
        const resp = await fetch(source, withRange(fetchOptions, `bytes=${offset}-${offset + length - 1}`));
        if (resp.status !== 206 || !resp.body) {
            resp.body?.cancel().catch(() => {});
            throw new Error(`asog: byte range not served, HTTP ${resp.status} ${source}`);
        }
        return new StreamReader(resp.body, length, onProgress, offset, true);
    }
    if (typeof Blob !== "undefined" && source instanceof Blob) {
        return new StreamReader(source.slice(offset, offset + length).stream(), length, onProgress, offset, true);
    }
    if (source instanceof ArrayBuffer) return new BufferReader(new Uint8Array(source));
    if (ArrayBuffer.isView(source)) return new BufferReader(new Uint8Array(source.buffer, source.byteOffset, source.byteLength));
    throw new TypeError("asog: this source cannot be read out of order");
}

/**
 * @param {RequestInit | undefined} fetchOptions
 * @param {string} range
 * @returns {RequestInit}
 */
function withRange(fetchOptions, range) {
    const headers = new Headers(fetchOptions?.headers);
    headers.set("Range", range);
    return { ...fetchOptions, headers };
}

/**
 * @param {Response} resp
 * @param {((progress: number) => void) | undefined} onProgress
 */
function responseReader(resp, onProgress) {
    if (!resp.body) throw new Error("asog: the response has no body");
    // fetch decodes a content-encoded body, so Content-Length is then not its size
    const total = resp.headers.get("content-encoding") ? 0 : Number(resp.headers.get("content-length")) || 0;
    return new StreamReader(resp.body, total, onProgress, 0, resp.status === 206);
}
