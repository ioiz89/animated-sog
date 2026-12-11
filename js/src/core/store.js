/**
 * A browser store for the bytes of v2 segments (IndexedDB), so a player can keep what it downloaded across
 * loops and visits. IndexedDB also works on plain http pages (the Cache API needs a secure context).
 */

const DB_NAME = "asog-segments";
const STORE = "segments";

/**
 * @typedef {object} SegmentStore
 * @property {(key: string) => Promise<Uint8Array | null>} get
 * @property {(key: string, bytes: Uint8Array) => Promise<void>} put - rejects when the browser refuses (quota)
 * @property {(prefix: string) => Promise<string[]>} keys - the stored keys that start with prefix
 * @property {() => void} close
 */

/**
 * Opens the store; null where IndexedDB is not available (or refused, e.g. some private windows).
 * @returns {Promise<SegmentStore | null>}
 */
export async function openSegmentStore() {
    if (typeof indexedDB === "undefined") return null;
    let db;
    try {
        db = await new Promise((resolve, reject) => {
            const req = indexedDB.open(DB_NAME, 1);
            req.onupgradeneeded = () => req.result.createObjectStore(STORE);
            req.onsuccess = () => resolve(req.result);
            req.onerror = () => reject(req.error);
            req.onblocked = () => reject(new Error("asog: segment store blocked"));
        });
    } catch {
        return null;
    }
    /**
     * @param {IDBTransactionMode} mode
     * @param {(store: IDBObjectStore) => IDBRequest} op
     */
    const run = (mode, op) => new Promise((resolve, reject) => {
        const tx = db.transaction(STORE, mode);
        const req = op(tx.objectStore(STORE));
        tx.oncomplete = () => resolve(req.result);
        tx.onerror = tx.onabort = () => reject(tx.error ?? req.error ?? new Error("asog: segment store failed"));
    });
    return {
        async get(key) {
            const value = await run("readonly", (s) => s.get(key));
            return value instanceof ArrayBuffer ? new Uint8Array(value) : null;
        },
        async put(key, bytes) {
            const buffer = bytes.byteOffset === 0 && bytes.byteLength === bytes.buffer.byteLength
                ? bytes.buffer : bytes.slice().buffer;
            await run("readwrite", (s) => s.put(buffer, key));
        },
        async keys(prefix) {
            const range = IDBKeyRange.bound(prefix, prefix + "￿");
            return /** @type {string[]} */ (await run("readonly", (s) => s.getAllKeys(range)));
        },
        close() {
            db.close();
        },
    };
}
