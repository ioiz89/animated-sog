/**
 * Source of a worker that stands in for the PlayCanvas unified CPU sorter's worker (WebGL) and sorts moving splats
 * where they are at the clip's time.
 *
 * The engine's worker sorts the centres the main thread last gave it (resource.centers): for a 4D clip those were
 * evaluated for a time in another worker, copied to the main thread, copied again for the engine's worker and only
 * then sorted, a few times a second at most for millions of splats (each copy is 12 bytes a splat), so the order
 * drawn was up to a quarter second old and moving faces went dark. This worker holds the motion of the moving splat
 * sets itself and evaluates their centres for the time that comes with each sort job: one job, no copies.
 *
 * It speaks the engine's protocol (PlayCanvas 2.22, GSplatUnifiedSorter; the sort itself is the engine's, ported:
 * camera-weighted distance bins and a counting sort) plus:
 *   → { command: "asogInit", id, n, centers, A, B, clips }  the motion of the splat set of the engine resource `id`
 *                                                          (canonical centres f32 xyz, motionA, motionB, clip table)
 *   → { command: "asogRelease", id }
 *   → { command: "sort", ..., asogTime }                  asogTime: the clip time the moving sets are sorted at
 *   ← { order, count, version, sortTime, asogTime }        as the engine's answer; sortTime in ms
 */
import { halfTable } from "../core/half.js";
import { clipWeight, createMotion, evaluateCenters, evaluateSplat, readMotion, temporalWeight } from "../core/motion.js";

// Sort bins as the engine's GSplatSortBinWeights: 32 distance bins, those near the camera get more of the buckets
function SortBinWeights() {
    const numBins = 32;
    const tiers = [[0, 40], [2, 20], [5, 8], [10, 3], [Infinity, 1]];
    const weightByDistance = new Float32Array(numBins);
    for (let d = 0; d < numBins; d++) weightByDistance[d] = tiers.find(([max]) => d <= max)[1];
    const binWeights = new Float32Array(numBins * 2), bitsPerBin = new Float32Array(numBins);
    let lastCameraBin = -1, lastBucketCount = -1;
    return {
        cameraBin(radial, minDist, range) {
            if (radial) return numBins - 1;
            return Math.max(0, Math.min(numBins - 1, Math.floor(-minDist / range * numBins)));
        },
        compute(cameraBin, bucketCount) {
            if (cameraBin === lastCameraBin && bucketCount === lastBucketCount) return binWeights;
            lastCameraBin = cameraBin;
            lastBucketCount = bucketCount;
            let total = 0;
            for (let i = 0; i < numBins; i++) total += (bitsPerBin[i] = weightByDistance[Math.abs(i - cameraBin)]);
            let accumulated = 0;
            for (let i = 0; i < numBins; i++) {
                const divider = Math.max(1, Math.floor(bitsPerBin[i] / total * bucketCount));
                binWeights[i * 2] = accumulated;
                binWeights[i * 2 + 1] = divider;
                accumulated += divider;
            }
            if (accumulated > bucketCount) {
                const last = (numBins - 1) * 2 + 1;
                binWeights[last] = Math.max(1, binWeights[last] - (accumulated - bucketCount));
            }
            return binWeights;
        },
    };
}

function asogSortWorkerMain() {
    const half = halfTable();
    const numBins = 32;
    const binBase = new Float32Array(numBins + 1), binDivider = new Float32Array(numBins + 1);
    const weights = SortBinWeights();
    const centersMap = new Map(); // engine resource id -> its centres (as the engine's worker)
    const moving = new Map();     // engine resource id -> { n, centers, A, B, clips, moved, movedTime }
    let intervalsData = null, indexMap = null, keys = null, counts = null;

    // the centres of a set at time t: moving sets evaluated (once per time), the others as given
    const centersAt = (id, t) => {
        const m = moving.get(id);
        if (!m || !(t >= 0)) return centersMap.get(id);
        if (m.movedTime !== t) {
            evaluateCenters(m.n, m.centers, m.A, m.B, m.clips, half, t, m.moved);
            m.movedTime = t;
        }
        return m.moved;
    };

    const buildIndexMap = (data) => {
        const { ids, pixelOffsets, intervals, totalActiveSplats } = data;
        if (!indexMap || indexMap.length < totalActiveSplats) indexMap = new Uint32Array(totalActiveSplats);
        let k = 0;
        for (let p = 0; p < ids.length; p++) {
            const centers = centersMap.get(ids[p]);
            const iv = intervals[p].length > 0 ? intervals[p] : [0, centers.length / 3];
            for (let i = 0; i < iv.length; i += 2) {
                let w = pixelOffsets[p][i / 2];
                for (let j = iv[i]; j < iv[i + 1]; j++) indexMap[k++] = w++;
            }
        }
    };

    const distanceRange = (sortParams, radial) => {
        let minDist = Infinity, maxDist = -Infinity;
        for (const { transformedDirection: dir, transformedPosition: pos, offset, scale, aabbMin, aabbMax } of sortParams) {
            if (radial) {
                for (let c = 0; c < 8; c++) {
                    const dx = (c & 1 ? aabbMax[0] : aabbMin[0]) - pos.x;
                    const dy = (c & 2 ? aabbMax[1] : aabbMin[1]) - pos.y;
                    const dz = (c & 4 ? aabbMax[2] : aabbMin[2]) - pos.z;
                    maxDist = Math.max(maxDist, Math.sqrt(dx * dx + dy * dy + dz * dz) * scale);
                }
                minDist = 0;
            } else {
                const lo = (dir.x >= 0 ? aabbMin[0] : aabbMax[0]) * dir.x + (dir.y >= 0 ? aabbMin[1] : aabbMax[1]) * dir.y + (dir.z >= 0 ? aabbMin[2] : aabbMax[2]) * dir.z;
                const hi = (dir.x >= 0 ? aabbMax[0] : aabbMin[0]) * dir.x + (dir.y >= 0 ? aabbMax[1] : aabbMin[1]) * dir.y + (dir.z >= 0 ? aabbMax[2] : aabbMin[2]) * dir.z;
                const a = lo * scale + offset, b = hi * scale + offset;
                minDist = Math.min(minDist, a, b);
                maxDist = Math.max(maxDist, a, b);
            }
        }
        if (minDist === Infinity) minDist = maxDist = 0;
        return { minDist, maxDist: Math.max(maxDist, 0) };
    };

    const sort = (sortParams, radial, order, t) => {
        const start = performance.now();
        const data = intervalsData;
        const n = data.totalActiveSplats;
        const { minDist, maxDist } = distanceRange(sortParams, radial);
        const bucketCount = 2 ** Math.max(10, Math.min(20, Math.round(Math.log2(n / 4)))) + 1;
        if (keys?.length !== n) keys = new Uint32Array(n);
        if (counts?.length !== bucketCount) counts = new Uint32Array(bucketCount);
        else counts.fill(0);
        const range = maxDist - minDist;
        const bw = weights.compute(weights.cameraBin(radial, minDist, range), bucketCount);
        for (let i = 0; i < numBins; i++) {
            binBase[i] = bw[i * 2];
            binDivider[i] = bw[i * 2 + 1];
        }
        binBase[numBins] = binBase[numBins - 1] + binDivider[numBins - 1];
        binDivider[numBins] = 0;
        const invBinRange = numBins / range;
        let k = 0;
        for (let p = 0; p < sortParams.length; p++) {
            const centers = centersAt(data.ids[p], t);
            const iv = data.intervals[p].length > 0 ? data.intervals[p] : [0, centers.length / 3];
            const { transformedDirection: dir, transformedPosition: pos, offset, scale } = sortParams[p];
            for (let i = 0; i < iv.length; i += 2) {
                const end = iv[i + 1] * 3;
                if (radial) {
                    for (let s = iv[i] * 3; s < end; s += 3) {
                        const dx = centers[s] - pos.x, dy = centers[s + 1] - pos.y, dz = centers[s + 2] - pos.z;
                        const d = (range - Math.sqrt(dx * dx + dy * dy + dz * dz) * scale) * invBinRange;
                        const bin = d >>> 0;
                        const key = (binBase[bin] + binDivider[bin] * (d - bin)) >>> 0;
                        keys[k++] = key;
                        counts[key]++;
                    }
                } else {
                    const sx = dir.x * scale, sy = dir.y * scale, sz = dir.z * scale, add = offset - minDist;
                    for (let s = iv[i] * 3; s < end; s += 3) {
                        const d = (centers[s] * sx + centers[s + 1] * sy + centers[s + 2] * sz + add) * invBinRange;
                        const bin = d >>> 0;
                        const key = (binBase[bin] + binDivider[bin] * (d - bin)) >>> 0;
                        keys[k++] = key;
                        counts[key]++;
                    }
                }
            }
        }
        for (let i = 1; i < bucketCount; i++) counts[i] += counts[i - 1];
        for (let i = 0; i < n; i++) order[--counts[keys[i]]] = indexMap[i];
        self.postMessage({ order: order.buffer, count: n, version: data.version, sortTime: performance.now() - start, asogTime: t }, [order.buffer]);
    };

    self.addEventListener("message", (e) => {
        const msg = e.data;
        switch (msg.command) {
            case "addCenters": centersMap.set(msg.id, new Float32Array(msg.centers)); break;
            case "removeCenters": centersMap.delete(msg.id); break;
            case "intervals":
                intervalsData = msg;
                buildIndexMap(msg);
                break;
            case "sort": sort(msg.sortParams, !!msg.radialSorting, new Uint32Array(msg.order), msg.asogTime); break;
            case "asogInit":
                moving.set(msg.id, {
                    n: msg.n, centers: msg.centers, A: msg.A, B: msg.B, clips: msg.clips,
                    moved: new Float32Array(msg.n * 3), movedTime: NaN,
                });
                break;
            case "asogRelease": moving.delete(msg.id); break;
        }
    });
}

/**
 * The worker's JavaScript source (for `new Worker(URL.createObjectURL(new Blob([source])))`).
 * @returns {string}
 */
export function asogSortWorkerSource() {
    const parts = [halfTable, temporalWeight, clipWeight, createMotion, readMotion, evaluateSplat, evaluateCenters, SortBinWeights];
    return `${parts.map(String).join("\n")}\n(${asogSortWorkerMain})();\n`;
}
