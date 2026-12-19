/**
 * IndexedDB persistence for trained models.
 *
 * Why IndexedDB and not localStorage: the head is Float64Array weights plus a
 * scaler, and localStorage is a ~5 MB string-only store. A 384-d 3-class head is
 * only ~9 KB, but the extractor config, thresholds and action settings belong
 * with it, and IndexedDB stores structured values without JSON round-tripping
 * every Float64Array.
 *
 * Schema (db `tmjs`, v1):
 *   models  keyPath 'id'   -- one record per saved model
 *   events  keyPath 'id' autoIncrement -- match/no-match audit log
 */
const DB = 'tmjs';
/**
 * MUST match samples.ts. Both modules open the same database, and IndexedDB
 * throws "the requested version (1) is less than the existing version (2)" if
 * one of them asks for an older version — which broke the MVP page for anyone
 * who had visited the studio first. Bump both together, and create every store
 * in both upgrade handlers so whichever module opens first leaves a complete DB.
 */
const VERSION = 2;
/**
 * Open WITHOUT pinning a version number.
 *
 * Pinning was fragile in practice: two modules share this database, and a
 * browser holding a stale cached copy of one module requests an older version
 * than the DB already has, which throws "the requested version (1) is less than
 * the existing version (2)" and kills the page. Observed live — a fresh fetch of
 * store.js reported VERSION 2 while the imported (cached) copy reported 1.
 *
 * Calling open() with no version opens whatever exists, so a stale module can
 * never downgrade-request. If a required store is missing we reopen at
 * version+1 and create it. Self-healing, and immune to module cache skew.
 */
function openAt(version) {
    return new Promise((res, rej) => {
        const req = version === undefined
            ? indexedDB.open(DB)
            : indexedDB.open(DB, version);
        req.onupgradeneeded = () => {
            const db = req.result;
            if (!db.objectStoreNames.contains('models')) {
                db.createObjectStore('models', { keyPath: 'id' });
            }
            if (!db.objectStoreNames.contains('events')) {
                const s = db.createObjectStore('events', { keyPath: 'id', autoIncrement: true });
                s.createIndex('byModel', 'modelId');
                s.createIndex('byTs', 'ts');
            }
            if (!db.objectStoreNames.contains('samples')) {
                const s = db.createObjectStore('samples', { keyPath: 'id', autoIncrement: true });
                s.createIndex('byProject', 'project');
                s.createIndex('byLabel', 'label');
            }
        };
        req.onsuccess = () => res(req.result);
        req.onerror = () => rej(req.error);
    });
}
const NEEDED = ['models', 'events', 'samples'];
/** Open, and if a store is missing, bump the version once to create it. */
async function open() {
    let db = await openAt();
    const missing = NEEDED.filter(n => !db.objectStoreNames.contains(n));
    if (missing.length) {
        const next = db.version + 1;
        db.close();
        db = await openAt(next);
    }
    return db;
}
function tx(store, mode, fn) {
    return open().then(db => new Promise((res, rej) => {
        const t = db.transaction(store, mode);
        const r = fn(t.objectStore(store));
        r.onsuccess = () => res(r.result);
        r.onerror = () => rej(r.error);
        t.oncomplete = () => db.close();
    }));
}
export const store = {
    saveModel(m) {
        return tx('models', 'readwrite', s => s.put(m));
    },
    getModel(id) {
        return tx('models', 'readonly', s => s.get(id));
    },
    listModels() {
        return tx('models', 'readonly', s => s.getAll())
            .then(rows => rows.sort((a, b) => b.createdAt - a.createdAt));
    },
    deleteModel(id) {
        return tx('models', 'readwrite', s => s.delete(id));
    },
    addEvent(e) {
        return tx('events', 'readwrite', s => s.add(e));
    },
    listEvents(limit = 50) {
        return tx('events', 'readonly', s => s.getAll())
            .then(rows => rows.sort((a, b) => b.ts - a.ts).slice(0, limit));
    },
    clearEvents() {
        return tx('events', 'readwrite', s => s.clear());
    },
    /** Rough byte estimate — useful to show the head really is small. */
    async usage() {
        const [ms, es] = await Promise.all([this.listModels(), this.listEvents(10000)]);
        const bytes = ms.reduce((n, m) => n + (m.mu.length + m.sd.length + m.W.length + m.b.length) * 8, 0);
        return { models: ms.length, events: es.length, bytes };
    },
};
/** IndexedDB is unavailable in Node; callers can degrade gracefully. */
export const hasIDB = typeof indexedDB !== 'undefined';
//# sourceMappingURL=store.js.map