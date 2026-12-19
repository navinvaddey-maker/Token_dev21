//! static/local_vault.js — Browser & Mobile 3-Tier On-Device Local Folder & RAG Vault
//! ARCH: §2.1 Ask RAG Data Source Boundary (Own Data) — Keeps raw documents
//! (.pdf, .docx, .csv, .tsv, .xlsx, .pptx, .txt, .md) strictly on-device across Desktop
//! Chromium (File System Access API), Mobile/Safari/Firefox (OPFS), and ephemeral Session Folder
//! fallback, with hardened ZIP/OOXML parsing, RFC-4180 tabular extraction, self-hosted pdf.js
//! extraction, Web Crypto SHA-256 deduplication, and BM25 + phrase-boost local top-k retrieval.

/**
 * Pure-JS SHA-256 fallback used only in environments lacking `crypto.subtle`.
 *
 * # Arguments
 * * `bytes` - Input `Uint8Array` payload
 *
 * # Returns
 * Lowercase 64-character hexadecimal SHA-256 digest.
 */
function oryxComputeSha256Fallback(bytes) {
    const K = new Uint32Array([
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
        0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
        0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
        0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
        0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
        0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
        0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
        0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
    ]);
    const H = new Uint32Array([
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a,
        0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19,
    ]);
    const bitLen = bytes.length * 8;
    const paddedLen = Math.ceil((bytes.length + 9) / 64) * 64;
    const padded = new Uint8Array(paddedLen);
    padded.set(bytes);
    padded[bytes.length] = 0x80;
    const view = new DataView(padded.buffer);
    const hiBits = Math.floor(bitLen / 0x100000000);
    const loBits = bitLen >>> 0;
    view.setUint32(paddedLen - 8, hiBits, false);
    view.setUint32(paddedLen - 4, loBits, false);

    const W = new Uint32Array(64);
    const rotr = (x, n) => (x >>> n) | (x << (32 - n));
    for (let off = 0; off < paddedLen; off += 64) {
        for (let i = 0; i < 16; i++) {
            W[i] = view.getUint32(off + i * 4, false);
        }
        for (let i = 16; i < 64; i++) {
            const s0 = rotr(W[i - 15], 7) ^ rotr(W[i - 15], 18) ^ (W[i - 15] >>> 3);
            const s1 = rotr(W[i - 2], 17) ^ rotr(W[i - 2], 19) ^ (W[i - 2] >>> 10);
            W[i] = (W[i - 16] + s0 + W[i - 7] + s1) >>> 0;
        }
        let [a, b, c, d, e, f, g, h] = H;
        for (let i = 0; i < 64; i++) {
            const S1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
            const ch = (e & f) ^ (~e & g);
            const t1 = (h + S1 + ch + K[i] + W[i]) >>> 0;
            const S0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
            const maj = (a & b) ^ (a & c) ^ (b & c);
            const t2 = (S0 + maj) >>> 0;
            h = g;
            g = f;
            f = e;
            e = (d + t1) >>> 0;
            d = c;
            c = b;
            b = a;
            a = (t1 + t2) >>> 0;
        }
        H[0] = (H[0] + a) >>> 0;
        H[1] = (H[1] + b) >>> 0;
        H[2] = (H[2] + c) >>> 0;
        H[3] = (H[3] + d) >>> 0;
        H[4] = (H[4] + e) >>> 0;
        H[5] = (H[5] + f) >>> 0;
        H[6] = (H[6] + g) >>> 0;
        H[7] = (H[7] + h) >>> 0;
    }
    return Array.from(H).map(w => w.toString(16).padStart(8, '0')).join('');
}

/**
 * Browser & mobile 3-tier on-device local folder vault (`OryxLocalVault`).
 * Manages folder permissions, incremental SHA-256 indexing, local extraction,
 * and BM25 top-k retrieval without uploading raw files.
 */
class OryxLocalVaultEngine {
    constructor() {
        this.DEFAULT_FOLDER_NAME = 'Oryx-Docs';
        this.SUPPORTED_EXTENSIONS = ['.pdf', '.docx', '.csv', '.tsv', '.xlsx', '.pptx', '.txt', '.md'];
        this.MAX_FILE_BYTES = 50 * 1024 * 1024;
        this.MAX_OFFICE_XML_BYTES = 16 * 1024 * 1024;
        this.MAX_DOCX_XML_BYTES = this.MAX_OFFICE_XML_BYTES;
        this.MAX_TOTAL_ZIP_XML_BYTES = 64 * 1024 * 1024;
        this.MAX_ARCHIVE_ENTRIES = 2000;
        this.MAX_TOTAL_EXTRACTED_BYTES = 20 * 1024 * 1024;
        this.MAX_XLSX_SHEETS = 50;
        this.MAX_PPTX_SLIDES = 200;
        this.MAX_TABLE_ROWS_PER_SHEET = 5000;
        this.MAX_TABLE_COLS = 100;
        this.CSV_ROWS_PER_PAGE = 200;
        this.MAX_PDF_EXTRACTED_CHARS = 10 * 1024 * 1024;
        this.MAX_CHUNK_BYTES = 7800;
        this.CHUNK_WORDS = 200;
        this.CHUNK_OVERLAP = 32;
        this.DB_NAME = 'oryx_local_vault_db';
        this.DB_VERSION = 1;

        this.status = 'disconnected'; // 'disconnected' | 'needs_permission' | 'connected'
        this.tier = null; // 'os_folder' | 'opfs_folder' | 'session_folder' | null
        this.folderName = '';
        this.activeUserId = null;
        this.writable = false;
        this.persistent = false;
        this.dirHandle = null;
        this.files = new Map();
        this.sessionBuffers = new Map();
        this._db = null;
        this._pdfExtractor = null;
    }

    /**
     * Sanitizes a user-supplied folder name against traversal and OS-reserved characters.
     *
     * # Arguments
     * * `raw` - Raw folder name string entered by the user
     *
     * # Returns
     * Sanitized folder name (max 64 chars), defaulting to `'Oryx-Docs'` when blank or invalid.
     */
    sanitizeFolderName(raw) {
        try {
            let cleaned = String(raw ?? '')
                .replace(/[\u0000-\u001f\u007f]/g, ' ')
                .replace(/\.\./g, ' ')
                .replace(/[/\\<>:"|?*]/g, ' ')
                .replace(/\s+/g, ' ')
                .trim()
                .replace(/^\.+|\.+$/g, '')
                .trim();
            if (cleaned.length > 64) {
                cleaned = cleaned.slice(0, 64).trim();
            }
            if (!cleaned || cleaned === '.' || cleaned === '..') {
                return this.DEFAULT_FOLDER_NAME;
            }
            return cleaned;
        } catch (err) {
            console.warn('[OryxLocalVault] sanitizeFolderName fallback:', err);
            return this.DEFAULT_FOLDER_NAME;
        }
    }

    /**
     * Sanitizes a file name, stripping directory components and validating extension.
     *
     * # Arguments
     * * `raw` - Raw file name or relative path
     *
     * # Returns
     * Safe basename with a supported extension.
     *
     * # Errors
     * Throws `Error` when the file name is empty or lacks a supported extension.
     */
    sanitizeFileName(raw) {
        const str = String(raw ?? '').replace(/[\u0000-\u001f\u007f]/g, '').trim();
        const parts = str.split(/[/\\]+/).filter(Boolean);
        let base = parts.length > 0 ? parts[parts.length - 1] : '';
        base = base
            .replace(/\.\.+/g, '.')
            .replace(/[<>:"|?*]/g, '_')
            .replace(/\s+/g, ' ')
            .trim();
        if (!base || base === '.' || base === '..') {
            throw new Error('Invalid file name.');
        }
        const dotIdx = base.lastIndexOf('.');
        const ext = dotIdx >= 0 ? base.slice(dotIdx).toLowerCase() : '';
        if (!this.SUPPORTED_EXTENSIONS.includes(ext)) {
            throw new Error(`Unsupported file extension "${ext || 'none'}". Supported: ${this.SUPPORTED_EXTENSIONS.join(', ')}`);
        }
        const stem = base.slice(0, dotIdx).trim();
        if (!stem) {
            throw new Error('File name stem cannot be empty.');
        }
        return `${stem}${ext}`;
    }

    /**
     * Sanitizes a relative file path (e.g. from `webkitRelativePath`), stripping traversal
     * segments while preserving safe nested subfolder names and enforcing supported extension.
     *
     * # Arguments
     * * `rawPath` - Raw relative path string
     *
     * # Returns
     * Normalized relative path joined by `/` (e.g. `legal/nda.pdf`).
     *
     * # Errors
     * Throws `Error` when the final filename is invalid or lacks a supported extension.
     */
    sanitizeRelativeFilePath(rawPath) {
        const cleaned = String(rawPath ?? '').replace(/[\u0000-\u001f\u007f]/g, '').trim();
        const rawSegments = cleaned.split(/[/\\]+/).filter(Boolean);
        if (rawSegments.length <= 1) {
            return this.sanitizeFileName(cleaned);
        }
        const safeDirs = [];
        // Sanitize all parent directory segments safely while preserving nested folder hierarchy.
        const dirCandidates = rawSegments.slice(0, -1);
        for (const seg of dirCandidates) {
            const safeSeg = seg
                .replace(/\.\.+/g, '')
                .replace(/[<>:"|?*]/g, '_')
                .replace(/\s+/g, ' ')
                .trim()
                .replace(/^\.+|\.+$/g, '')
                .trim();
            if (safeSeg && safeSeg !== '.' && safeSeg !== '..' && !safeSeg.startsWith('.')) {
                safeDirs.push(safeSeg.slice(0, 64));
            }
            if (safeDirs.length >= 6) break;
        }
        const safeFile = this.sanitizeFileName(rawSegments[rawSegments.length - 1]);
        return safeDirs.length > 0 ? `${safeDirs.join('/')}/${safeFile}` : safeFile;
    }

    /**
     * Extracts normalized lowercase extension (e.g. `.pdf`) or `''`.
     */
    _getExtension(fileName) {
        const lower = String(fileName || '').toLowerCase();
        const idx = lower.lastIndexOf('.');
        return idx >= 0 ? lower.slice(idx) : '';
    }

    /**
     * Detects browser/OS filesystem capabilities to pick the optimal storage tier.
     *
     * # Returns
     * `{ osLabel, isMobile, supportsOsFolder, supportsOpfs, preferredTier }`
     */
    detectPlatformCapabilities() {
        try {
            const nav = typeof navigator !== 'undefined' ? navigator : {};
            const win = typeof window !== 'undefined' ? window : {};
            const ua = String(nav.userAgent || '');
            const platform = String(nav.platform || '');
            const maxTouch = Number(nav.maxTouchPoints || 0);

            const isIpadDesktopUa = platform === 'MacIntel' && maxTouch > 1;
            const isIos = /iPhone|iPad|iPod/i.test(ua) || isIpadDesktopUa;
            const isAndroid = /Android/i.test(ua);
            const isMobile = isIos || isAndroid;

            let osLabel = 'Browser';
            if (isIos) osLabel = 'iOS / iPadOS';
            else if (isAndroid) osLabel = 'Android';
            else if (/Mac/i.test(platform) || /Macintosh/i.test(ua)) osLabel = 'macOS';
            else if (/Win/i.test(platform) || /Windows/i.test(ua)) osLabel = 'Windows';
            else if (/Linux/i.test(platform) || /Linux/i.test(ua)) osLabel = 'Linux';

            const supportsOsFolder = typeof win.showDirectoryPicker === 'function' && !isMobile;
            const supportsOpfs = Boolean(nav.storage && typeof nav.storage.getDirectory === 'function');
            const preferredTier = supportsOsFolder
                ? 'os_folder'
                : (supportsOpfs ? 'opfs_folder' : 'session_folder');

            return {
                osLabel,
                isMobile,
                supportsOsFolder,
                supportsOpfs,
                preferredTier,
            };
        } catch (err) {
            console.warn('[OryxLocalVault] detectPlatformCapabilities failed:', err);
            return {
                osLabel: 'Browser',
                isMobile: false,
                supportsOsFolder: false,
                supportsOpfs: false,
                preferredTier: 'session_folder',
            };
        }
    }

    /**
     * Opens or returns the cached IndexedDB database (`oryx_local_vault_db`).
     * Returns `null` gracefully in environments without `indexedDB` (e.g. JSDOM).
     */
    async _openDb() {
        if (this._db) return this._db;
        if (typeof indexedDB === 'undefined') {
            return null;
        }
        return await new Promise((resolve, reject) => {
            try {
                const req = indexedDB.open(this.DB_NAME, this.DB_VERSION);
                req.onupgradeneeded = (event) => {
                    const db = event.target.result;
                    if (!db.objectStoreNames.contains('handles')) {
                        db.createObjectStore('handles');
                    }
                    if (!db.objectStoreNames.contains('files')) {
                        db.createObjectStore('files', { keyPath: 'source_file' });
                    }
                    if (!db.objectStoreNames.contains('meta')) {
                        db.createObjectStore('meta');
                    }
                };
                req.onsuccess = () => {
                    this._db = req.result;
                    resolve(this._db);
                };
                req.onerror = () => {
                    reject(req.error || new Error('IndexedDB open failed'));
                };
            } catch (err) {
                reject(err);
            }
        });
    }

    async _idbGet(storeName, key) {
        const db = await this._openDb();
        if (!db) return null;
        return await new Promise((resolve, reject) => {
            try {
                const tx = db.transaction(storeName, 'readonly');
                const store = tx.objectStore(storeName);
                const req = store.get(key);
                req.onsuccess = () => resolve(req.result ?? null);
                req.onerror = () => reject(req.error || new Error(`IndexedDB get failed on ${storeName}`));
            } catch (err) {
                reject(err);
            }
        });
    }

    async _idbGetAll(storeName) {
        const db = await this._openDb();
        if (!db) return [];
        return await new Promise((resolve, reject) => {
            try {
                const tx = db.transaction(storeName, 'readonly');
                const store = tx.objectStore(storeName);
                const req = store.getAll();
                req.onsuccess = () => resolve(Array.isArray(req.result) ? req.result : []);
                req.onerror = () => reject(req.error || new Error(`IndexedDB getAll failed on ${storeName}`));
            } catch (err) {
                reject(err);
            }
        });
    }

    async _idbPut(storeName, value, key) {
        const db = await this._openDb();
        if (!db) return;
        await new Promise((resolve, reject) => {
            try {
                const tx = db.transaction(storeName, 'readwrite');
                tx.oncomplete = () => resolve();
                tx.onerror = () => reject(tx.error || new Error(`IndexedDB put failed on ${storeName}`));
                tx.onabort = () => reject(tx.error || new Error(`IndexedDB put aborted on ${storeName}`));
                const store = tx.objectStore(storeName);
                const req = key !== undefined ? store.put(value, key) : store.put(value);
                req.onerror = () => reject(req.error || new Error(`IndexedDB put failed on ${storeName}`));
            } catch (err) {
                reject(err);
            }
        });
    }

    async _idbDelete(storeName, key) {
        const db = await this._openDb();
        if (!db) return;
        await new Promise((resolve, reject) => {
            try {
                const tx = db.transaction(storeName, 'readwrite');
                tx.oncomplete = () => resolve();
                tx.onerror = () => reject(tx.error || new Error(`IndexedDB delete failed on ${storeName}`));
                tx.onabort = () => reject(tx.error || new Error(`IndexedDB delete aborted on ${storeName}`));
                const store = tx.objectStore(storeName);
                const req = store.delete(key);
                req.onerror = () => reject(req.error || new Error(`IndexedDB delete failed on ${storeName}`));
            } catch (err) {
                reject(err);
            }
        });
    }

    async _idbClear(storeName) {
        const db = await this._openDb();
        if (!db) return;
        await new Promise((resolve, reject) => {
            try {
                const tx = db.transaction(storeName, 'readwrite');
                tx.oncomplete = () => resolve();
                tx.onerror = () => reject(tx.error || new Error(`IndexedDB clear failed on ${storeName}`));
                tx.onabort = () => reject(tx.error || new Error(`IndexedDB clear aborted on ${storeName}`));
                const store = tx.objectStore(storeName);
                const req = store.clear();
                req.onerror = () => reject(req.error || new Error(`IndexedDB clear failed on ${storeName}`));
            } catch (err) {
                reject(err);
            }
        });
    }

    /**
     * Resolves the authenticated user's isolated OPFS root directory (`oryx-user-<sha256_24>`),
     * preventing cross-user data leakage on shared browsers/devices.
     *
     * # Arguments
     * * `create` - Whether to create the per-user OPFS namespace directory if missing
     *
     * # Errors
     * Throws `Error` when `activeUserId` is missing or OPFS is unavailable.
     */
    async _getOpfsUserRoot(create = true) {
        const uid = this.activeUserId ? String(this.activeUserId).trim() : '';
        if (!uid) {
            throw new Error('Authenticated user ID is required for on-device OPFS storage.');
        }
        if (typeof navigator === 'undefined' || !navigator.storage || typeof navigator.storage.getDirectory !== 'function') {
            throw new Error('OPFS storage is unavailable in this browser.');
        }
        const uidBytes = new TextEncoder().encode(uid);
        const uidHex = (await this.computeSha256Hex(uidBytes)).slice(0, 24);
        const root = await navigator.storage.getDirectory();
        return await root.getDirectoryHandle(`oryx-user-${uidHex}`, { create });
    }

    /**
     * Initializes IndexedDB state ONLY for an authenticated `userId`, enforcing strict
     * cross-user isolation (stale handles/chunks from a different user are purged).
     * For guests (`!userId`), stays `'disconnected'` without hydrating IndexedDB.
     *
     * # Arguments
     * * `userId` - Authenticated user ID (or null/undefined for guest sessions)
     *
     * # Returns
     * Current vault status object (`getStatus()`).
     */
    async init(userId = null) {
        this.files.clear();
        this.sessionBuffers.clear();
        this.status = 'disconnected';
        this.tier = null;
        this.folderName = '';
        this.writable = false;
        this.persistent = false;
        this.dirHandle = null;

        const uid = userId ? String(userId).trim() : null;
        if (!uid) {
            this.activeUserId = null;
            return this.getStatus();
        }
        this.activeUserId = uid;

        try {
            const meta = await this._idbGet('meta', 'vault_state');
            if (!meta || !meta.tier) {
                return this.getStatus();
            }

            // ARCH: §2.1 & multi-tenancy — Purge any persisted folder state owned by another user.
            if (!meta.userId || String(meta.userId) !== uid) {
                await this._idbClear('handles');
                await this._idbClear('files');
                await this._idbClear('meta');
                return this.getStatus();
            }

            const savedFiles = await this._idbGetAll('files');
            for (const rec of savedFiles) {
                if (rec && rec.source_file) {
                    this.files.set(rec.source_file, rec);
                }
            }

            this.tier = meta.tier;
            this.folderName = this.sanitizeFolderName(meta.folderName || this.DEFAULT_FOLDER_NAME);
            this.writable = Boolean(meta.writable);
            this.persistent = Boolean(meta.persistent);

            if (meta.tier === 'os_folder') {
                const handle = await this._idbGet('handles', 'dir_handle');
                if (!handle) {
                    this.status = 'disconnected';
                    this.dirHandle = null;
                    return this.getStatus();
                }
                this.dirHandle = handle;
                let perm = 'prompt';
                if (typeof handle.queryPermission === 'function') {
                    perm = await handle.queryPermission({ mode: 'read' });
                }
                if (perm === 'granted') {
                    this.status = 'connected';
                    await this.syncFolder();
                } else if (perm === 'prompt') {
                    this.status = 'needs_permission';
                } else {
                    this.status = 'disconnected';
                }
            } else if (meta.tier === 'opfs_folder') {
                const caps = this.detectPlatformCapabilities();
                if (!caps.supportsOpfs) {
                    this.status = 'disconnected';
                    this.dirHandle = null;
                    return this.getStatus();
                }
                try {
                    const userRoot = await this._getOpfsUserRoot(false);
                    const handle = await userRoot.getDirectoryHandle(this.folderName, { create: false });
                    this.dirHandle = handle;
                    this.status = 'connected';
                    await this.syncFolder();
                } catch (opfsErr) {
                    console.warn('[OryxLocalVault] Saved OPFS folder unavailable:', opfsErr);
                    this.status = 'disconnected';
                    this.dirHandle = null;
                }
            } else {
                this.status = 'disconnected';
                this.dirHandle = null;
            }
            return this.getStatus();
        } catch (err) {
            console.warn('[OryxLocalVault] init failed:', err);
            this.status = 'disconnected';
            this.dirHandle = null;
            return this.getStatus();
        }
    }

    /**
     * Prompts the user to pick a parent OS directory and creates/connects the sanitized
     * subfolder (default `Oryx-Docs`), persisting the handle and indexing documents locally.
     *
     * # Arguments
     * * `rawFolderName` - Desired folder name (sanitized before directory creation)
     *
     * # Errors
     * Throws `Error` if File System Access API is unavailable or directory creation fails.
     */
    async createAndConnectOsFolder(rawFolderName) {
        if (typeof window === 'undefined' || typeof window.showDirectoryPicker !== 'function') {
            throw new Error('OS folder picker is unavailable in this browser.');
        }
        const cleanName = this.sanitizeFolderName(rawFolderName);
        const parentHandle = await window.showDirectoryPicker({
            id: 'oryx-docs-parent',
            mode: 'readwrite',
            startIn: 'documents',
        });
        const subHandle = await parentHandle.getDirectoryHandle(cleanName, { create: true });

        this.dirHandle = subHandle;
        this.tier = 'os_folder';
        this.folderName = cleanName;
        this.writable = true;
        this.persistent = true;
        this.status = 'connected';
        this.files.clear();
        this.sessionBuffers.clear();

        await this._idbClear('files');
        await this._idbPut('handles', subHandle, 'dir_handle');
        await this._idbPut(
            'meta',
            { tier: 'os_folder', folderName: cleanName, writable: true, persistent: true, userId: this.activeUserId },
            'vault_state',
        );

        return await this.syncFolder();
    }

    /**
     * Prompts the user to choose an existing OS folder (read-only permission) and indexes it.
     *
     * # Errors
     * Throws `Error` if File System Access API is unavailable or user cancels.
     */
    async connectExistingOsFolder() {
        if (typeof window === 'undefined' || typeof window.showDirectoryPicker !== 'function') {
            throw new Error('OS folder picker is unavailable in this browser.');
        }
        const handle = await window.showDirectoryPicker({
            id: 'oryx-docs-vault',
            mode: 'read',
            startIn: 'documents',
        });
        const cleanName = this.sanitizeFolderName(handle.name);

        this.dirHandle = handle;
        this.tier = 'os_folder';
        this.folderName = cleanName;
        this.writable = false;
        this.persistent = true;
        this.status = 'connected';
        this.files.clear();
        this.sessionBuffers.clear();

        await this._idbClear('files');
        await this._idbPut('handles', handle, 'dir_handle');
        await this._idbPut(
            'meta',
            { tier: 'os_folder', folderName: cleanName, writable: false, persistent: true, userId: this.activeUserId },
            'vault_state',
        );

        return await this.syncFolder();
    }

    /**
     * Re-requests permission on a previously persisted `FileSystemDirectoryHandle`.
     *
     * # Errors
     * Throws `Error` if no saved handle exists or permission is denied.
     */
    async reconnectSavedFolder() {
        if (!this.dirHandle || typeof this.dirHandle.requestPermission !== 'function') {
            throw new Error('No saved folder handle is available to reconnect.');
        }
        const mode = this.writable ? 'readwrite' : 'read';
        const perm = await this.dirHandle.requestPermission({ mode });
        if (perm === 'granted') {
            this.status = 'connected';
            return await this.syncFolder();
        }
        throw new Error('Folder permission was not granted. Please allow access to reconnect.');
    }

    /**
     * Creates and connects an on-device OPFS folder (mobile/Safari/Firefox) or falls back
     * to an in-memory session folder if OPFS is unavailable.
     *
     * # Arguments
     * * `rawFolderName` - Desired folder name (sanitized; defaults to `'Oryx-Docs'`)
     */
    async createAndConnectDeviceFolder(rawFolderName) {
        const cleanName = this.sanitizeFolderName(rawFolderName);
        const caps = this.detectPlatformCapabilities();

        if (caps.supportsOpfs) {
            let persistent = false;
            if (typeof navigator !== 'undefined' && navigator.storage && typeof navigator.storage.persist === 'function') {
                try {
                    persistent = Boolean(await navigator.storage.persist());
                } catch (err) {
                    console.warn('[OryxLocalVault] navigator.storage.persist failed:', err);
                }
            }
            const userRoot = await this._getOpfsUserRoot(true);
            const handle = await userRoot.getDirectoryHandle(cleanName, { create: true });

            this.dirHandle = handle;
            this.tier = 'opfs_folder';
            this.folderName = cleanName;
            this.writable = true;
            this.persistent = persistent;
            this.status = 'connected';
            this.files.clear();
            this.sessionBuffers.clear();

            await this._idbClear('files');
            await this._idbDelete('handles', 'dir_handle');
            await this._idbPut(
                'meta',
                { tier: 'opfs_folder', folderName: cleanName, writable: true, persistent, userId: this.activeUserId },
                'vault_state',
            );

            const summary = await this.syncFolder();
            return { ...summary, persistent, ephemeral: false };
        }

        // Fallback: in-memory session folder (when neither OS picker nor OPFS is supported)
        this.dirHandle = null;
        this.tier = 'session_folder';
        this.folderName = cleanName;
        this.writable = true;
        this.persistent = false;
        this.status = 'connected';
        this.files.clear();
        this.sessionBuffers.clear();

        await this._idbClear('files');
        await this._idbDelete('handles', 'dir_handle');
        await this._idbPut(
            'meta',
            { tier: 'session_folder', folderName: cleanName, writable: true, persistent: false, userId: this.activeUserId },
            'vault_state',
        );

        return {
            folderName: cleanName,
            tier: 'session_folder',
            indexed: 0,
            skipped: 0,
            removed: 0,
            failed: 0,
            totalFiles: 0,
            totalChunks: 0,
            persistent: false,
            ephemeral: true,
        };
    }

    /**
     * Imports files from `<input type="file">` or drag-and-drop into the connected
     * OPFS, writable OS folder, or session memory vault, extracting & indexing chunks locally.
     *
     * # Arguments
     * * `fileList` - `FileList` or `Array<File>`
     */
    async importFilesToFolder(fileList) {
        if (this.status !== 'connected') {
            throw new Error('Connect or create a local folder before importing files.');
        }
        const items = Array.from(fileList || []);
        let added = 0;
        let skipped = 0;
        let failed = 0;
        const errors = [];

        for (const file of items) {
            if (!file) continue;
            let safePath;
            try {
                const rawRel = (this.tier === 'opfs_folder' || this.tier === 'session_folder') && file.webkitRelativePath
                    ? file.webkitRelativePath
                    : file.name;
                safePath = this.sanitizeRelativeFilePath(rawRel);
            } catch (nameErr) {
                skipped++;
                errors.push(`${file.name || 'file'}: ${nameErr.message}`);
                continue;
            }

            if (Number(file.size || 0) > this.MAX_FILE_BYTES) {
                skipped++;
                errors.push(`${safePath}: exceeds 50 MiB local file limit`);
                continue;
            }

            try {
                if (this.tier === 'os_folder' && !this.writable) {
                    throw new Error('Connected OS folder is read-only. Add files in your OS file manager and click Resync.');
                }

                // Extract & validate BEFORE writing bytes to disk/OPFS so corrupt/bomb files never persist.
                const arrayBuffer = await file.arrayBuffer();
                const bytes = new Uint8Array(arrayBuffer);
                const ext = this._getExtension(safePath);
                const sha256 = await this.computeSha256Hex(bytes);
                const pages = await this._extractPagesByExtension(ext, arrayBuffer, safePath);
                const chunks = this._chunkPages(safePath, ext, pages);

                if ((this.tier === 'opfs_folder' || (this.tier === 'os_folder' && this.writable)) && this.dirHandle) {
                    const segments = safePath.split('/').filter(Boolean);
                    let targetDir = this.dirHandle;
                    for (let i = 0; i < segments.length - 1; i++) {
                        targetDir = await targetDir.getDirectoryHandle(segments[i], { create: true });
                    }
                    const fh = await targetDir.getFileHandle(segments[segments.length - 1], { create: true });
                    const writable = await fh.createWritable();
                    try {
                        await writable.write(bytes);
                    } finally {
                        await writable.close();
                    }
                } else if (this.tier === 'session_folder') {
                    this.sessionBuffers.set(safePath, bytes);
                }

                const record = {
                    source_file: safePath,
                    file_extension: ext,
                    size_bytes: bytes.byteLength,
                    sha256,
                    updated_at: new Date().toISOString(),
                    chunks,
                };
                this.files.set(safePath, record);
                await this._idbPut('files', record);
                added++;
            } catch (err) {
                failed++;
                errors.push(`${safePath}: ${err.message || 'import failed'}`);
            }
        }

        return { added, skipped, failed, errors };
    }

    /**
     * Removes a file from the connected writable folder (when applicable) and local index.
     *
     * # Arguments
     * * `sourceFile` - Relative path / filename key stored in `this.files`
     */
    async removeFileFromFolder(sourceFile) {
        const key = String(sourceFile || '');
        if (!key) {
            throw new Error('Missing file identifier.');
        }

        if ((this.tier === 'opfs_folder' || (this.tier === 'os_folder' && this.writable)) && this.dirHandle) {
            const segments = key.split('/').filter(Boolean);
            if (segments.length === 1 && typeof this.dirHandle.removeEntry === 'function') {
                try {
                    await this.dirHandle.removeEntry(segments[0]);
                } catch (err) {
                    if (err?.name !== 'NotFoundError') {
                        throw err;
                    }
                }
            } else if (segments.length > 1) {
                try {
                    let parent = this.dirHandle;
                    for (let i = 0; i < segments.length - 1; i++) {
                        parent = await parent.getDirectoryHandle(segments[i], { create: false });
                    }
                    if (typeof parent.removeEntry === 'function') {
                        await parent.removeEntry(segments[segments.length - 1]);
                    }
                } catch (err) {
                    if (err?.name !== 'NotFoundError') {
                        throw err;
                    }
                }
            }
        }

        this.sessionBuffers.delete(key);
        this.files.delete(key);
        await this._idbDelete('files', key);
        return { removed: true, source_file: key };
    }

    /**
     * Disconnects the active folder and purges persisted IndexedDB handles, metadata,
     * and cached chunks while never deleting files from a user's real OS folder.
     * Optionally removes OPFS directory contents when `clearLocalData` is true.
     *
     * # Arguments
     * * `options.clearLocalData` - When true, also removes OPFS directory contents
     * * `options.preserveOsFiles` - Safety flag preserving real OS disk files (always true for os_folder)
     */
    async disconnectFolder({ clearLocalData = false, preserveOsFiles = true } = {}) {
        const prevTier = this.tier;
        const prevFolder = this.folderName;

        // Never delete files in real OS folders; only delete OPFS directory when explicitly requested.
        if (clearLocalData && prevTier === 'opfs_folder' && prevFolder && preserveOsFiles !== false) {
            try {
                if (this.activeUserId) {
                    const userRoot = await this._getOpfsUserRoot(false);
                    if (typeof userRoot.removeEntry === 'function') {
                        await userRoot.removeEntry(prevFolder, { recursive: true });
                    }
                }
            } catch (err) {
                console.warn('[OryxLocalVault] Failed to clear OPFS directory on disconnect:', err);
            }
        }

        this.status = 'disconnected';
        this.tier = null;
        this.folderName = '';
        this.writable = false;
        this.persistent = false;
        this.dirHandle = null;
        this.files.clear();
        this.sessionBuffers.clear();

        await this._idbClear('handles');
        await this._idbClear('meta');
        await this._idbClear('files');
    }

    /**
     * Purges all in-memory and IndexedDB vault state on logout or 401 expiry
     * without deleting the user's real OS files or OPFS documents.
     */
    async clearSessionOnLogout() {
        this.activeUserId = null;
        await this.disconnectFolder({ clearLocalData: false, preserveOsFiles: true });
    }

    /**
     * Recursively scans a directory handle up to `maxDepth`, skipping `.` dotfiles.
     */
    async _collectDirectoryFiles(dirHandle, prefix = '', depth = 0, maxDepth = 8, out = []) {
        if (!dirHandle || depth > maxDepth) return out;
        for await (const [name, entry] of dirHandle.entries()) {
            if (!name || name.startsWith('.')) continue;
            const relPath = prefix ? `${prefix}/${name}` : name;
            if (entry.kind === 'directory') {
                await this._collectDirectoryFiles(entry, relPath, depth + 1, maxDepth, out);
            } else if (entry.kind === 'file') {
                const ext = this._getExtension(name);
                if (this.SUPPORTED_EXTENSIONS.includes(ext)) {
                    out.push({ relPath, ext, handle: entry });
                }
            }
        }
        return out;
    }

    /**
     * Incrementally scans the connected folder using SHA-256 deduplication,
     * extracting new/changed files and pruning deleted entries.
     *
     * # Errors
     * Throws `Error` if no folder is connected.
     */
    async syncFolder() {
        if (this.status !== 'connected') {
            throw new Error('No local folder is currently connected.');
        }

        if (this.tier === 'session_folder') {
            return {
                folderName: this.folderName,
                tier: this.tier,
                indexed: 0,
                skipped: this.files.size,
                removed: 0,
                failed: 0,
                totalFiles: this.files.size,
                totalChunks: this._countTotalChunks(),
            };
        }

        if (!this.dirHandle) {
            throw new Error('Directory handle missing.');
        }

        const discovered = await this._collectDirectoryFiles(this.dirHandle, '', 0, 8, []);
        const seen = new Set();
        let indexed = 0;
        let skipped = 0;
        let removed = 0;
        let failed = 0;

        for (const item of discovered) {
            seen.add(item.relPath);
            try {
                const file = await item.handle.getFile();
                if (Number(file.size || 0) > this.MAX_FILE_BYTES) {
                    failed++;
                    continue;
                }
                const arrayBuffer = await file.arrayBuffer();
                const bytes = new Uint8Array(arrayBuffer);
                const sha256 = await this.computeSha256Hex(bytes);

                const existing = this.files.get(item.relPath);
                if (existing && existing.sha256 === sha256) {
                    skipped++;
                    continue;
                }

                const pages = await this._extractPagesByExtension(item.ext, arrayBuffer, item.relPath);
                const chunks = this._chunkPages(item.relPath, item.ext, pages);
                const record = {
                    source_file: item.relPath,
                    file_extension: item.ext,
                    size_bytes: bytes.byteLength,
                    sha256,
                    updated_at: new Date().toISOString(),
                    chunks,
                };
                this.files.set(item.relPath, record);
                await this._idbPut('files', record);
                indexed++;
            } catch (err) {
                console.warn(`[OryxLocalVault] Failed to sync ${item.relPath}:`, err);
                failed++;
            }
        }

        for (const key of Array.from(this.files.keys())) {
            if (!seen.has(key)) {
                this.files.delete(key);
                await this._idbDelete('files', key);
                removed++;
            }
        }

        return {
            folderName: this.folderName,
            tier: this.tier,
            indexed,
            skipped,
            removed,
            failed,
            totalFiles: this.files.size,
            totalChunks: this._countTotalChunks(),
        };
    }

    _countTotalChunks() {
        let total = 0;
        for (const rec of this.files.values()) {
            total += Array.isArray(rec.chunks) ? rec.chunks.length : 0;
        }
        return total;
    }

    /**
     * Lists indexed files sorted alphabetically by `source_file`.
     */
    listFiles() {
        return Array.from(this.files.values())
            .map(rec => ({
                source_file: rec.source_file,
                file_extension: rec.file_extension,
                size_bytes: rec.size_bytes,
                chunk_count: Array.isArray(rec.chunks) ? rec.chunks.length : 0,
                updated_at: rec.updated_at,
            }))
            .sort((a, b) => a.source_file.localeCompare(b.source_file));
    }

    /**
     * Returns current status, active storage tier, counts, and platform capabilities.
     */
    getStatus() {
        return {
            status: this.status,
            tier: this.tier,
            folderName: this.folderName,
            writable: this.writable,
            persistent: this.persistent,
            fileCount: this.files.size,
            chunkCount: this._countTotalChunks(),
            capabilities: this.detectPlatformCapabilities(),
        };
    }

    isConnected() {
        return this.status === 'connected';
    }

    needsPermission() {
        return this.status === 'needs_permission';
    }

    /**
     * Computes lowercase SHA-256 hex digest using Web Crypto (with pure-JS fallback).
     */
    async computeSha256Hex(uint8Array) {
        const bytes = ArrayBuffer.isView(uint8Array)
            ? new Uint8Array(uint8Array.buffer, uint8Array.byteOffset, uint8Array.byteLength)
            : new Uint8Array(uint8Array || 0);
        try {
            const cryptoObj = typeof globalThis !== 'undefined' ? globalThis.crypto : null;
            if (cryptoObj && cryptoObj.subtle && typeof cryptoObj.subtle.digest === 'function') {
                const digest = await cryptoObj.subtle.digest('SHA-256', bytes);
                return Array.from(new Uint8Array(digest))
                    .map(b => b.toString(16).padStart(2, '0'))
                    .join('');
            }
        } catch (err) {
            console.warn('[OryxLocalVault] Web Crypto SHA-256 failed, using JS fallback:', err);
        }
        return oryxComputeSha256Fallback(bytes);
    }

    async _extractPagesByExtension(ext, arrayBuffer, fileName) {
        if (ext === '.txt' || ext === '.md') {
            return this.extractTextPages(new Uint8Array(arrayBuffer));
        }
        if (ext === '.csv') {
            return this.extractCsvOrTsvPages(arrayBuffer, ',', fileName);
        }
        if (ext === '.tsv') {
            return this.extractCsvOrTsvPages(arrayBuffer, '\t', fileName);
        }
        if (ext === '.docx') {
            return await this.extractDocxPages(arrayBuffer);
        }
        if (ext === '.xlsx') {
            return await this.extractXlsxPages(arrayBuffer);
        }
        if (ext === '.pptx') {
            return await this.extractPptxPages(arrayBuffer);
        }
        if (ext === '.pdf') {
            return await this.extractPdfPages(arrayBuffer, fileName);
        }
        throw new Error(`Unsupported file extension: ${ext}`);
    }

    /**
     * Decodes UTF-8 plain-text or Markdown bytes into page 1.
     */
    extractTextPages(bytes) {
        const u8 = ArrayBuffer.isView(bytes)
            ? new Uint8Array(bytes.buffer, bytes.byteOffset, bytes.byteLength)
            : new Uint8Array(bytes || 0);
        const text = new TextDecoder('utf-8').decode(u8);
        return [{ page_number: 1, text }];
    }

    _toUint8Array(input) {
        return ArrayBuffer.isView(input)
            ? new Uint8Array(input.buffer, input.byteOffset, input.byteLength)
            : new Uint8Array(input || 0);
    }

    _collapseWhitespace(str) {
        return String(str || '').replace(/\s+/g, ' ').trim();
    }

    _basenameOnly(fileName) {
        const clean = String(fileName || 'table').replace(/\\/g, '/');
        const idx = clean.lastIndexOf('/');
        return idx >= 0 ? clean.slice(idx + 1) : clean;
    }

    _chargeExtractedBytes(budget, addBytes) {
        budget.bytes += addBytes;
        if (budget.bytes > this.MAX_TOTAL_EXTRACTED_BYTES) {
            throw new Error(`Extracted text exceeds ${this.MAX_TOTAL_EXTRACTED_BYTES} byte safety limit.`);
        }
    }

    _hasZipMagic(bytes) {
        return bytes.byteLength >= 4 &&
            bytes[0] === 0x50 &&
            bytes[1] === 0x4b &&
            bytes[2] === 0x03 &&
            bytes[3] === 0x04;
    }

    _normalizeArchivePath(rawName, label = 'OOXML') {
        const name = String(rawName || '');
        if (!name || name.includes('\0') || name.includes('\\') || name.startsWith('/')) {
            throw new Error(`Unsafe ${label} archive entry path: ${name}`);
        }
        const segments = name.split('/');
        const clean = [];
        for (const seg of segments) {
            if (!seg || seg === '.') continue;
            if (seg === '..') {
                throw new Error(`Path traversal rejected in ${label} archive: ${name}`);
            }
            clean.push(seg);
        }
        if (clean.length === 0) {
            throw new Error(`Empty ${label} archive entry path.`);
        }
        return clean.join('/');
    }

    _validateSafeXmlBytes(xmlBytes, entryName) {
        if (xmlBytes.byteLength >= 2 &&
            ((xmlBytes[0] === 0xff && xmlBytes[1] === 0xfe) ||
                (xmlBytes[0] === 0xfe && xmlBytes[1] === 0xff))) {
            throw new Error(`UTF-16 encoded XML in '${entryName}' is not supported.`);
        }
        const scanText = new TextDecoder('latin1').decode(xmlBytes).toLowerCase();
        if (scanText.includes('<!doctype') || scanText.includes('<!entity')) {
            throw new Error(`Disallowed <!DOCTYPE or <!ENTITY declaration in '${entryName}'.`);
        }
    }

    _parseZipArchive(arrayBuffer, label = 'OOXML') {
        const bytes = this._toUint8Array(arrayBuffer);
        if (!this._hasZipMagic(bytes)) {
            throw new Error(`Invalid ${label} archive (missing PK\\x03\\x04 ZIP header).`);
        }
        if (bytes.byteLength < 22) {
            throw new Error(`Invalid ${label} archive (file too small).`);
        }
        const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);

        const minOffset = Math.max(0, bytes.byteLength - 65557);
        let eocdOffset = -1;
        for (let i = bytes.byteLength - 22; i >= minOffset; i--) {
            if (view.getUint32(i, true) === 0x06054b50) {
                eocdOffset = i;
                break;
            }
        }
        if (eocdOffset < 0) {
            throw new Error(`Invalid ${label} archive (missing ZIP End of Central Directory).`);
        }

        const totalEntries = view.getUint16(eocdOffset + 10, true);
        const cdOffset = view.getUint32(eocdOffset + 16, true);
        if (totalEntries === 0xffff || cdOffset === 0xffffffff) {
            throw new Error(`Unsupported Zip64 directory in ${label} archive.`);
        }
        if (totalEntries > this.MAX_ARCHIVE_ENTRIES) {
            throw new Error(`${label} archive contains ${totalEntries} entries, exceeding ${this.MAX_ARCHIVE_ENTRIES} limit.`);
        }
        if (cdOffset + 46 > bytes.byteLength) {
            throw new Error(`Invalid ${label} archive (corrupt Central Directory offset).`);
        }

        const entries = new Map();
        const nameDecoder = new TextDecoder('utf-8', { fatal: true });
        let cursor = cdOffset;

        for (let idx = 0; idx < totalEntries; idx++) {
            if (idx >= this.MAX_ARCHIVE_ENTRIES) {
                throw new Error(`${label} archive exceeded ${this.MAX_ARCHIVE_ENTRIES} entry limit.`);
            }
            if (cursor + 46 > bytes.byteLength || view.getUint32(cursor, true) !== 0x02014b50) {
                throw new Error(`Corrupt Central Directory entry in ${label} archive.`);
            }
            const method = view.getUint16(cursor + 10, true);
            const compSize = view.getUint32(cursor + 20, true);
            const uncompSize = view.getUint32(cursor + 24, true);
            const nameLen = view.getUint16(cursor + 28, true);
            const extraLen = view.getUint16(cursor + 30, true);
            const commentLen = view.getUint16(cursor + 32, true);
            const localHeaderOffset = view.getUint32(cursor + 42, true);

            const nameStart = cursor + 46;
            const nameEnd = nameStart + nameLen;
            if (nameEnd > bytes.byteLength) {
                throw new Error(`Truncated entry name in ${label} archive.`);
            }
            const rawName = nameDecoder.decode(bytes.subarray(nameStart, nameEnd));
            const cleanName = this._normalizeArchivePath(rawName, label);
            if (!entries.has(cleanName)) {
                entries.set(cleanName, { name: cleanName, method, compSize, uncompSize, localHeaderOffset });
            }
            cursor = nameEnd + extraLen + commentLen;
        }

        return {
            label,
            bytes,
            view,
            entries,
            textDecoder: new TextDecoder('utf-8', { fatal: true }),
            totalZipRead: 0,
        };
    }

    async _readZipEntryBounded(zipCtx, entryName, maxBytes = this.MAX_OFFICE_XML_BYTES) {
        const cleanName = this._normalizeArchivePath(entryName, zipCtx.label);
        const entry = zipCtx.entries.get(cleanName);
        if (!entry) {
            throw new Error(`${zipCtx.label} archive does not contain ${cleanName}.`);
        }
        if (entry.uncompSize > maxBytes) {
            throw new Error(`${zipCtx.label} '${cleanName}' exceeds ${maxBytes} byte safety limit.`);
        }

        const { bytes, view } = zipCtx;
        const lh = entry.localHeaderOffset;
        if (lh + 30 > bytes.byteLength || view.getUint32(lh, true) !== 0x04034b50) {
            throw new Error(`Invalid ${zipCtx.label} local file header for '${cleanName}'.`);
        }
        const lhNameLen = view.getUint16(lh + 26, true);
        const lhExtraLen = view.getUint16(lh + 28, true);
        const dataStart = lh + 30 + lhNameLen + lhExtraLen;
        const dataEnd = dataStart + entry.compSize;
        if (dataEnd > bytes.byteLength) {
            throw new Error(`${zipCtx.label} entry '${cleanName}' data extends past end of archive.`);
        }

        const compressedPayload = bytes.subarray(dataStart, dataEnd);
        let xmlBytes;

        if (entry.method === 0) {
            if (compressedPayload.byteLength > maxBytes) {
                throw new Error(`${zipCtx.label} '${cleanName}' exceeds ${maxBytes} byte safety limit.`);
            }
            xmlBytes = compressedPayload;
        } else if (entry.method === 8) {
            if (typeof DecompressionStream === 'undefined') {
                throw new Error('DecompressionStream("deflate-raw") is unavailable in this runtime.');
            }
            const ds = new DecompressionStream('deflate-raw');
            const writer = ds.writable.getWriter();
            const writePromise = writer.write(compressedPayload).then(() => writer.close());
            const reader = ds.readable.getReader();
            const chunks = [];
            let totalRead = 0;

            try {
                while (true) {
                    const { value, done } = await reader.read();
                    if (done) break;
                    if (value && value.byteLength > 0) {
                        totalRead += value.byteLength;
                        if (totalRead > maxBytes || zipCtx.totalZipRead + totalRead > this.MAX_TOTAL_ZIP_XML_BYTES) {
                            await reader.cancel('OOXML decompression safety limit exceeded')
                                .catch(err => console.warn('[OryxLocalVault] cleanup warning:', err));
                            throw new Error(`${zipCtx.label} '${cleanName}' decompressed size exceeds safety limit.`);
                        }
                        chunks.push(value);
                    }
                }
                await writePromise;
            } catch (streamErr) {
                await writePromise.catch(err => console.warn('[OryxLocalVault] cleanup warning:', err));
                throw streamErr;
            }

            xmlBytes = new Uint8Array(totalRead);
            let writePos = 0;
            for (const c of chunks) {
                xmlBytes.set(c, writePos);
                writePos += c.byteLength;
            }
        } else {
            throw new Error(`Unsupported ${zipCtx.label} ZIP compression method: ${entry.method}`);
        }

        zipCtx.totalZipRead += xmlBytes.byteLength;
        if (zipCtx.totalZipRead > this.MAX_TOTAL_ZIP_XML_BYTES) {
            throw new Error(`${zipCtx.label} cumulative decompressed XML exceeds ${this.MAX_TOTAL_ZIP_XML_BYTES} byte limit.`);
        }

        this._validateSafeXmlBytes(xmlBytes, cleanName);
        return zipCtx.textDecoder.decode(xmlBytes);
    }

    _parseXmlDom(xmlText, entryName) {
        if (typeof DOMParser === 'undefined') {
            throw new Error(`DOMParser is unavailable for parsing '${entryName}'.`);
        }
        const doc = new DOMParser().parseFromString(xmlText, 'application/xml');
        if (!doc || !doc.documentElement) {
            throw new Error(`Empty XML document in '${entryName}'.`);
        }
        const rootLocal = (doc.documentElement.localName || doc.documentElement.tagName || '').split(':').pop();
        if (rootLocal === 'parsererror' || doc.getElementsByTagName('parsererror').length > 0) {
            throw new Error(`Malformed XML in '${entryName}'.`);
        }
        return doc;
    }

    _escapeMarkdownPipeCell(raw) {
        return String(raw || '').replace(/[\r\n]+/g, ' ').replace(/\s+/g, ' ').trim().replace(/\|/g, '\\|');
    }

    _formatTablePages(heading, rows, budget, pagesOut) {
        if (!Array.isArray(rows) || rows.length === 0) return;
        const maxCols = Math.min(
            this.MAX_TABLE_COLS,
            rows.reduce((acc, r) => Math.max(acc, r.length), 0)
        );
        if (maxCols === 0) return;

        const cleanHeading = this._collapseWhitespace(heading);
        const padRow = (row) => {
            const cells = [];
            for (let c = 0; c < maxCols; c++) {
                cells.push(this._escapeMarkdownPipeCell(c < row.length ? row[c] : ''));
            }
            return `| ${cells.join(' | ')} |`;
        };

        const headerLine = padRow(rows[0]);
        const sepLine = `| ${Array.from({ length: maxCols }, () => '---').join(' | ')} |`;
        const dataRows = rows.slice(1);

        if (dataRows.length === 0) {
            const text = `${cleanHeading}\n${headerLine}\n${sepLine}`;
            this._chargeExtractedBytes(budget, text.length);
            pagesOut.push(text);
            return;
        }

        for (let i = 0; i < dataRows.length; i += this.CSV_ROWS_PER_PAGE) {
            const slice = dataRows.slice(i, i + this.CSV_ROWS_PER_PAGE);
            const lines = [cleanHeading, headerLine, sepLine];
            for (const row of slice) {
                lines.push(padRow(row));
            }
            const pageText = lines.join('\n');
            this._chargeExtractedBytes(budget, pageText.length);
            pagesOut.push(pageText);
        }
    }

    /**
     * Parses RFC-4180 CSV or TSV bytes strictly as UTF-8 and formats Markdown pipe tables
     * with `# Table: <basename>` headers and bounded pagination.
     *
     * # Arguments
     * * `bytes` - Raw CSV/TSV `ArrayBuffer` or `Uint8Array`
     * * `delimiter` - `','` or `'\t'`
     * * `fileName` - Source filename for `# Table:` heading
     *
     * # Errors
     * Throws `Error` on NUL bytes, invalid UTF-8, or row/column/extracted-byte limits.
     */
    extractCsvOrTsvPages(bytes, delimiter = ',', fileName = 'table.csv') {
        const u8 = this._toUint8Array(bytes);
        if (u8.includes(0)) {
            throw new Error(`Invalid tabular file '${fileName}': NUL bytes are not permitted.`);
        }
        let text = new TextDecoder('utf-8', { fatal: true }).decode(u8);
        if (text.startsWith('\uFEFF')) {
            text = text.slice(1);
        }

        const budget = { bytes: 0 };
        const rows = [];
        let currentRow = [];
        let field = '';
        let inQuotes = false;

        const pushField = () => {
            if (currentRow.length >= this.MAX_TABLE_COLS) {
                throw new Error(`Tabular column count exceeds ${this.MAX_TABLE_COLS} limit.`);
            }
            this._chargeExtractedBytes(budget, field.length);
            currentRow.push(field);
            field = '';
        };

        const pushRow = () => {
            if (rows.length >= this.MAX_TABLE_ROWS_PER_SHEET) {
                throw new Error(`Tabular row count exceeds ${this.MAX_TABLE_ROWS_PER_SHEET} limit.`);
            }
            if (currentRow.some(cell => cell.trim().length > 0)) {
                rows.push(currentRow);
            }
            currentRow = [];
        };

        for (let i = 0; i < text.length; i++) {
            const ch = text[i];
            if (inQuotes) {
                if (ch === '"') {
                    if (i + 1 < text.length && text[i + 1] === '"') {
                        field += '"';
                        i++;
                    } else {
                        inQuotes = false;
                    }
                } else {
                    field += ch;
                }
            } else if (ch === '"' && field.length === 0) {
                inQuotes = true;
            } else if (ch === delimiter) {
                pushField();
            } else if (ch === '\r') {
                if (i + 1 < text.length && text[i + 1] === '\n') {
                    i++;
                }
                pushField();
                pushRow();
            } else if (ch === '\n') {
                pushField();
                pushRow();
            } else {
                field += ch;
            }
        }
        if (field.length > 0 || currentRow.length > 0) {
            pushField();
            pushRow();
        }

        if (rows.length === 0) {
            throw new Error(`Tabular file '${fileName}' contains no non-empty rows.`);
        }

        const pageTexts = [];
        const baseName = this._basenameOnly(fileName);
        this._formatTablePages(`# Table: ${baseName}`, rows, budget, pageTexts);
        return pageTexts.map((pageText, idx) => ({ page_number: idx + 1, text: pageText }));
    }

    _parseExcelColIndex(cellRef) {
        const refStr = String(cellRef || '').trim().toUpperCase();
        if (!refStr) return null;
        let idx = 0;
        let letterCount = 0;
        for (let i = 0; i < refStr.length; i++) {
            const code = refStr.charCodeAt(i);
            if (code >= 65 && code <= 90) {
                letterCount++;
                idx = idx * 26 + (code - 64);
                if (idx > 16384) return null;
            } else {
                break;
            }
        }
        return letterCount > 0 ? idx - 1 : null;
    }

    _extractNodeTextSkippingRph(node) {
        const parts = [];
        const walk = (el, inRph) => {
            for (let i = 0; i < el.childNodes.length; i++) {
                const child = el.childNodes[i];
                if (child.nodeType === 3 || child.nodeType === 4) {
                    if (!inRph && child.nodeValue) {
                        parts.push(child.nodeValue);
                    }
                } else if (child.nodeType === 1) {
                    const local = (child.localName || child.tagName || '').split(':').pop();
                    walk(child, inRph || local === 'rPh');
                }
            }
        };
        walk(node, false);
        return parts.join('');
    }

    _parseOoxmlRelationships(relsXml, baseDir, label = 'OOXML') {
        const doc = this._parseXmlDom(relsXml, `${baseDir}/_rels`);
        const relEls = doc.getElementsByTagName('*');
        const map = new Map();
        for (let i = 0; i < relEls.length; i++) {
            const el = relEls[i];
            const local = (el.localName || el.tagName || '').split(':').pop();
            if (local !== 'Relationship') continue;
            const targetMode = (el.getAttribute('TargetMode') || '').trim().toLowerCase();
            if (targetMode === 'external') continue;
            const id = el.getAttribute('Id') || '';
            const target = el.getAttribute('Target') || '';
            const relType = el.getAttribute('Type') || '';
            if (!id || !target) continue;
            map.set(id, { target, relType });
        }
        return map;
    }

    _resolveOoxmlTarget(baseDir, rawTarget, label = 'OOXML') {
        const target = String(rawTarget || '');
        if (!target || target.includes('\0') || target.includes('\\') || target.includes('..')) {
            throw new Error(`Unsafe ${label} relationship target: ${target}`);
        }
        const candidate = target.startsWith('/')
            ? target.slice(1)
            : (baseDir ? `${baseDir}/${target}` : target);
        return this._normalizeArchivePath(candidate, label);
    }

    /**
     * Extracts named worksheets from an `.xlsx` OOXML archive purely in browser memory
     * using hardened ZIP/XML limits, deduplicated relationships, sparse column indexing,
     * phonetic-run filtering, and running extracted-byte accounting.
     *
     * # Arguments
     * * `arrayBuffer` - Raw `.xlsx` bytes
     *
     * # Errors
     * Throws `Error` on malformed ZIP/XML, DTD/UTF-16 bombs, limit exceedance, or empty workbook.
     */
    async extractXlsxPages(arrayBuffer) {
        const zipCtx = this._parseZipArchive(arrayBuffer, 'XLSX');
        const sharedStrings = [];
        if (zipCtx.entries.has('xl/sharedStrings.xml')) {
            const sstXml = await this._readZipEntryBounded(zipCtx, 'xl/sharedStrings.xml');
            const sstDoc = this._parseXmlDom(sstXml, 'xl/sharedStrings.xml');
            const els = sstDoc.getElementsByTagName('*');
            for (let i = 0; i < els.length; i++) {
                const el = els[i];
                const local = (el.localName || el.tagName || '').split(':').pop();
                if (local === 'si') {
                    sharedStrings.push(this._extractNodeTextSkippingRph(el));
                }
            }
        }

        const relMap = zipCtx.entries.has('xl/_rels/workbook.xml.rels')
            ? this._parseOoxmlRelationships(
                await this._readZipEntryBounded(zipCtx, 'xl/_rels/workbook.xml.rels'),
                'xl',
                'XLSX'
            )
            : new Map();

        const sheetSpecs = [];
        const seenSheetPaths = new Set();

        if (zipCtx.entries.has('xl/workbook.xml')) {
            const wbXml = await this._readZipEntryBounded(zipCtx, 'xl/workbook.xml');
            const wbDoc = this._parseXmlDom(wbXml, 'xl/workbook.xml');
            const els = wbDoc.getElementsByTagName('*');
            for (let i = 0; i < els.length; i++) {
                const el = els[i];
                const local = (el.localName || el.tagName || '').split(':').pop();
                if (local !== 'sheet') continue;
                const name = this._collapseWhitespace(el.getAttribute('name') || `Sheet ${sheetSpecs.length + 1}`);
                const rid = el.getAttribute('r:id') ||
                    el.getAttributeNS('http://schemas.openxmlformats.org/officeDocument/2006/relationships', 'id') ||
                    '';
                const rel = relMap.get(rid);
                if (!rel) continue;
                const resolved = this._resolveOoxmlTarget('xl', rel.target, 'XLSX');
                if (!resolved.startsWith('xl/') || !zipCtx.entries.has(resolved)) continue;
                if (seenSheetPaths.has(resolved)) continue;
                seenSheetPaths.add(resolved);
                sheetSpecs.push({ name, path: resolved });
                if (sheetSpecs.length >= this.MAX_XLSX_SHEETS) break;
            }
        }

        if (sheetSpecs.length === 0) {
            const fallbackPaths = Array.from(zipCtx.entries.keys())
                .filter(name => /^xl\/worksheets\/sheet\d+\.xml$/i.test(name))
                .sort((a, b) => {
                    const na = Number((a.match(/sheet(\d+)\.xml/i) || [0, 0])[1]);
                    const nb = Number((b.match(/sheet(\d+)\.xml/i) || [0, 0])[1]);
                    return na - nb;
                });
            for (const p of fallbackPaths.slice(0, this.MAX_XLSX_SHEETS)) {
                sheetSpecs.push({ name: `Sheet ${sheetSpecs.length + 1}`, path: p });
            }
        }

        const budget = { bytes: 0 };
        const rawPageTexts = [];

        for (const spec of sheetSpecs) {
            const sheetXml = await this._readZipEntryBounded(zipCtx, spec.path);
            const sheetDoc = this._parseXmlDom(sheetXml, spec.path);
            const rowEls = sheetDoc.getElementsByTagName('*');
            const rows = [];

            for (let i = 0; i < rowEls.length; i++) {
                const rowEl = rowEls[i];
                const rowLocal = (rowEl.localName || rowEl.tagName || '').split(':').pop();
                if (rowLocal !== 'row') continue;
                if (rows.length >= this.MAX_TABLE_ROWS_PER_SHEET) {
                    throw new Error(`XLSX sheet '${spec.name}' exceeds ${this.MAX_TABLE_ROWS_PER_SHEET} row limit.`);
                }

                const rowCells = [];
                let nextCol = 0;
                for (let j = 0; j < rowEl.childNodes.length; j++) {
                    const cEl = rowEl.childNodes[j];
                    if (cEl.nodeType !== 1) continue;
                    const cLocal = (cEl.localName || cEl.tagName || '').split(':').pop();
                    if (cLocal !== 'c') continue;

                    const rAttr = cEl.getAttribute('r');
                    let colIdx;
                    if (rAttr !== null && rAttr !== '') {
                        colIdx = this._parseExcelColIndex(rAttr);
                        if (colIdx === null) {
                            throw new Error(`Invalid XLSX cell coordinate '${rAttr}' in '${spec.name}'.`);
                        }
                    } else {
                        colIdx = nextCol;
                    }
                    nextCol = colIdx + 1;
                    if (colIdx >= this.MAX_TABLE_COLS) {
                        continue;
                    }

                    const cType = (cEl.getAttribute('t') || 'n').trim();
                    let rawVal = '';
                    let hasVal = false;
                    let inlineText = '';

                    for (let k = 0; k < cEl.childNodes.length; k++) {
                        const child = cEl.childNodes[k];
                        if (child.nodeType !== 1) continue;
                        const childLocal = (child.localName || child.tagName || '').split(':').pop();
                        if (childLocal === 'v' && cType !== 'inlineStr') {
                            rawVal = child.textContent || '';
                            hasVal = true;
                        } else if (childLocal === 'is' && cType === 'inlineStr') {
                            inlineText += this._extractNodeTextSkippingRph(child);
                        }
                    }

                    let cellVal = '';
                    if (cType === 'inlineStr') {
                        cellVal = inlineText;
                    } else if (cType === 's') {
                        if (hasVal) {
                            const sIdx = Number.parseInt(rawVal.trim(), 10);
                            if (Number.isFinite(sIdx) && sIdx >= 0 && sIdx < sharedStrings.length) {
                                cellVal = sharedStrings[sIdx];
                            }
                        }
                    } else if (cType === 'b') {
                        if (hasVal) {
                            const trimmed = rawVal.trim();
                            if (trimmed === '1' || trimmed.toLowerCase() === 'true') cellVal = 'TRUE';
                            else if (trimmed === '0' || trimmed.toLowerCase() === 'false') cellVal = 'FALSE';
                        }
                    } else if (hasVal) {
                        cellVal = rawVal;
                    }

                    this._chargeExtractedBytes(budget, cellVal.length);
                    while (rowCells.length <= colIdx) {
                        rowCells.push('');
                    }
                    rowCells[colIdx] = cellVal;
                }

                if (rowCells.some(cell => cell.trim().length > 0)) {
                    rows.push(rowCells);
                }
            }

            if (rows.length > 0) {
                this._formatTablePages(`# Sheet: ${spec.name}`, rows, budget, rawPageTexts);
            }
        }

        if (rawPageTexts.length === 0) {
            throw new Error('XLSX workbook contains no non-empty worksheets.');
        }

        return rawPageTexts.map((text, idx) => ({ page_number: idx + 1, text }));
    }

    _resolvePptxNotesTarget(rawTarget, relType) {
        const typeLower = String(relType || '').toLowerCase();
        const target = String(rawTarget || '');
        if (!target || target.includes('\0') || target.includes('\\')) return null;

        let resolved;
        if (target.startsWith('../notesSlides/')) {
            resolved = `ppt/${target.slice(3)}`;
        } else if (target.startsWith('/ppt/notesSlides/')) {
            resolved = target.slice(1);
        } else if (target.startsWith('notesSlides/')) {
            resolved = `ppt/${target}`;
        } else {
            return null;
        }

        if (typeLower && !typeLower.endsWith('notesslide')) {
            return null;
        }
        const normalized = this._normalizeArchivePath(resolved, 'PPTX notes');
        if (!normalized.startsWith('ppt/notesSlides/')) {
            return null;
        }
        return normalized;
    }

    _extractPptxTextFromParagraphs(containerEl, skipTables = true) {
        const paragraphs = [];
        const walkForParagraphs = (el) => {
            if (!el || el.nodeType !== 1) return;
            const local = (el.localName || el.tagName || '').split(':').pop();
            if (skipTables && local === 'tbl') {
                return;
            }
            if (local === 'p') {
                const runs = [];
                const pEls = el.getElementsByTagName('*');
                for (let j = 0; j < pEls.length; j++) {
                    const sub = pEls[j];
                    const subLocal = (sub.localName || sub.tagName || '').split(':').pop();
                    if (subLocal === 't') {
                        runs.push(sub.textContent || '');
                    } else if (subLocal === 'br') {
                        runs.push('\n');
                    }
                }
                const joined = this._collapseWhitespace(runs.join(''));
                if (joined) paragraphs.push(joined);
                return;
            }
            for (let i = 0; i < el.childNodes.length; i++) {
                walkForParagraphs(el.childNodes[i]);
            }
        };
        walkForParagraphs(containerEl);
        return paragraphs;
    }

    /**
     * Extracts numerically sorted slides (`slide1`, `slide2`, ..., `slide10`), titles,
     * `<a:tbl>` tables, and matching `notesSlides/` speaker notes from a `.pptx` archive.
     *
     * # Arguments
     * * `arrayBuffer` - Raw `.pptx` bytes
     *
     * # Errors
     * Throws `Error` on malformed ZIP/XML, DTD/UTF-16 bombs, or empty deck.
     */
    async extractPptxPages(arrayBuffer) {
        const zipCtx = this._parseZipArchive(arrayBuffer, 'PPTX');
        const slideEntries = Array.from(zipCtx.entries.keys())
            .map(name => {
                const m = name.match(/^ppt\/slides\/slide(\d+)\.xml$/i);
                return m ? { num: Number.parseInt(m[1], 10), path: name } : null;
            })
            .filter(Boolean)
            .sort((a, b) => a.num - b.num)
            .slice(0, this.MAX_PPTX_SLIDES);

        if (slideEntries.length === 0) {
            throw new Error('PPTX archive contains no slides.');
        }

        const budget = { bytes: 0 };
        const pages = [];

        for (const slide of slideEntries) {
            const slideXml = await this._readZipEntryBounded(zipCtx, slide.path);
            const slideDoc = this._parseXmlDom(slideXml, slide.path);

            let slideTitle = '';
            const bodyLines = [];
            const allEls = slideDoc.getElementsByTagName('*');

            for (let i = 0; i < allEls.length; i++) {
                const el = allEls[i];
                const local = (el.localName || el.tagName || '').split(':').pop();
                if (local === 'sp') {
                    let isTitle = false;
                    const phEls = el.getElementsByTagName('*');
                    for (let j = 0; j < phEls.length; j++) {
                        const ph = phEls[j];
                        const phLocal = (ph.localName || ph.tagName || '').split(':').pop();
                        if (phLocal === 'ph') {
                            const phType = (ph.getAttribute('type') || '').trim();
                            if (phType === 'title' || phType === 'ctrTitle') {
                                isTitle = true;
                            }
                        }
                    }
                    const spParas = this._extractPptxTextFromParagraphs(el, true);
                    if (isTitle && !slideTitle && spParas.length > 0) {
                        slideTitle = spParas[0];
                        this._chargeExtractedBytes(budget, slideTitle.length);
                        for (const extra of spParas.slice(1)) {
                            this._chargeExtractedBytes(budget, extra.length);
                            bodyLines.push(extra);
                        }
                    } else {
                        for (const para of spParas) {
                            this._chargeExtractedBytes(budget, para.length);
                            bodyLines.push(para);
                        }
                    }
                } else if (local === 'tbl') {
                    const tblRows = [];
                    for (let r = 0; r < el.childNodes.length; r++) {
                        const trEl = el.childNodes[r];
                        if (trEl.nodeType !== 1) continue;
                        if ((trEl.localName || trEl.tagName || '').split(':').pop() !== 'tr') continue;
                        if (tblRows.length >= this.MAX_TABLE_ROWS_PER_SHEET) {
                            throw new Error(`PPTX slide ${slide.num} table exceeds ${this.MAX_TABLE_ROWS_PER_SHEET} row limit.`);
                        }
                        const rowCells = [];
                        for (let c = 0; c < trEl.childNodes.length; c++) {
                            const tcEl = trEl.childNodes[c];
                            if (tcEl.nodeType !== 1) continue;
                            if ((tcEl.localName || tcEl.tagName || '').split(':').pop() !== 'tc') continue;
                            if (rowCells.length >= this.MAX_TABLE_COLS) break;
                            const tcParas = this._extractPptxTextFromParagraphs(tcEl, false);
                            rowCells.push(this._escapeMarkdownPipeCell(tcParas.join(' ')));
                        }
                        if (rowCells.length > 0) {
                            tblRows.push(rowCells);
                        }
                    }
                    if (tblRows.length > 0) {
                        const cols = tblRows.reduce((m, r) => Math.max(m, r.length), 0);
                        const formatRow = (r) => {
                            const padded = [];
                            for (let k = 0; k < cols; k++) {
                                padded.push(k < r.length ? r[k] : '');
                            }
                            return `| ${padded.join(' | ')} |`;
                        };
                        const headerLine = formatRow(tblRows[0]);
                        const sepLine = `| ${Array.from({ length: cols }, () => '---').join(' | ')} |`;
                        this._chargeExtractedBytes(budget, headerLine.length + sepLine.length);
                        bodyLines.push(headerLine);
                        bodyLines.push(sepLine);
                        for (const dataRow of tblRows.slice(1)) {
                            const rowLine = formatRow(dataRow);
                            this._chargeExtractedBytes(budget, rowLine.length);
                            bodyLines.push(rowLine);
                        }
                    }
                }
            }

            // Speaker notes via matching slide rels (restricted strictly to ppt/notesSlides/)
            const relsPath = `ppt/slides/_rels/slide${slide.num}.xml.rels`;
            const noteParas = [];
            if (zipCtx.entries.has(relsPath)) {
                const relsXml = await this._readZipEntryBounded(zipCtx, relsPath);
                const relMap = this._parseOoxmlRelationships(relsXml, 'ppt/slides', 'PPTX');
                for (const rel of relMap.values()) {
                    const notesPath = this._resolvePptxNotesTarget(rel.target, rel.relType);
                    if (notesPath && zipCtx.entries.has(notesPath)) {
                        const notesXml = await this._readZipEntryBounded(zipCtx, notesPath);
                        const notesDoc = this._parseXmlDom(notesXml, notesPath);
                        const extracted = this._extractPptxTextFromParagraphs(notesDoc.documentElement, false);
                        for (const np of extracted) {
                            this._chargeExtractedBytes(budget, np.length);
                            noteParas.push(np);
                        }
                        break;
                    }
                }
            }

            if (slideTitle || bodyLines.length > 0 || noteParas.length > 0) {
                const heading = slideTitle
                    ? `# Slide ${slide.num}: ${this._collapseWhitespace(slideTitle)}`
                    : `# Slide ${slide.num}`;
                const parts = [heading, ...bodyLines];
                if (noteParas.length > 0) {
                    parts.push(`Notes: ${noteParas.join(' ')}`);
                }
                const pageText = parts.join('\n');
                pages.push({ page_number: slide.num, text: pageText });
            }
        }

        if (pages.length === 0) {
            throw new Error('PPTX archive contains no non-empty slides.');
        }
        return pages;
    }

    /**
     * Extracts text from a `.docx` ZIP archive purely in browser memory using hardened
     * EOCD + Central Directory parsing and streaming `DecompressionStream('deflate-raw')`
     * with entry-count, traversal, XML bomb (`MAX_OFFICE_XML_BYTES`), and extracted-byte caps.
     *
     * # Arguments
     * * `arrayBuffer` - Raw `.docx` bytes
     *
     * # Errors
     * Throws `Error` on malformed ZIP, DTD/UTF-16 bombs, unsupported compression, or limit exceed.
     */
    async extractDocxPages(arrayBuffer) {
        const zipCtx = this._parseZipArchive(arrayBuffer, 'DOCX');
        const xmlText = await this._readZipEntryBounded(zipCtx, 'word/document.xml', this.MAX_DOCX_XML_BYTES);
        const paragraphs = this._extractDocxParagraphsFromXml(xmlText);
        if (paragraphs.length === 0) {
            return [{ page_number: 1, text: '' }];
        }

        // Partition paragraphs into ~450-word logical pages while enforcing MAX_TOTAL_EXTRACTED_BYTES
        const budget = { bytes: 0 };
        const pages = [];
        let pageBuf = [];
        let wordAcc = 0;
        let pageNum = 1;
        for (const para of paragraphs) {
            this._chargeExtractedBytes(budget, para.length);
            const pWords = para.split(/\s+/).filter(Boolean).length;
            if (wordAcc > 0 && wordAcc + pWords > 450) {
                pages.push({ page_number: pageNum++, text: pageBuf.join('\n') });
                pageBuf = [];
                wordAcc = 0;
            }
            pageBuf.push(para);
            wordAcc += pWords;
        }
        if (pageBuf.length > 0) {
            pages.push({ page_number: pageNum, text: pageBuf.join('\n') });
        }
        return pages;
    }

    /**
     * Extracts clean paragraph text from `word/document.xml` using shared `_parseXmlDom`
     * when `DOMParser` is available, omitting `<w:del>` / `<w:delText>` tracked deletions,
     * and falling back to bounded tag parsing only in runtimes lacking `DOMParser`.
     */
    _extractDocxParagraphsFromXml(xmlText) {
        const paragraphs = [];
        if (typeof DOMParser !== 'undefined') {
            const doc = this._parseXmlDom(xmlText, 'word/document.xml');
            let currentPara = [];
            const flush = () => {
                const joined = currentPara.join('').replace(/\s+/g, ' ').trim();
                if (joined) paragraphs.push(joined);
                currentPara = [];
            };

            const walk = (el, inDel) => {
                if (!el || el.nodeType !== 1) return;
                const local = (el.localName || el.tagName || '').split(':').pop();
                const nextInDel = inDel || local === 'del' || local === 'delText';
                if (local === 'p') {
                    flush();
                } else if (local === 't' && !nextInDel) {
                    currentPara.push(el.textContent || '');
                    return;
                } else if (local === 'tab' && !nextInDel) {
                    currentPara.push(' ');
                    return;
                } else if ((local === 'br' || local === 'cr') && !nextInDel) {
                    currentPara.push('\n');
                    return;
                }
                for (let i = 0; i < el.childNodes.length; i++) {
                    walk(el.childNodes[i], nextInDel);
                }
                if (local === 'p') {
                    flush();
                }
            };

            walk(doc.documentElement, false);
            flush();
            return paragraphs;
        }

        // Fallback extraction used strictly when runtime lacks DOMParser
        const decodeEntities = (s) => s
            .replace(/&lt;/g, '<')
            .replace(/&gt;/g, '>')
            .replace(/&quot;/g, '"')
            .replace(/&apos;/g, "'")
            .replace(/&amp;/g, '&');

        const withoutDel = String(xmlText || '').replace(/<w:del\b[\s\S]*?<\/w:del>/g, '');
        const pMatches = withoutDel.match(/<w:p\b[\s\S]*?<\/w:p>/g) || [withoutDel];
        for (const pBlock of pMatches) {
            const runs = [];
            const tRegex = /<w:t\b[^>]*>([\s\S]*?)<\/w:t>/g;
            let m;
            while ((m = tRegex.exec(pBlock)) !== null) {
                runs.push(decodeEntities(m[1]));
            }
            const joined = runs.join('').replace(/\s+/g, ' ').trim();
            if (joined) paragraphs.push(joined);
        }
        return paragraphs;
    }

    /**
     * Extracts page-by-page text from a PDF using optional `_pdfExtractor` test hook
     * or lazy-loaded self-hosted `pdf.js` (`./vendor/pdfjs/pdf.min.mjs`).
     *
     * # Arguments
     * * `arrayBuffer` - Raw `.pdf` bytes
     */
    async extractPdfPages(arrayBuffer, fileName = 'document.pdf') {
        if (typeof this._pdfExtractor === 'function') {
            const custom = await this._pdfExtractor(arrayBuffer, fileName);
            if (!Array.isArray(custom)) return [];
            return custom.map((entry, idx) => (
                typeof entry === 'string'
                    ? { page_number: idx + 1, text: entry }
                    : { page_number: Number(entry.page_number || idx + 1), text: String(entry.text || '') }
            ));
        }

        const pdfjs = await import('./vendor/pdfjs/pdf.min.mjs');
        if (pdfjs.GlobalWorkerOptions) {
            pdfjs.GlobalWorkerOptions.workerSrc = './vendor/pdfjs/pdf.worker.min.mjs';
        }
        const loadingTask = pdfjs.getDocument({
            data: new Uint8Array(arrayBuffer),
            isEvalSupported: false,
            useSystemFonts: true,
        });
        let doc = null;
        const pages = [];
        try {
            doc = await loadingTask.promise;
            let totalChars = 0;
            for (let pageNum = 1; pageNum <= doc.numPages; pageNum++) {
                const page = await doc.getPage(pageNum);
                const textContent = await page.getTextContent();
                let lastY = null;
                let lineParts = [];
                const lines = [];
                for (const item of (textContent.items || [])) {
                    if (!item || typeof item.str !== 'string') continue;
                    const str = item.str;
                    const y = Array.isArray(item.transform) ? item.transform[5] : 0;
                    if (lastY !== null && Math.abs(y - lastY) > 4) {
                        if (lineParts.length > 0) {
                            lines.push(lineParts.join(' '));
                            lineParts = [];
                        }
                    }
                    lineParts.push(str);
                    lastY = y;
                }
                if (lineParts.length > 0) {
                    lines.push(lineParts.join(' '));
                }
                const text = lines.join('\n').trim();
                totalChars += text.length;
                if (totalChars > this.MAX_PDF_EXTRACTED_CHARS) {
                    throw new Error(`PDF extracted text exceeds ${this.MAX_PDF_EXTRACTED_CHARS} character safety limit.`);
                }
                pages.push({ page_number: pageNum, text });
            }
        } finally {
            if (doc && typeof doc.destroy === 'function') {
                await doc.destroy().catch(err => console.warn('[OryxLocalVault] cleanup warning:', err));
            }
            if (loadingTask && typeof loadingTask.destroy === 'function') {
                await loadingTask.destroy().catch(err => console.warn('[OryxLocalVault] cleanup warning:', err));
            }
        }
        return pages;
    }

    /**
     * Truncates a string safely to at most `maxBytes` UTF-8 bytes without splitting code points.
     */
    _truncateUtf8Bytes(text, maxBytes) {
        const str = String(text || '');
        const enc = new TextEncoder();
        const encoded = enc.encode(str);
        if (encoded.byteLength <= maxBytes) {
            return str;
        }
        let sliceEnd = maxBytes;
        // Walk back past UTF-8 continuation bytes (10xxxxxx)
        while (sliceEnd > 0 && (encoded[sliceEnd] & 0xc0) === 0x80) {
            sliceEnd--;
        }
        return new TextDecoder('utf-8').decode(encoded.subarray(0, sliceEnd)).trim();
    }

    /**
     * Splits extracted pages into overlapping word chunks capped at `MAX_CHUNK_BYTES`.
     */
    /**
     * Infers source provenance (`source_reliability` and `verification_status`) for a chunk.
     *
     * # Arguments
     * * `sourceFile` - Source file name
     * * `content` - Chunk content text
     */
    _inferSourceProvenance(sourceFile, content) {
        const fileLower = String(sourceFile || '').toLowerCase();
        const contentLower = String(content || '').toLowerCase();
        const fileTokens = fileLower.split(/[^a-z0-9-]+/).filter(Boolean);

        const primaryHints = ['act', 'statute', 'code', 'contract', 'agreement', 'msa', 'nda', 'policy', 'audited', '10-k', '10-q', 'filing', 'spec', 'rfc', 'textbook', 'syllabus', 'executed', 'signed', 'judgment', 'order'];
        const secondaryHints = ['memo', 'draft', 'note', 'temp', 'summary', 'commentary', 'presentation', 'slide'];
        const unverifiedHints = ['external', 'third_party', 'web', 'unknown', 'scrape'];

        const hasPending = /\b(unverified|draft|pending|tbd)\b/i.test(contentLower) || fileTokens.includes('draft') || fileTokens.includes('temp') || fileTokens.includes('unverified');

        let source_reliability = 'unverified';
        let verification_status = 'unverified';

        const matchesAny = (hints) => hints.some(h => {
            const re = new RegExp('\\b' + h.replace(/[.*+?^${}()|[\]\\]/g, '\\$&') + '\\b', 'i');
            return re.test(contentLower) || fileTokens.includes(h);
        });

        if (matchesAny(primaryHints)) {
            source_reliability = hasPending ? 'secondary' : 'primary';
            verification_status = hasPending ? 'pending_verification' : 'verified';
        } else if (matchesAny(secondaryHints)) {
            source_reliability = 'secondary';
            verification_status = hasPending ? 'pending_verification' : 'unverified';
        } else if (matchesAny(unverifiedHints)) {
            source_reliability = 'unverified';
            verification_status = 'unverified';
        } else {
            source_reliability = 'unverified';
            verification_status = 'unverified';
        }

        return { source_reliability, verification_status };
    }

    /**
     * Splits text into sentences without breaking on decimals or common abbreviations.
     */
    _splitSentencesSafe(text) {
        const str = String(text || '').trim();
        if (!str) return [];
        const sentinel = '\uE000';
        const protectedText = str
            .replace(/\b(Sec|Art|No|v|vs|Rs|Dr|Mr|Mrs|Ms|Inc|Ltd|Corp|Co|Vol|Ch|p|pp|e\.g|i\.e|et al|etc|U\.S|U\.K)\./gi, `$1${sentinel}`)
            .replace(/(\d+)\.(\d+)/g, `$1${sentinel}$2`);

        const rawSegments = protectedText.split(/(?<=[.?!])\s+/);
        return rawSegments.map(seg =>
            seg.split(sentinel).join('.').trim()
        ).filter(Boolean);
    }

    /**
     * Splits extracted pages into boundary-aware sentence/paragraph/table chunks with sentence-aligned overlap and heading extraction.
     */
    _chunkPages(sourceFile, fileExtension, pages) {
        const chunks = [];
        let globalChunkIdx = 0;

        for (const page of (pages || [])) {
            const pageNum = Number(page.page_number || 1);
            const rawText = String(page.text || '');
            if (!rawText.trim()) continue;

            const lines = rawText.split(/\r?\n/);
            let activeSectionTitle = null;
            let currentSentences = [];
            let currentWordCount = 0;

            const flushChunk = () => {
                if (currentSentences.length === 0) return;
                const chunkText = currentSentences.join(' ');
                const trimmed = chunkText.replace(/\s+/g, ' ').trim();
                if (trimmed.length === 0) return;

                if (/^page\s+\d+(\s+of\s+\d+)?$/i.test(trimmed) || (trimmed.split(/\s+/).length < 4 && chunks.length > 0 && trimmed.length < 15)) {
                    currentSentences = [];
                    currentWordCount = 0;
                    return;
                }

                const bounded = this._truncateUtf8Bytes(trimmed, this.MAX_CHUNK_BYTES);
                if (bounded) {
                    const provenance = this._inferSourceProvenance(sourceFile, bounded);
                    const chunkObj = {
                        source_file: sourceFile,
                        file_extension: fileExtension,
                        page_number: pageNum,
                        chunk_index: globalChunkIdx++,
                        content: bounded,
                        source_reliability: provenance.source_reliability,
                        verification_status: provenance.verification_status,
                    };
                    if (activeSectionTitle) {
                        chunkObj.section_title = activeSectionTitle;
                    }
                    chunks.push(chunkObj);
                }

                const overlapSentences = [];
                let overlapWords = 0;
                for (let i = currentSentences.length - 1; i >= 0; i--) {
                    const s = currentSentences[i];
                    const sWords = s.split(/\s+/).filter(Boolean).length;
                    if (overlapWords + sWords > this.CHUNK_OVERLAP && overlapSentences.length > 0) {
                        break;
                    }
                    overlapSentences.unshift(s);
                    overlapWords += sWords;
                }
                currentSentences = overlapSentences;
                currentWordCount = overlapWords;
            };

            for (let line of lines) {
                const lineTrim = line.trim();
                if (!lineTrim) continue;

                if (lineTrim.length < 90 && !lineTrim.endsWith('.')) {
                    if (/^(#+\s+|section\s+|article\s+|chapter\s+|\d+(\.\d+)*\s+[a-zA-Z])/i.test(lineTrim) ||
                        (lineTrim === lineTrim.toUpperCase() && lineTrim.length >= 4) ||
                        /^[A-Z][a-zA-Z0-9\s,\-_]{3,80}$/.test(lineTrim)) {
                        activeSectionTitle = lineTrim.replace(/^#+\s*/, '');
                        currentSentences.push(lineTrim);
                        currentWordCount += lineTrim.split(/\s+/).filter(Boolean).length;
                        if (currentWordCount >= this.CHUNK_WORDS) {
                            flushChunk();
                        }
                        continue;
                    }
                }

                if (lineTrim.includes('|') || lineTrim.includes('\t')) {
                    currentSentences.push(lineTrim);
                    currentWordCount += lineTrim.split(/\s+/).filter(Boolean).length;
                    if (currentWordCount >= this.CHUNK_WORDS) {
                        flushChunk();
                    }
                    continue;
                }

                const rawParts = this._splitSentencesSafe(lineTrim);
                for (const part of rawParts) {
                    const partTrim = part.trim();
                    if (!partTrim) continue;
                    const pWords = partTrim.split(/\s+/).filter(Boolean).length;
                    currentSentences.push(partTrim);
                    currentWordCount += pWords;

                    if (currentWordCount >= this.CHUNK_WORDS) {
                        flushChunk();
                    }
                }
            }
            flushChunk();
        }
        return chunks;
    }

    /**
     * Tokenizes text into normalized lowercase search terms.
     */
    _tokenize(text) {
        return String(text || '')
            .toLowerCase()
            .replace(/[^a-z0-9_]+/g, ' ')
            .split(/\s+/)
            .filter(t => t.length >= 2);
    }

    /**
     * Normalizes a token by stripping trailing 's' on words >= 5 chars except 'ss'/'us'/'is'.
     */
    _normalizeToken(tok) {
        const s = String(tok || '').toLowerCase();
        if (s.length >= 5 && s.endsWith('s') && !s.endsWith('ss') && !s.endsWith('us') && !s.endsWith('is')) {
            return s.slice(0, -1);
        }
        return s;
    }

    /**
     * Expands query tokens with lightweight financial synonyms.
     */
    _expandQueryTokens(tokens) {
        const expanded = new Set();
        for (const t of tokens) {
            const norm = this._normalizeToken(t);
            expanded.add(norm);
            if (norm === 'revenue' || norm === 'revenues' || norm === 'sale' || norm === 'sales') {
                expanded.add('revenue');
                expanded.add('revenues');
                expanded.add('sales');
                expanded.add('income');
                expanded.add('arr');
                expanded.add('mrr');
            } else if (norm === 'profit' || norm === 'profits' || norm === 'earnings' || norm === 'margin') {
                expanded.add('profit');
                expanded.add('profits');
                expanded.add('margin');
                expanded.add('ebitda');
                expanded.add('earnings');
            }
        }
        return Array.from(expanded);
    }

    /**
     * Runs BM25 (k1=1.5, b=0.75) + phrase & filename boost across indexed chunks.
     *
     * # Arguments
     * * `params.query` - Search query string
     * * `params.top_k` - Maximum chunks to return (clamped to `1..=10`)
     * * `params.file_extensions` - Optional array of allowed extensions
     * * `params.source_files` - Optional array of allowed `source_file` names
     *
     * # Returns
     * `{ status: 'ok', query, chunks, indexed_files, latency_ms, source_tier, folder_name }`
     */
    async retrieve({ query, top_k = 5, file_extensions, source_files } = {}) {
        const t0 = typeof performance !== 'undefined' && typeof performance.now === 'function'
            ? performance.now()
            : Date.now();

        const queryStr = String(query || '').trim();
        if (!queryStr) {
            throw new Error('Query cannot be empty.');
        }

        const clampedK = Math.max(1, Math.min(10, Math.floor(Number(top_k) || 5)));
        const allowedExts = Array.isArray(file_extensions) && file_extensions.length > 0
            ? new Set(file_extensions.map(e => String(e || '').toLowerCase()))
            : new Set(this.SUPPORTED_EXTENSIONS);
        const allowedFiles = Array.isArray(source_files) && source_files.length > 0
            ? new Set(source_files.map(f => String(f || '')))
            : null;

        const allChunks = [];
        for (const rec of this.files.values()) {
            if (!allowedExts.has(String(rec.file_extension || '').toLowerCase())) continue;
            if (allowedFiles && !allowedFiles.has(rec.source_file)) continue;
            for (const c of (rec.chunks || [])) {
                const rawText = `${c.section_title ? c.section_title + ' ' : ''}${c.content}`;
                const tokens = this._tokenize(rawText).map(t => this._normalizeToken(t));
                if (tokens.length === 0) continue;
                allChunks.push({ chunk: c, tokens });
            }
        }

        const queryTokensRaw = this._tokenize(queryStr);
        const expandedRaw = this._expandQueryTokens(queryTokensRaw);
        const stopwords = new Set([
            'the', 'and', 'for', 'with', 'that', 'this', 'from', 'what', 'which', 'when', 'where',
            'how', 'who', 'is', 'are', 'was', 'were', 'be', 'been', 'to', 'of', 'in', 'on', 'at',
            'by', 'as', 'or', 'an', 'it', 'its', 'can', 'will', 'has', 'have', 'do', 'does', 'did',
            'about', 'into', 'over', 'after', 'also', 'would', 'could', 'should'
        ]);
        const nonStopTokens = expandedRaw.filter(t => !stopwords.has(this._normalizeToken(t)));
        const uniqueQueryTokens = nonStopTokens.length > 0 ? nonStopTokens : expandedRaw;
        const queryTokens = queryTokensRaw.map(t => this._normalizeToken(t));
        const queryLower = queryStr.toLowerCase();

        if (allChunks.length === 0 || uniqueQueryTokens.length === 0) {
            const elapsed = Math.max(0, Math.round((typeof performance !== 'undefined' ? performance.now() : Date.now()) - t0));
            return {
                status: 'ok',
                query: queryStr,
                chunks: [],
                indexed_files: this.files.size,
                latency_ms: elapsed,
                source_tier: this.tier || 'disconnected',
                folder_name: this.folderName || '',
            };
        }

        const N = allChunks.length;
        const avgDl = allChunks.reduce((sum, item) => sum + item.tokens.length, 0) / N;
        const docFreq = new Map();

        for (const qt of uniqueQueryTokens) {
            let df = 0;
            for (const item of allChunks) {
                if (item.tokens.includes(qt)) df++;
            }
            docFreq.set(qt, df);
        }

        const k1 = 1.5;
        const b = 0.75;
        const scored = [];

        for (const item of allChunks) {
            const tfMap = new Map();
            for (const tok of item.tokens) {
                tfMap.set(tok, (tfMap.get(tok) || 0) + 1);
            }
            const dl = item.tokens.length;
            let bm25 = 0;

            for (const qt of uniqueQueryTokens) {
                const tf = tfMap.get(qt) || 0;
                if (tf === 0) continue;
                const df = docFreq.get(qt) || 0;
                const idf = Math.log(1 + (N - df + 0.5) / (df + 0.5));
                const num = tf * (k1 + 1);
                const den = tf + k1 * (1 - b + b * (dl / Math.max(1, avgDl)));
                bm25 += idf * (num / den);
            }

            if (bm25 <= 0) continue;

            const contentLower = item.chunk.content.toLowerCase();
            let phraseBonus = 0;
            if (queryLower.length >= 4 && contentLower.includes(queryLower)) {
                phraseBonus += 0.75;
            } else if (queryTokens.length >= 2) {
                for (let i = 0; i < queryTokens.length - 1; i++) {
                    const bigram = `${queryTokens[i]} ${queryTokens[i + 1]}`;
                    if (contentLower.includes(bigram)) {
                        phraseBonus += 0.25;
                    }
                }
            }

            const fileLower = String(item.chunk.source_file || '').toLowerCase();
            let filenameBonus = 0;
            for (const qt of uniqueQueryTokens) {
                if (fileLower.includes(qt)) {
                    filenameBonus += 0.2;
                }
            }

            const totalScore = Number((bm25 + phraseBonus + filenameBonus).toFixed(4));
            if (totalScore > 0) {
                scored.push({
                    source_file: item.chunk.source_file,
                    file_extension: item.chunk.file_extension,
                    page_number: Number(item.chunk.page_number || 1),
                    chunk_index: Number(item.chunk.chunk_index || 0),
                    score: totalScore,
                    content: this._truncateUtf8Bytes(item.chunk.content, this.MAX_CHUNK_BYTES),
                    section_title: item.chunk.section_title || null,
                });
            }
        }

        scored.sort((a, bScore) => bScore.score - a.score);
        const maxScore = scored.length > 0 ? scored[0].score : 1;
        const isComparisonQuery = /\b(compare|versus|vs|difference|between)\b/i.test(queryStr);

        const tokenJaccard = (tokensA, tokensB) => {
            if (tokensA.size === 0 && tokensB.size === 0) return 1;
            let intersection = 0;
            for (const t of tokensA) {
                if (tokensB.has(t)) intersection++;
            }
            const union = tokensA.size + tokensB.size - intersection;
            return union === 0 ? 0 : intersection / union;
        };

        const filteredScored = [];
        for (const cand of scored) {
            if (cand.score < maxScore * 0.25) continue;

            const candTokens = new Set(this._tokenize(cand.content));
            let isDuplicate = false;
            for (const existing of filteredScored) {
                const existingTokens = new Set(this._tokenize(existing.content));
                const jaccard = tokenJaccard(candTokens, existingTokens);
                if (jaccard >= 0.78 || cand.content.includes(existing.content) || existing.content.includes(cand.content)) {
                    isDuplicate = true;
                    break;
                }
            }
            if (!isDuplicate) {
                const prov = this._inferSourceProvenance(cand.source_file, cand.content);
                const outChunk = {
                    source_file: cand.source_file,
                    file_extension: cand.file_extension,
                    page_number: cand.page_number,
                    chunk_index: cand.chunk_index,
                    score: cand.score,
                    content: cand.content,
                    source_reliability: prov.source_reliability,
                    verification_status: prov.verification_status,
                };
                if (cand.section_title) {
                    outChunk.section_title = cand.section_title;
                }
                filteredScored.push(outChunk);
            }
        }

        const fileChunksMap = new Map();
        for (const chunk of filteredScored) {
            const f = chunk.source_file || 'unknown';
            if (!fileChunksMap.has(f)) fileChunksMap.set(f, []);
            fileChunksMap.get(f).push(chunk);
        }

        let finalChunks = [];
        const diversityCap = Math.max(2, Math.ceil(clampedK / 2));

        if (isComparisonQuery && fileChunksMap.size >= 2) {
            const fileEntries = Array.from(fileChunksMap.entries());
            let round = 0;
            while (finalChunks.length < clampedK) {
                let addedAny = false;
                for (const [file, fChunks] of fileEntries) {
                    if (fChunks[round]) {
                        finalChunks.push(fChunks[round]);
                        addedAny = true;
                        if (finalChunks.length >= clampedK) break;
                    }
                }
                if (!addedAny) break;
                round++;
            }
        } else if (fileChunksMap.size >= 2) {
            for (const [file, fChunks] of fileChunksMap.entries()) {
                fChunks.sort((a, b) => b.score - a.score);
                const allowed = fChunks.slice(0, diversityCap);
                finalChunks.push(...allowed);
            }
            finalChunks.sort((a, b) => b.score - a.score);
            finalChunks = finalChunks.slice(0, clampedK);
        } else {
            for (const [file, fChunks] of fileChunksMap.entries()) {
                fChunks.sort((a, b) => b.score - a.score);
                finalChunks.push(...fChunks.slice(0, clampedK));
            }
            finalChunks.sort((a, b) => b.score - a.score);
            finalChunks = finalChunks.slice(0, clampedK);
        }

        // Stitch boundary text for top 2 hits using clean sentence-level boundary deduplication (up to 380 words)
        if (finalChunks.length > 0) {
            const topHitsToStitch = finalChunks.slice(0, 2);
            for (const hit of topHitsToStitch) {
                const fileRec = this.files.get(hit.source_file);
                if (!fileRec || !Array.isArray(fileRec.chunks)) continue;
                const fileChunks = fileRec.chunks;
                const targetIdx = Number(hit.chunk_index);
                const targetSec = hit.section_title || null;

                const prevSib = fileChunks.find(c => c && Number(c.chunk_index) === targetIdx - 1 && (c.section_title || null) === targetSec);
                const nextSib = fileChunks.find(c => c && Number(c.chunk_index) === targetIdx + 1 && (c.section_title || null) === targetSec);

                let currentContent = hit.content || '';
                let wordCount = currentContent.split(/\s+/).filter(Boolean).length;

                const getSentences = (text) => this._splitSentencesSafe(text).map(s => String(s || '').trim()).filter(Boolean);
                const normSentence = (s) => String(s || '').toLowerCase().replace(/\s+/g, ' ');
                const countWords = (text) => String(text || '').split(/\s+/).filter(Boolean).length;

                let hitSentences = getSentences(currentContent);
                let hitSentenceSet = new Set(hitSentences.map(normSentence));

                if (prevSib && prevSib.content) {
                    const prevSents = getSentences(prevSib.content);
                    const nonDupPrev = [];
                    for (const s of prevSents) {
                        const ns = normSentence(s);
                        if (!hitSentenceSet.has(ns) && !currentContent.toLowerCase().includes(ns)) {
                            nonDupPrev.push(s);
                        }
                    }
                    if (nonDupPrev.length > 0) {
                        const snippet = nonDupPrev.join(' ');
                        const extraWords = countWords(snippet);
                        if (wordCount + extraWords <= 380) {
                            currentContent = snippet + '\n\n' + currentContent;
                            wordCount += extraWords;
                            hitSentences = [...getSentences(snippet), ...hitSentences];
                            hitSentenceSet = new Set(hitSentences.map(normSentence));
                        }
                    }
                }

                if (nextSib && nextSib.content) {
                    const nextSents = getSentences(nextSib.content);
                    const nonDupNext = [];
                    for (const s of nextSents) {
                        const ns = normSentence(s);
                        if (!hitSentenceSet.has(ns) && !currentContent.toLowerCase().includes(ns)) {
                            nonDupNext.push(s);
                        }
                    }
                    if (nonDupNext.length > 0) {
                        const snippet = nonDupNext.join(' ');
                        const extraWords = countWords(snippet);
                        if (wordCount + extraWords <= 380) {
                            currentContent = currentContent + '\n\n' + snippet;
                            wordCount += extraWords;
                            hitSentences = [...hitSentences, ...getSentences(snippet)];
                            hitSentenceSet = new Set(hitSentences.map(normSentence));
                        }
                    }
                }

                hit.content = currentContent;
            }
        }

        const elapsed = Math.max(0, Math.round((typeof performance !== 'undefined' ? performance.now() : Date.now()) - t0));
        return {
            status: 'ok',
            query: queryStr,
            chunks: finalChunks,
            indexed_files: this.files.size,
            latency_ms: elapsed,
            source_tier: this.tier || 'disconnected',
            folder_name: this.folderName || '',
        };
    }
}

const OryxLocalVault = new OryxLocalVaultEngine();

if (typeof window !== 'undefined') {
    window.OryxLocalVault = OryxLocalVault;
}
if (typeof globalThis !== 'undefined') {
    globalThis.OryxLocalVault = OryxLocalVault;
}
