/**
 * Standalone entrypoint for `/admin/market` (`static/market.html`).
 * Verifies admin session via `/api/me`, syncs Light/Dark theme, and mounts `OryxMarketWorkspace`.
 */
(function initStandaloneMarketPage() {
    function applyTheme(theme) {
        const isDark = theme === 'dark';
        document.body.classList.toggle('theme-dark', isDark);
        document.body.classList.toggle('theme-light', !isDark);
        const btn = document.getElementById('mkt-theme-toggle');
        if (btn) btn.textContent = isDark ? 'Light Mode' : 'Dark Mode';
    }

    function readSavedTheme() {
        try {
            const saved = localStorage.getItem('oryx_theme') || localStorage.getItem('theme');
            if (saved === 'dark' || saved === 'light') return saved;
        } catch (err) {
            console.warn('[MarketStandalone] Theme storage unavailable:', err);
        }
        return window.matchMedia && window.matchMedia('(prefers-color-scheme: dark)').matches ? 'dark' : 'light';
    }

    async function boot() {
        applyTheme(readSavedTheme());
        const toggleBtn = document.getElementById('mkt-theme-toggle');
        if (toggleBtn) {
            toggleBtn.addEventListener('click', () => {
                const next = document.body.classList.contains('theme-dark') ? 'light' : 'dark';
                applyTheme(next);
                try {
                    localStorage.setItem('oryx_theme', next);
                } catch (err) {
                    console.warn('[MarketStandalone] Unable to save theme:', err);
                }
            });
        }

        try {
            const res = await fetch('/api/me', { credentials: 'same-origin' });
            if (!res.ok) {
                window.location.href = '/';
                return;
            }
            const user = await res.json();
            if (user.role !== 'admin') {
                window.location.href = '/';
                return;
            }
            const userEl = document.getElementById('mkt-standalone-user');
            if (userEl && user.username) {
                userEl.textContent = `${user.username} (Admin)`;
            }
            const root = document.getElementById('mkt-standalone-root');
            if (root && typeof globalThis.OryxMarketWorkspace !== 'undefined') {
                const ws = new globalThis.OryxMarketWorkspace(root, { standalone: true });
                await ws.init();
            }
        } catch (err) {
            console.error('[MarketStandalone] Boot failed:', err);
        }
    }

    if (document.readyState === 'loading') {
        document.addEventListener('DOMContentLoaded', boot);
    } else {
        boot();
    }
})();
