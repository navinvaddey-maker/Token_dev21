if (typeof globalThis.OryxDomUtils === 'undefined') {
    class OryxDomUtils {
        static escapeHtmlEntities(value) {
            if (value === null || value === undefined) return '';
            return String(value)
                .replace(/&/g, '&amp;')
                .replace(/</g, '&lt;')
                .replace(/>/g, '&gt;')
                .replace(/"/g, '&quot;')
                .replace(/'/g, '&#39;');
        }

        /**
         * Initializes calm hover-only 3D tilt & specular glint on a `.oryx-3d-emblem` container.
         * Zero `requestAnimationFrame` idle loop and zero `<canvas>` pixel shaders.
         *
         * # Arguments
         * * `containerId` - DOM ID of the `.tc-logo-icon` / `.logo-icon` wrapper containing `.oryx-3d-emblem`.
         *
         * # Panics
         * Never throws; catches DOM/matchMedia errors and logs a structured warning.
         */
        static initHoverTiltEmblem(containerId) {
            try {
                const container = document.getElementById(containerId);
                const emblem = container?.querySelector('.oryx-3d-emblem');
                if (!container || !emblem || container.dataset.oryx3dInit === '1') {
                    return;
                }
                container.dataset.oryx3dInit = '1';

                const resetRestingPose = () => {
                    emblem.style.setProperty('--oryx-rx', '0deg');
                    emblem.style.setProperty('--oryx-ry', '0deg');
                    emblem.style.setProperty('--oryx-glint-x', '30%');
                    emblem.style.setProperty('--oryx-glint-y', '24%');
                };

                resetRestingPose();

                const targetHost = container.closest('.tc-logo, .logo') || container;
                const prefersReducedMotion = () => Boolean(
                    typeof window !== 'undefined' &&
                    typeof window.matchMedia === 'function' &&
                    window.matchMedia('(prefers-reduced-motion: reduce)').matches
                );

                targetHost.addEventListener('pointermove', (e) => {
                    if (prefersReducedMotion()) {
                        resetRestingPose();
                        return;
                    }
                    const rect = container.getBoundingClientRect();
                    const halfW = Math.max(1, (rect.width || 36) * 0.5);
                    const halfH = Math.max(1, (rect.height || 36) * 0.5);
                    const cx = rect.left + (rect.width || 36) * 0.5;
                    const cy = rect.top + (rect.height || 36) * 0.5;
                    const dx = Math.max(-1, Math.min(1, (e.clientX - cx) / halfW));
                    const dy = Math.max(-1, Math.min(1, (e.clientY - cy) / halfH));

                    emblem.style.setProperty('--oryx-ry', `${(dx * 14).toFixed(2)}deg`);
                    emblem.style.setProperty('--oryx-rx', `${(-dy * 12).toFixed(2)}deg`);
                    emblem.style.setProperty('--oryx-glint-x', `${Math.round(50 - dx * 34)}%`);
                    emblem.style.setProperty('--oryx-glint-y', `${Math.round(50 - dy * 34)}%`);
                }, { passive: true });

                targetHost.addEventListener('pointerleave', () => {
                    resetRestingPose();
                }, { passive: true });

                targetHost.addEventListener('pointercancel', () => {
                    resetRestingPose();
                }, { passive: true });
            } catch (err) {
                console.warn('[Oryx3D] Hover tilt init failed:', err);
            }
        }
    }
    globalThis.OryxDomUtils = OryxDomUtils;
    if (typeof window !== 'undefined') {
        window.OryxDomUtils = OryxDomUtils;
    }
}

const State = {
    userId: null,
    username: null,
    businessType: null,
    role: null,
    currentSection: 'overview',
    users: [],
    history: [],
    ragDocs: [],
    selectedFile: null,
    lastAnalytics: null
};

// ── Storage Helpers ─────────────────────────────────────────────────────────

function safeStorageGet(key) {
    try {
        return localStorage.getItem(key);
    } catch (err) {
        console.warn(`[Admin] Failed to read localStorage key "${key}":`, err);
        return null;
    }
}

function safeStorageSet(key, value) {
    try {
        localStorage.setItem(key, value);
    } catch (err) {
        console.warn(`[Admin] Failed to write localStorage key "${key}":`, err);
    }
}

function safeStorageRemove(key) {
    try {
        localStorage.removeItem(key);
    } catch (err) {
        console.warn(`[Admin] Failed to remove localStorage key "${key}":`, err);
    }
}

// ── Init ────────────────────────────────────────────────────────────────────

document.addEventListener('DOMContentLoaded', async () => {
    initAdminTheme();
    // Authoritative session verification via HttpOnly cookie (`GET /api/me`).
    try {
        const meRes = await fetch('/api/me', { credentials: 'same-origin' });
        if (!meRes.ok) {
            window.location.href = '/';
            return;
        }
        const me = await meRes.json();
        const isAdmin = (me.role && me.role.toLowerCase() === 'admin') ||
            (me.business_type && me.business_type.toLowerCase() === 'admin');
        if (!isAdmin) {
            window.location.href = '/';
            return;
        }
        State.userId = me.user_id;
        State.username = me.username;
        State.businessType = me.business_type;
        State.role = me.role;
    } catch (err) {
        console.warn('Admin auth verification failed:', err);
        window.location.href = '/';
        return;
    }

    document.getElementById('admin-username').textContent = State.username;
    const avatarEl = document.getElementById('admin-avatar');
    if (avatarEl && State.username) {
        avatarEl.textContent = State.username.charAt(0).toUpperCase();
    }
    OryxDomUtils.initHoverTiltEmblem('admin-logo-3d');
    initEventListeners();
    initHudClock();
    initCommandPalette();
    initAutoSync();
    loadOverview();
});

function applyAdminTheme(themeClass) {
    const normalized = (themeClass === 'theme-light') ? 'theme-light' : 'theme-dark';
    const scheme = normalized === 'theme-dark' ? 'dark' : 'light';
    document.documentElement.setAttribute('data-theme', scheme);
    document.documentElement.classList.toggle('dark', scheme === 'dark');
    document.documentElement.classList.toggle('light', scheme === 'light');
    document.documentElement.style.colorScheme = scheme;
    document.body.classList.remove('theme-light', 'theme-dark', 'theme-night');
    document.body.classList.add(normalized);
    const btn = document.getElementById('btn-admin-theme');
    if (btn) {
        btn.textContent = '';
        btn.setAttribute('aria-label', normalized === 'theme-dark' ? 'Switch to Light Theme' : 'Switch to Dark Theme');
    }
}

function initAdminTheme() {
    const saved = safeStorageGet('oryx_theme');
    if (saved) {
        applyAdminTheme(saved);
    } else {
        const prefersDark = typeof window.matchMedia === 'function'
            ? window.matchMedia('(prefers-color-scheme: dark)').matches
            : false;
        applyAdminTheme(prefersDark ? 'theme-dark' : 'theme-light');
    }
}

function toggleAdminTheme() {
    const isDark = document.body.classList.contains('theme-dark');
    const next = isDark ? 'theme-light' : 'theme-dark';
    safeStorageSet('oryx_theme', next);
    applyAdminTheme(next);
    if (State.lastAnalytics !== undefined && document.getElementById('usageChart') && typeof Chart !== 'undefined') {
        renderUsageChart(State.lastAnalytics);
    }
}

function initEventListeners() {
    // Nav links
    document.querySelectorAll('.nav-links li').forEach(li => {
        li.addEventListener('click', (e) => {
            e.preventDefault();
            const section = li.getAttribute('data-section');
            switchSection(section);
        });
    });

    // Logout
    document.getElementById('logout-btn').addEventListener('click', async () => {
        try {
            await fetch('/api/logout', { method: 'POST', credentials: 'same-origin' });
        } catch (err) {
            console.warn('Logout request failed:', err);
        }
        safeStorageRemove('tce_token');
        safeStorageRemove('tce_user_id');
        safeStorageRemove('tce_username');
        safeStorageRemove('tce_business_type');
        safeStorageRemove('tce_role');
        window.location.href = '/';
    });

    // Delegated click listeners to prevent inline handler script injection
    document.addEventListener('click', (e) => {
        const actionBtn = e.target.closest('[data-admin-action]');
        if (actionBtn) {
            const act = actionBtn.getAttribute('data-admin-action');
            if (act === 'loadOverview') loadOverview();
            else if (act === 'loadHistory') loadHistory();
            else if (act === 'loadFeedback') loadFeedback();
            return;
        }
        const copyChip = e.target.closest('.copy-hud-chip');
        if (copyChip) {
            const val = copyChip.getAttribute('data-copy-val');
            if (val) copyHudValue(val, copyChip);
            return;
        }
        const editBtn = e.target.closest('.user-edit-btn');
        if (editBtn) {
            const uid = editBtn.getAttribute('data-user-id');
            const bType = editBtn.getAttribute('data-business-type');
            if (uid) openEditModal(uid, bType);
            return;
        }
        const delBtn = e.target.closest('.user-delete-btn');
        if (delBtn) {
            const uid = delBtn.getAttribute('data-user-id');
            if (uid) deleteUser(uid);
            return;
        }
        const delRagBtn = e.target.closest('.rag-doc-delete-btn');
        if (delRagBtn) {
            const docId = delRagBtn.getAttribute('data-doc-id');
            if (docId) deleteRagDoc(docId);
            return;
        }
    });

    // Mobile sidebar toggle
    const mobileBtn = document.getElementById('mobile-menu-btn');
    const sidebar = document.getElementById('admin-sidebar');
    if (mobileBtn && sidebar) {
        mobileBtn.addEventListener('click', () => {
            const isOpen = sidebar.classList.toggle('open');
            mobileBtn.setAttribute('aria-expanded', isOpen ? 'true' : 'false');
        });
    }

    // Shared Light/Dark Theme toggle
    const themeBtn = document.getElementById('btn-admin-theme');
    if (themeBtn) {
        themeBtn.addEventListener('click', toggleAdminTheme);
    }

    // Admin Ask (RAG)
    const adminAskBtn = document.getElementById('admin-ask-btn');
    if (adminAskBtn) {
        adminAskBtn.addEventListener('click', handleAdminAsk);
    }

    // Search
    document.getElementById('user-search').addEventListener('input', (e) => {
        renderUsers(e.target.value);
    });

    // Modal close
    document.getElementById('close-modal').addEventListener('click', () => {
        document.getElementById('edit-user-modal').classList.remove('active');
    });

    // Edit form submit
    document.getElementById('edit-user-form').addEventListener('submit', handleEditUser);

    // History filters (bound once on init rather than per apiFetch call)
    const historySearchEl = document.getElementById('admin-history-search');
    if (historySearchEl) historySearchEl.addEventListener('input', renderHistory);
    const historyModeEl = document.getElementById('admin-history-mode');
    if (historyModeEl) historyModeEl.addEventListener('change', renderHistory);

    // RAG listeners
    initRagEventListeners();
}

// ── Navigation ──────────────────────────────────────────────────────────────

function switchSection(sectionId) {
    State.currentSection = sectionId;

    // Update navUI
    document.querySelectorAll('.nav-links li').forEach(li => {
        li.classList.toggle('active', li.getAttribute('data-section') === sectionId);
    });

    // Update content UI
    document.querySelectorAll('main section').forEach(section => {
        section.classList.toggle('active', section.id === `${sectionId}-section`);
    });

    if (sectionId === 'rag') {
        document.getElementById('section-title').textContent = 'RAG Knowledge Base';
    } else if (sectionId === 'ask') {
        document.getElementById('section-title').textContent = 'Ask (RAG)';
    } else if (sectionId === 'feedback') {
        document.getElementById('section-title').textContent = 'Feedback Signals';
    } else if (sectionId === 'market') {
        document.getElementById('section-title').textContent = 'Market Strategy & Team Execution';
    } else {
        document.getElementById('section-title').textContent = sectionId.charAt(0).toUpperCase() + sectionId.slice(1);
    }

    // Load data for section
    if (sectionId === 'overview') loadOverview();
    else if (sectionId === 'users') loadUsers();
    else if (sectionId === 'history') loadHistory();
    else if (sectionId === 'feedback') loadFeedback();
    else if (sectionId === 'rag') loadRag();
    else if (sectionId === 'market') loadMarketWorkspace();
}

let marketWorkspaceInstance = null;

async function loadMarketWorkspace() {
    try {
        const root = document.getElementById('market-workspace-root');
        if (!root || typeof globalThis.OryxMarketWorkspace === 'undefined') return;
        if (!marketWorkspaceInstance) {
            marketWorkspaceInstance = new globalThis.OryxMarketWorkspace(root, { standalone: false });
        }
        await marketWorkspaceInstance.init();
    } catch (err) {
        console.error('[Admin] Failed to initialize Market Strategy workspace:', err);
    }
}

// ── Data Fetching ──────────────────────────────────────────────────────────

async function apiFetch(url, options = {}) {
    const defaultOptions = {
        credentials: 'same-origin',
        headers: {
            'Content-Type': 'application/json'
        }
    };
    const response = await fetch(url, { ...defaultOptions, ...options });

    if (response.status === 401 || response.status === 403) {
        window.location.href = '/';
        return;
    }

    if (!response.ok) {
        const err = await response.json().catch(() => ({}));
        throw new Error(err.error?.message || `API request failed (${response.status})`);
    }

    if (response.status === 204) return null;
    return response.json();
}

// ── Overview Section (Mission Control HUD) ──────────────────────────────────

function initHudClock() {
    const clockEl = document.getElementById('hud-utc-clock');
    if (!clockEl) return;
    const tick = () => {
        const now = new Date();
        clockEl.textContent = now.toISOString().slice(11, 19) + ' UTC';
    };
    tick();
    setInterval(tick, 1000);
}

function initCommandPalette() {
    const modal = document.getElementById('cmd-palette-modal');
    const input = document.getElementById('cmd-palette-input');
    const list = document.getElementById('cmd-palette-list');
    const btn = document.getElementById('btn-cmd-palette');
    if (!modal || !input || !list) return;

    const commands = [
        { label: 'Overview — Operations & Telemetry', hint: 'Section', action: () => switchSection('overview') },
        { label: 'User Management — Accounts & Roles', hint: 'Section', action: () => switchSection('users') },
        { label: 'Global History — Pipeline Runs', hint: 'Section', action: () => switchSection('history') },
        { label: 'Feedback Signals — Quality & Sentiment', hint: 'Section', action: () => switchSection('feedback') },
        { label: 'RAG Knowledge Base — Vector Docs', hint: 'Section', action: () => switchSection('rag') },
        { label: 'Ask (RAG) — Internal Query Console', hint: 'Section', action: () => switchSection('ask') },
        { label: 'Sync Telemetry Now', hint: 'Action', action: () => loadOverview() },
        { label: 'Return to Oryx Studio', hint: 'Link', action: () => { window.location.href = '/'; } },
    ];

    const renderList = (q = '') => {
        const query = q.trim().toLowerCase();
        const matches = commands.filter(c => c.label.toLowerCase().includes(query) || c.hint.toLowerCase().includes(query));
        list.innerHTML = '';
        matches.forEach((cmd, idx) => {
            const row = document.createElement('div');
            row.className = 'cmd-palette-item' + (idx === 0 ? ' selected' : '');
            row.innerHTML = `<span>${escapeHtml(cmd.label)}</span><span class="ops-tag">${escapeHtml(cmd.hint)}</span>`;
            row.addEventListener('click', () => {
                close();
                cmd.action();
            });
            list.appendChild(row);
        });
    };

    const open = () => {
        modal.classList.add('open');
        input.value = '';
        renderList('');
        setTimeout(() => input.focus(), 10);
    };
    const close = () => modal.classList.remove('open');

    if (btn) btn.addEventListener('click', open);
    modal.addEventListener('click', (e) => { if (e.target === modal) close(); });
    input.addEventListener('input', (e) => renderList(e.target.value));
    input.addEventListener('keydown', (e) => {
        if (e.key === 'Escape') close();
        if (e.key === 'Enter') {
            const first = list.querySelector('.cmd-palette-item');
            if (first) first.click();
        }
    });
    document.addEventListener('keydown', (e) => {
        if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === 'k') {
            e.preventDefault();
            if (modal.classList.contains('open')) close();
            else open();
        }
    });
}

function formatHudDate(val) {
    if (!val) return '--';
    const raw = String(val).trim();
    // Normalize SQLite "YYYY-MM-DD HH:MM:SS" into ISO UTC so Safari/WebKit parses it reliably.
    const normalized = /^\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}/.test(raw)
        ? raw.replace(' ', 'T') + (raw.endsWith('Z') ? '' : 'Z')
        : raw;
    const dt = new Date(normalized);
    return Number.isNaN(dt.getTime()) ? raw : dt.toLocaleString();
}

function copyHudValue(text, el) {
    if (!text || !navigator.clipboard || typeof navigator.clipboard.writeText !== 'function') return;
    navigator.clipboard.writeText(text).then(() => {
        if (el) {
            const prev = el.textContent;
            el.textContent = '✓ Copied';
            setTimeout(() => { el.textContent = prev; }, 1200);
        }
    }).catch((err) => {
        console.warn('Clipboard copy failed:', err);
    });
}

function renderHudPerformance(sysPerf, engagement, errMetrics) {
    const panel = document.getElementById('hud-perf-panel');
    if (!panel) return;

    const avgLatencyMs = sysPerf?.avg_latency_ms !== undefined
        ? Number(sysPerf.avg_latency_ms)
        : Number(sysPerf?.avg_processing_time_seconds ?? 0) * 1000;
    const activeUsers = Number(
        engagement?.active_users_24h ??
        sysPerf?.active_users_last_hour ??
        engagement?.total_active_users ??
        0
    );
    const totalUsers = Number((document.getElementById('stat-total-users')?.textContent || '0').replace(/,/g, '')) || 0;
    const engPct = totalUsers > 0 ? Math.min(100, Math.round((activeUsers / totalUsers) * 100)) : 0;
    const errRate = Number(errMetrics?.error_rate ?? errMetrics?.percentage_with_warnings ?? 0);
    const healthPct = Math.max(0, Math.min(100, Math.round(100 - errRate)));
    const latencyPct = Math.min(100, Math.max(8, Math.round((avgLatencyMs / 500) * 100)));
    const latencyText = avgLatencyMs > 0 ? `${avgLatencyMs.toFixed(0)} ms` : 'Healthy';

    panel.innerHTML = `
        <div class="ops-meter-row">
            <div class="ops-meter-label"><span>Pipeline Health</span><strong>${escapeHtml(healthPct)}%</strong></div>
            <div class="ops-meter-track"><div class="ops-meter-fill is-healthy" style="width:${healthPct}%;"></div></div>
        </div>
        <div class="ops-meter-row">
            <div class="ops-meter-label"><span>Avg Engine Latency</span><strong>${escapeHtml(latencyText)}</strong></div>
            <div class="ops-meter-track"><div class="ops-meter-fill is-accent" style="width:${latencyPct}%;"></div></div>
        </div>
        <div class="ops-meter-row">
            <div class="ops-meter-label"><span>Active User Engagement</span><strong>${escapeHtml(activeUsers)} active (${escapeHtml(engPct)}%)</strong></div>
            <div class="ops-meter-track"><div class="ops-meter-fill is-accent" style="width:${Math.max(6, engPct)}%;"></div></div>
        </div>
    `;
}

function initAutoSync() {
    const btn = document.getElementById('btn-auto-sync');
    State.autoSync = true;
    setInterval(() => {
        if (State.autoSync && State.currentSection === 'overview') {
            loadOverview();
        }
    }, 10000);
    if (btn) {
        btn.addEventListener('click', () => {
            State.autoSync = !State.autoSync;
            btn.textContent = State.autoSync ? 'Live Sync: On' : 'Live Sync: Off';
            btn.style.opacity = State.autoSync ? '1' : '0.65';
        });
    }
}

function initHollywoodCanvases() {
    // Retired in Phase 3: legacy radar/oscilloscope canvas animation removed for Apple HIG parity.
}

function renderHudLiveFeed(records) {
    const feed = document.getElementById('hud-live-feed');
    if (!feed) return;
    if (!Array.isArray(records) || records.length === 0) {
        feed.innerHTML = '<div class="hud-kpi-sub">No recent pipeline runs recorded.</div>';
        return;
    }
    feed.innerHTML = records.slice(0, 6).map(r => {
        const uid = escapeHtml(String(r.user_id || '').slice(0, 8) || 'system');
        const orig = Number(r.token_original) || 0;
        const fin = Number(r.token_final) || 0;
        const saved = Number(r.tokens_saved) || 0;
        const mode = escapeHtml(String(r.mode || 'balanced'));
        const t = escapeHtml(formatHudDate(r.created_at));
        return `
            <div class="ops-feed-row">
                <div class="ops-feed-meta">
                    <span class="ops-feed-user">${uid}</span>
                    <span class="ops-tag">${mode}</span>
                </div>
                <div class="ops-feed-stats">
                    <span>${escapeHtml(orig)} → ${escapeHtml(fin)} <span class="ops-feed-saved">(+${escapeHtml(saved)})</span></span>
                    <span class="ops-feed-time">${t}</span>
                </div>
            </div>`;
    }).join('');
}

async function loadOverview() {
    const t0 = performance.now();
    const statusTextEl = document.querySelector('#hud-status-pill span:last-child');
    try {
        const [stats, analytics, learning, errMetrics, sysPerf, engagement, recentHist] = await Promise.all([
            apiFetch('/api/admin/stats'),
            apiFetch('/api/admin/compression-analytics').catch(err => {
                console.warn('[Admin] Telemetry endpoint unavailable:', err);
                return null;
            }),
            apiFetch('/api/admin/learning-engine-stats').catch(err => {
                console.warn('[Admin] Telemetry endpoint unavailable:', err);
                return null;
            }),
            apiFetch('/api/admin/error-metrics').catch(err => {
                console.warn('[Admin] Telemetry endpoint unavailable:', err);
                return null;
            }),
            apiFetch('/api/admin/system-performance').catch(err => {
                console.warn('[Admin] Telemetry endpoint unavailable:', err);
                return null;
            }),
            apiFetch('/api/admin/user-engagement').catch(err => {
                console.warn('[Admin] Telemetry endpoint unavailable:', err);
                return null;
            }),
            apiFetch('/api/admin/history?limit=6').catch(err => {
                console.warn('[Admin] Telemetry endpoint unavailable:', err);
                return [];
            })
        ]);

        if (statusTextEl) statusTextEl.textContent = 'Operational';

        const rtt = Math.max(1, Math.round(performance.now() - t0));
        const latEl = document.getElementById('hud-latency');
        if (latEl) latEl.textContent = `RTT ${rtt} ms`;

        document.getElementById('stat-total-users').textContent = Number(stats.total_users || 0).toLocaleString();
        document.getElementById('stat-total-compressions').textContent = Number(stats.total_compressions || 0).toLocaleString();
        const totalSaved = Number(stats.total_tokens_saved || 0);
        document.getElementById('stat-total-tokens-saved').textContent = totalSaved.toLocaleString();

        const costSub = document.getElementById('hud-cost-sub');
        if (costSub) {
            costSub.textContent = `~$${((totalSaved / 1000) * 0.005).toFixed(2)} est. API savings`;
        }

        const learningEl = document.getElementById('stat-learning-updates');
        if (learningEl && learning) {
            const clusterHits = Array.isArray(learning.cluster_distribution)
                ? learning.cluster_distribution.reduce((sum, c) => sum + Number(c.total_hits || 0), 0)
                : 0;
            const updatesVal = learning.total_updates ?? learning.active_patterns ?? (clusterHits || learning.total_clusters || 0);
            learningEl.textContent = Number(updatesVal).toLocaleString();
        }
        const errEl = document.getElementById('stat-error-rate');
        const errSub = document.getElementById('hud-error-sub');
        if (errEl && errMetrics) {
            const rateNum = Number(errMetrics.error_rate ?? errMetrics.percentage_with_warnings ?? 0);
            errEl.textContent = `${rateNum.toFixed(1)}%`;
            if (errSub) errSub.textContent = rateNum < 2 ? 'Healthy' : 'Elevated';
        }

        State.lastAnalytics = analytics;
        renderUsageChart(analytics);
        renderHudPerformance(sysPerf, engagement, errMetrics);
        renderHudLiveFeed(recentHist);
    } catch (err) {
        console.error('Failed to load stats:', err);
        if (statusTextEl) statusTextEl.textContent = 'Degraded';
    }
}

function renderUsageChart(analytics) {
    const canvas = document.getElementById('usageChart');
    if (!canvas || typeof Chart === 'undefined') return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;
    if (window.myChart) window.myChart.destroy();

    const styles = getComputedStyle(document.documentElement);
    const accentPrimary = styles.getPropertyValue('--accent-primary').trim() || '#007AFF';
    const accentTint = styles.getPropertyValue('--accent-tint').trim() || 'rgba(0, 122, 255, 0.10)';
    const borderHairline = styles.getPropertyValue('--border-hairline').trim() || 'rgba(0, 0, 0, 0.09)';
    const textSecondary = styles.getPropertyValue('--text-secondary').trim() || '#6E6E73';

    let series = [];
    if (Array.isArray(analytics?.daily_counts) && analytics.daily_counts.length > 0) {
        series = analytics.daily_counts.map(s => ({
            label: s.label || s.date || 'Day',
            count: s.count ?? s.compressions ?? 0
        }));
    } else if (Array.isArray(analytics?.by_use_case_and_mode) && analytics.by_use_case_and_mode.length > 0) {
        series = analytics.by_use_case_and_mode.slice(0, 8).map(item => ({
            label: `${item.use_case || 'general'} (${item.mode || 'balanced'})`,
            count: Number(item.compression_count || 0)
        }));
    } else {
        const total = Number((document.getElementById('stat-total-compressions')?.textContent || '0').replace(/,/g, '')) || 0;
        series = [{ label: 'Total', count: total }];
    }

    window.myChart = new Chart(ctx, {
        type: 'line',
        data: {
            labels: series.map(s => s.label),
            datasets: [{
                label: 'Compressions',
                data: series.map(s => s.count),
                borderColor: accentPrimary,
                backgroundColor: accentTint,
                pointBackgroundColor: accentPrimary,
                pointBorderColor: accentPrimary,
                borderWidth: 2,
                fill: true,
                tension: 0.35
            }]
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            plugins: {
                legend: { display: false }
            },
            scales: {
                y: {
                    ticks: { color: textSecondary },
                    grid: { color: borderHairline },
                    border: { display: false }
                },
                x: {
                    ticks: { color: textSecondary },
                    grid: { display: false },
                    border: { display: false }
                }
            }
        }
    });
}

// ── User Management Section ──────────────────────────────────────────────────

async function loadUsers() {
    const tbody = document.getElementById('users-tbody');
    try {
        if (tbody) tbody.innerHTML = '<tr><td colspan="6" class="empty-row">Loading users...</td></tr>';
        const data = await apiFetch('/api/admin/users');
        State.users = Array.isArray(data) ? data : [];
        renderUsers(document.getElementById('user-search')?.value || '');
    } catch (err) {
        console.error('Failed to load users:', err);
        if (tbody) tbody.innerHTML = `<tr><td colspan="6" class="empty-row" style="color:var(--danger);">Failed to load users: ${escapeHtml(err.message)}</td></tr>`;
    }
}

function renderUsers(filter = '') {
    const tbody = document.getElementById('users-tbody');
    const q = String(filter || '').trim().toLowerCase();
    const filtered = (State.users || []).filter(u =>
        String(u.id || '').toLowerCase().includes(q) ||
        String(u.username || '').toLowerCase().includes(q) ||
        String(u.email || '').toLowerCase().includes(q) ||
        String(u.business_type || '').toLowerCase().includes(q)
    );

    if (!filtered.length) {
        tbody.innerHTML = '<tr><td colspan="6" class="empty-row">No matching users found.</td></tr>';
        return;
    }

    tbody.innerHTML = filtered.map(u => {
        const uid = String(u.id || '');
        const shortId = uid.length > 10 ? `${uid.substring(0, 8)}…` : uid;
        return `
        <tr>
            <td><span class="hud-mono-chip copy-hud-chip" title="${escapeHtml(uid)} (click to copy)" style="cursor:pointer;" data-copy-val="${escapeHtml(uid)}">${escapeHtml(shortId)}</span></td>
            <td>${escapeHtml(u.username || '')}</td>
            <td>${escapeHtml(u.email || '')}</td>
            <td><span class="badge">${escapeHtml(u.business_type || 'Developer')}</span></td>
            <td style="font-family:'JetBrains Mono',monospace; font-size:12px;">${escapeHtml(formatHudDate(u.created_at))}</td>
            <td>
                <button class="action-btn edit-btn user-edit-btn" data-user-id="${escapeHtml(uid)}" data-business-type="${escapeHtml(u.business_type || '')}">Edit</button>
                <button class="action-btn delete-btn user-delete-btn" data-user-id="${escapeHtml(uid)}">Delete</button>
            </td>
        </tr>`;
    }).join('');
}

function openEditModal(id, type) {
    document.getElementById('edit-user-id').value = id;
    const sel = document.getElementById('edit-business-type');
    if (sel) {
        const lower = String(type || '').toLowerCase();
        const match = Array.from(sel.options).find(opt => opt.value.toLowerCase() === lower);
        sel.value = match ? match.value : 'Developer';
    }
    document.getElementById('edit-user-modal').classList.add('active');
}

async function handleEditUser(e) {
    e.preventDefault();
    const id = document.getElementById('edit-user-id').value;
    const type = document.getElementById('edit-business-type').value;

    try {
        await apiFetch(`/api/admin/users/${id}`, {
            method: 'PUT',
            body: JSON.stringify({ business_type: type })
        });
        document.getElementById('edit-user-modal').classList.remove('active');
        loadUsers(); // Refresh
    } catch (err) {
        alert('Failed to update user: ' + err.message);
    }
}

async function deleteUser(id) {
    if (!confirm('Are you sure you want to delete this user? This action cannot be undone.')) return;

    try {
        await apiFetch(`/api/admin/users/${id}`, { method: 'DELETE' });
        loadUsers(); // Refresh
    } catch (err) {
        alert('Failed to delete user: ' + err.message);
    }
}

// ── Global History Section ───────────────────────────────────────────────────

async function loadHistory() {
    const tbody = document.getElementById('history-tbody');
    try {
        if (tbody) tbody.innerHTML = '<tr><td colspan="7" class="empty-row">Loading global history...</td></tr>';
        const data = await apiFetch('/api/admin/history');
        State.history = Array.isArray(data) ? data : [];
        renderHistory();
    } catch (err) {
        console.error('Failed to load history:', err);
        if (tbody) tbody.innerHTML = `<tr><td colspan="7" class="empty-row" style="color:var(--danger);">Failed to load history: ${escapeHtml(err.message)}</td></tr>`;
    }
}

function renderHistory() {
    const tbody = document.getElementById('history-tbody');
    const q = (document.getElementById('admin-history-search')?.value || '').trim().toLowerCase();
    const modeFilter = (document.getElementById('admin-history-mode')?.value || 'all').toLowerCase();

    const rows = (State.history || []).filter(h => {
        const m = String(h.mode || 'balanced').toLowerCase();
        const uc = String(h.use_case || 'generic').toLowerCase();
        if (modeFilter !== 'all' && m !== modeFilter) return false;
        if (q && !String(h.user_id || '').toLowerCase().includes(q) && !m.includes(q) && !uc.includes(q)) return false;
        return true;
    });

    if (!rows.length) {
        tbody.innerHTML = '<tr><td colspan="7" class="empty-row">No matching global history records.</td></tr>';
        return;
    }

    tbody.innerHTML = rows.map(h => {
        const uid = String(h.user_id || '');
        const shortUid = uid.length > 10 ? `${uid.substring(0, 8)}…` : uid;
        return `
        <tr>
            <td><span class="hud-mono-chip copy-hud-chip" title="${escapeHtml(uid)} (click to copy)" style="cursor:pointer;" data-copy-val="${escapeHtml(uid)}">${escapeHtml(shortUid)}</span></td>
            <td><span class="badge">${escapeHtml(h.use_case || 'generic')}</span></td>
            <td style="font-variant-numeric:tabular-nums;">${Number(h.token_original || 0).toLocaleString()}</td>
            <td style="font-variant-numeric:tabular-nums;">${Number(h.token_final || 0).toLocaleString()}</td>
            <td style="color: var(--success); font-weight:600; font-variant-numeric:tabular-nums;">+${Number(h.tokens_saved || 0).toLocaleString()}</td>
            <td><span class="badge">${escapeHtml(h.mode || 'balanced')}</span></td>
            <td style="font-family:'JetBrains Mono',monospace; font-size:12px;">${escapeHtml(formatHudDate(h.created_at))}</td>
        </tr>`;
    }).join('');
}

// ── Feedback Signals Section ─────────────────────────────────────────────────

async function loadFeedback() {
    const tbodyType = document.getElementById('feedback-type-tbody');
    const tbodyUseCase = document.getElementById('feedback-usecase-tbody');
    try {
        if (tbodyType) tbodyType.innerHTML = '<tr><td colspan="3" class="empty-row">Loading feedback signals...</td></tr>';
        if (tbodyUseCase) tbodyUseCase.innerHTML = '<tr><td colspan="4" class="empty-row">Loading feedback by use case...</td></tr>';

        const data = await apiFetch('/api/admin/feedback-analysis');
        renderFeedback(data);
    } catch (err) {
        console.error('Failed to load feedback analysis:', err);
        if (tbodyType) tbodyType.innerHTML = `<tr><td colspan="3" class="empty-row" style="color: var(--danger);">Failed: ${escapeHtml(err.message)}</td></tr>`;
        if (tbodyUseCase) tbodyUseCase.innerHTML = `<tr><td colspan="4" class="empty-row" style="color: var(--danger);">Failed: ${escapeHtml(err.message)}</td></tr>`;
    }
}

function renderFeedback(data) {
    if (!data) return;

    const totalEl = document.getElementById('stat-total-feedback');
    if (totalEl) totalEl.textContent = Number(data.total_feedback_signals || 0).toLocaleString();

    const tbodyType = document.getElementById('feedback-type-tbody');
    if (tbodyType) {
        if (!Array.isArray(data.feedback_by_type) || data.feedback_by_type.length === 0) {
            tbodyType.innerHTML = '<tr><td colspan="3" class="empty-row">No feedback signals recorded yet.</td></tr>';
        } else {
            tbodyType.innerHTML = data.feedback_by_type.map(item => {
                const avgNum = Number(item.avg_value || 0);
                const avg = avgNum.toFixed(2);
                const avgColor = avgNum > 0 ? 'var(--success)' : (avgNum < 0 ? 'var(--danger)' : 'var(--text-secondary)');
                return `
                    <tr>
                        <td><span class="badge" style="background: var(--accent-tint); color: var(--accent-primary); border-color: var(--accent-border);">${escapeHtml(item.signal_type || 'unknown')}</span></td>
                        <td style="font-variant-numeric:tabular-nums;">${Number(item.signal_count || 0).toLocaleString()}</td>
                        <td style="color: ${avgColor}; font-weight: 600; font-variant-numeric:tabular-nums;">${avgNum > 0 ? '+' + avg : avg}</td>
                    </tr>
                `;
            }).join('');
        }
    }

    const tbodyUseCase = document.getElementById('feedback-usecase-tbody');
    if (tbodyUseCase) {
        if (!Array.isArray(data.feedback_by_use_case) || data.feedback_by_use_case.length === 0) {
            tbodyUseCase.innerHTML = '<tr><td colspan="4" class="empty-row">No use case feedback recorded yet.</td></tr>';
        } else {
            tbodyUseCase.innerHTML = data.feedback_by_use_case.map(item => {
                const avgNum = Number(item.avg_value || 0);
                const avg = avgNum.toFixed(2);
                const avgColor = avgNum > 0 ? 'var(--success)' : (avgNum < 0 ? 'var(--danger)' : 'var(--text-secondary)');
                return `
                    <tr>
                        <td><strong>${escapeHtml(item.use_case || 'general')}</strong></td>
                        <td><span class="badge">${escapeHtml(item.signal_type || 'unknown')}</span></td>
                        <td style="font-variant-numeric:tabular-nums;">${Number(item.signal_count || 0).toLocaleString()}</td>
                        <td style="color: ${avgColor}; font-weight: 600; font-variant-numeric:tabular-nums;">${avgNum > 0 ? '+' + avg : avg}</td>
                    </tr>
                `;
            }).join('');
        }
    }
}

// ── RAG Knowledge Base Section ───────────────────────────────────────────────

function initRagEventListeners() {
    const dropZone = document.getElementById('drop-zone');
    const fileInput = document.getElementById('pdf-file-input');
    const browseBtn = document.getElementById('browse-btn');
    const chipRemove = document.getElementById('chip-remove');
    const uploadBtn = document.getElementById('upload-btn');
    const refreshBtn = document.getElementById('rag-refresh-btn');

    if (!dropZone) return;

    // Trigger file dialog
    browseBtn.addEventListener('click', () => {
        fileInput.click();
    });

    // File input change
    fileInput.addEventListener('change', (e) => {
        if (e.target.files.length > 0) {
            handleFileSelect(e.target.files[0]);
        }
    });

    // Drag & Drop
    ['dragenter', 'dragover'].forEach(eventName => {
        dropZone.addEventListener(eventName, (e) => {
            e.preventDefault();
            e.stopPropagation();
            dropZone.classList.add('drag-over');
        }, false);
    });

    ['dragleave', 'drop'].forEach(eventName => {
        dropZone.addEventListener(eventName, (e) => {
            e.preventDefault();
            e.stopPropagation();
            dropZone.classList.remove('drag-over');
        }, false);
    });

    dropZone.addEventListener('drop', (e) => {
        const dt = e.dataTransfer;
        const files = dt.files;
        if (files.length > 0) {
            handleFileSelect(files[0]);
        }
    });

    // Remove selected file
    chipRemove.addEventListener('click', (e) => {
        e.stopPropagation();
        clearFileSelect();
    });

    // Support clicking drop zone to choose file
    dropZone.addEventListener('click', (e) => {
        if (!State.selectedFile && e.target !== chipRemove && !chipRemove.contains(e.target) && e.target !== browseBtn) {
            fileInput.click();
        }
    });

    // Upload button
    uploadBtn.addEventListener('click', handleRagUpload);

    // Refresh button
    refreshBtn.addEventListener('click', loadRag);
}

function handleFileSelect(file) {
    if (!file) return;

    if (!file.name.toLowerCase().endsWith('.pdf')) {
        showRagToast('Only PDF files are supported.', 'error');
        clearFileSelect();
        return;
    }

    const maxSize = 50 * 1024 * 1024;
    if (file.size > maxSize) {
        showRagToast('File exceeds 50 MB limit.', 'error');
        clearFileSelect();
        return;
    }

    State.selectedFile = file;
    document.getElementById('chip-name').textContent = file.name;
    document.getElementById('file-chip').classList.remove('hidden');
    document.querySelector('.drop-zone-inner').classList.add('hidden');
    document.getElementById('upload-btn').removeAttribute('disabled');
    clearRagToast();
}

function clearFileSelect() {
    State.selectedFile = null;
    document.getElementById('pdf-file-input').value = '';
    document.getElementById('file-chip').classList.add('hidden');
    document.querySelector('.drop-zone-inner').classList.remove('hidden');
    document.getElementById('upload-btn').setAttribute('disabled', 'true');
    document.getElementById('rag-progress').classList.add('hidden');
}

function showRagToast(message, type = 'success') {
    const toast = document.getElementById('rag-toast');
    toast.textContent = message;
    toast.className = `rag-toast ${type}`;
    toast.classList.remove('hidden');
}

function clearRagToast() {
    const toast = document.getElementById('rag-toast');
    toast.classList.add('hidden');
    toast.textContent = '';
}

async function handleRagUpload() {
    if (!State.selectedFile) return;

    const file = State.selectedFile;
    const targetUserId = document.getElementById('rag-target-user').value.trim();

    const formData = new FormData();
    formData.append('file', file);

    const uploadBtn = document.getElementById('upload-btn');
    uploadBtn.setAttribute('disabled', 'true');

    const progressDiv = document.getElementById('rag-progress');
    const progressFill = document.getElementById('progress-fill');
    const progressLabel = document.getElementById('progress-label');

    progressDiv.classList.remove('hidden');
    progressFill.style.width = '10%';
    progressLabel.textContent = 'Preparing file upload...';
    clearRagToast();

    try {
        let url = '/api/admin/rag/upload';
        if (targetUserId) {
            url += `?target_user_id=${encodeURIComponent(targetUserId)}`;
        }

        progressFill.style.width = '30%';
        progressLabel.textContent = 'Uploading to server...';

        const response = await fetch(url, {
            method: 'POST',
            credentials: 'same-origin',
            body: formData
        });

        if (response.status === 401 || response.status === 403) {
            window.location.href = '/';
            return;
        }

        progressFill.style.width = '70%';
        progressLabel.textContent = 'Processing PDF chunks...';

        if (!response.ok) {
            const err = await response.json().catch(() => ({}));
            throw new Error(err.error?.message || `Upload failed (${response.status})`);
        }

        const data = await response.json();

        progressFill.style.width = '100%';
        progressLabel.textContent = 'Ingestion initiated!';

        showRagToast(data.message || 'PDF accepted. Processing runs in the background.', 'success');

        setTimeout(() => {
            clearFileSelect();
            loadRag();
        }, 1500);

    } catch (err) {
        console.error('Failed to upload PDF:', err);
        showRagToast('Upload failed: ' + err.message, 'error');
        uploadBtn.removeAttribute('disabled');
        progressDiv.classList.add('hidden');
    }
}

async function loadRag() {
    const tbody = document.getElementById('rag-docs-tbody');
    try {
        if (tbody.innerHTML === '' || tbody.innerHTML.includes('empty-row')) {
            tbody.innerHTML = '<tr><td colspan="8" class="empty-row">Loading documents…</td></tr>';
        }

        const docs = await apiFetch('/api/admin/rag/documents');
        State.ragDocs = docs;
        renderRagDocs();
    } catch (err) {
        console.error('Failed to load RAG documents:', err);
        tbody.innerHTML = `<tr><td colspan="8" class="empty-row" style="color: var(--danger);">Failed to load documents: ${escapeHtml(err.message)}</td></tr>`;
    }
}

function renderRagDocs() {
    const tbody = document.getElementById('rag-docs-tbody');
    if (!State.ragDocs || State.ragDocs.length === 0) {
        tbody.innerHTML = '<tr><td colspan="8" class="empty-row">No documents found.</td></tr>';
        return;
    }

    tbody.innerHTML = State.ragDocs.map(doc => {
        let statusClass = 'status-processing';
        let statusText = 'Processing';
        if (doc.status === 'ready') {
            statusClass = 'status-ready';
            statusText = 'Ready';
        } else if (doc.status === 'failed') {
            statusClass = 'status-failed';
            statusText = 'Failed';
        }

        const domainVal = doc.domain || 'N/A';
        const pageCountVal = doc.page_count !== null && doc.page_count !== undefined ? doc.page_count : '-';
        const chunkCountVal = doc.chunk_count !== null && doc.chunk_count !== undefined ? doc.chunk_count : '-';
        const uploadedDate = new Date(doc.created_at).toLocaleString();

        return `
            <tr>
                <td title="${escapeHtml(doc.filename || '')}">${escapeHtml(doc.filename || '')}</td>
                <td title="${escapeHtml(doc.user_id || '')}">${escapeHtml(String(doc.user_id || '').substring(0, 8))}...</td>
                <td><span class="badge" style="background: var(--accent-tint); color: var(--accent-primary); border-color: var(--accent-border);">${escapeHtml(domainVal)}</span></td>
                <td>${escapeHtml(String(pageCountVal))}</td>
                <td>${escapeHtml(String(chunkCountVal))}</td>
                <td><span class="status-badge ${escapeHtml(statusClass)}">${escapeHtml(statusText)}</span></td>
                <td>${escapeHtml(uploadedDate)}</td>
                <td>
                    <button class="action-btn delete-btn rag-doc-delete-btn" data-doc-id="${escapeHtml(doc.id)}">Delete</button>
                </td>
            </tr>
        `;
    }).join('');
}

async function deleteRagDoc(id) {
    if (!confirm('Are you sure you want to delete this RAG document? All associated chunks and embeddings will be removed.')) return;

    try {
        await apiFetch(`/api/admin/rag/documents/${id}`, { method: 'DELETE' });
        loadRag();
    } catch (err) {
        alert('Failed to delete document: ' + err.message);
    }
}

function escapeHtml(str) {
    if (typeof OryxDomUtils !== 'undefined' && OryxDomUtils.escapeHtmlEntities) {
        return OryxDomUtils.escapeHtmlEntities(str);
    }
    const d = document.createElement('div');
    d.textContent = str == null ? '' : String(str);
    return d.innerHTML.replace(/"/g, '&quot;').replace(/'/g, '&#39;');
}

async function handleAdminAsk() {
    const appMode = document.getElementById('admin-scenario-mode-select')?.value || 'Regular';
    const domain = document.getElementById('admin-scenario-domain-select')?.value || null;
    const style = document.getElementById('admin-scenario-style-select')?.value || 'balanced';
    const question = document.getElementById('admin-scenario-query-input')?.value.trim();
    const outSec = document.getElementById('admin-scenario-result-section');
    const outEl = document.getElementById('admin-scenario-result-output');
    const btn = document.getElementById('admin-ask-btn');

    if (!question) return;
    if (btn) btn.disabled = true;

    try {
        const resp = await apiFetch('/api/scenario/ask', {
            method: 'POST',
            body: JSON.stringify({
                app_mode: appMode,
                domain: appMode === 'Scenario' ? domain : null,
                style: appMode === 'Regular' ? style : null,
                question
            })
        });
        if (outSec) outSec.style.display = 'block';
        if (outEl) outEl.textContent = resp?.output_text || 'No response.';
    } catch (err) {
        if (outSec) outSec.style.display = 'block';
        if (outEl) outEl.textContent = 'Query failed: ' + err.message;
    } finally {
        if (btn) btn.disabled = false;
    }
}

// Expose functions called by HTML onclick handlers
window.loadFeedback = loadFeedback;
window.openEditModal = openEditModal;
window.deleteUser = deleteUser;
window.deleteRagDoc = deleteRagDoc;
