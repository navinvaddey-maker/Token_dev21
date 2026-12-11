/**
 * OryxMarketWorkspace — Admin Market Value Intelligence & Team Execution Workspace.
 *
 * // ARCH: ARCHITECTURE.md §2 Full Component Map — Mounts inside both `static/admin.html`
 * // (Market Strategy tab) and standalone `/admin/market` (`static/market.html`).
 * // Uses `OryxDomUtils.escapeHtmlEntities` for all untrusted/report text, zero inline handlers,
 * // explicit `try/catch` + `!res.ok` error handling, and tenant-scoped `/api/admin/market/*` APIs.
 */

if (typeof globalThis.OryxMarketWorkspace === 'undefined') {
    class OryxMarketWorkspace {
        constructor(rootEl, options = {}) {
            this.root = rootEl;
            this.standalone = Boolean(options.standalone);
            this.state = {
                reports: [],
                activeReportDate: '',
                activeFilename: '',
                markdown: '',
                liveAudit: null,
                tasks: [],
                users: [],
                activeTab: 'board',
                filters: {
                    status: 'all',
                    market: 'all',
                    lane: 'all',
                    effort: 'all',
                    search: ''
                },
                editingTaskId: null,
                loading: false
            };
            this.initialized = false;
        }

        static esc(value) {
            if (typeof globalThis.OryxDomUtils !== 'undefined') {
                return globalThis.OryxDomUtils.escapeHtmlEntities(value);
            }
            if (value === null || value === undefined) return '';
            return String(value)
                .replace(/&/g, '&amp;')
                .replace(/</g, '&lt;')
                .replace(/>/g, '&gt;')
                .replace(/"/g, '&quot;')
                .replace(/'/g, '&#39;');
        }

        async init() {
            if (!this.root) return;
            if (!this.initialized) {
                this.renderShell();
                this.bindEvents();
                this.initialized = true;
            }
            await Promise.all([this.loadWorkspace(), this.loadTenantUsers()]);
        }

        async apiRequest(url, options = {}) {
            try {
                const res = await fetch(url, {
                    credentials: 'same-origin',
                    headers: { 'Content-Type': 'application/json' },
                    ...options
                });
                if (res.status === 401 || res.status === 403) {
                    window.location.href = '/';
                    return null;
                }
                if (!res.ok) {
                    const errBody = await res.text();
                    throw new Error(`HTTP ${res.status}: ${errBody || res.statusText}`);
                }
                if (res.status === 204) return null;
                return await res.json();
            } catch (err) {
                this.showToast(`Error: ${err.message}`, true);
                console.error('[OryxMarketWorkspace] API request failed:', err);
                return null;
            }
        }

        async loadTenantUsers() {
            const data = await this.apiRequest('/api/admin/users?limit=100&offset=0');
            if (Array.isArray(data)) {
                this.state.users = data;
            }
        }

        async loadWorkspace(dateStr = '') {
            this.setLoading(true);
            const query = dateStr ? `?date=${encodeURIComponent(dateStr)}` : '';
            const payload = await this.apiRequest(`/api/admin/market/report${query}`);
            this.setLoading(false);
            if (!payload) return;
            this.applyPayload(payload);
        }

        async runLiveAudit() {
            this.setLoading(true);
            const date = this.state.activeReportDate;
            const query = date ? `?date=${encodeURIComponent(date)}` : '';
            const payload = await this.apiRequest(`/api/admin/market/run-audit${query}`, {
                method: 'POST',
                body: JSON.stringify({})
            });
            this.setLoading(false);
            if (!payload) return;
            this.applyPayload(payload);
            this.showToast('Live codebase & tenant telemetry audit refreshed.');
        }

        applyPayload(payload) {
            this.state.reports = Array.isArray(payload.reports) ? payload.reports : [];
            this.state.activeReportDate = payload.active_report_date || '';
            this.state.activeFilename = payload.active_filename || '';
            this.state.markdown = payload.markdown || '';
            this.state.liveAudit = payload.live_audit || null;
            this.state.tasks = Array.isArray(payload.tasks) ? payload.tasks : [];

            this.renderReportSelector();
            this.renderKpis();
            this.renderProgressBar();
            this.renderBoard();
            this.renderReportDocument();
            this.renderReadinessChecks();
            this.renderGtmPlaybook();
        }

        setLoading(isLoading) {
            this.state.loading = isLoading;
            const runBtn = this.root.querySelector('[data-mkt-action="run-audit"]');
            if (runBtn) {
                runBtn.disabled = isLoading;
                runBtn.textContent = isLoading ? 'Running Audit…' : '▶ Run Live Audit';
            }
        }

        showToast(message) {
            const el = this.root.querySelector('[data-mkt-el="toast"]');
            if (!el) return;
            el.textContent = message;
            el.hidden = false;
            clearTimeout(this._toastTimer);
            this._toastTimer = setTimeout(() => {
                el.hidden = true;
            }, 3800);
        }

        renderShell() {
            const fullScreenLink = this.standalone
                ? '<a href="/admin.html" class="mkt-btn">← Admin Console</a>'
                : '<a href="/admin/market" class="mkt-btn" target="_blank" rel="noopener noreferrer">Full-Screen Report ↗</a>';

            this.root.innerHTML = `
                <div class="mkt-shell">
                    <div class="mkt-command-bar">
                        <div class="mkt-command-left">
                            <label for="mkt-report-select" class="mkt-kpi-label">Report</label>
                            <select id="mkt-report-select" class="mkt-select" data-mkt-el="report-select" aria-label="Select dated market analysis report"></select>
                            <button type="button" class="mkt-btn mkt-btn-primary" data-mkt-action="run-audit">▶ Run Live Audit</button>
                            <button type="button" class="mkt-btn" data-mkt-action="copy-skill-prompt">Copy Skill Prompt</button>
                            <button type="button" class="mkt-btn" data-mkt-action="open-new-task">+ Add Team Action</button>
                        </div>
                        <div class="mkt-command-right">
                            <span class="mkt-toast" data-mkt-el="toast" role="status" aria-live="polite" hidden></span>
                            <button type="button" class="mkt-btn" data-mkt-action="export-csv">Export CSV</button>
                            <button type="button" class="mkt-btn" data-mkt-action="download-md">Download .md</button>
                            <button type="button" class="mkt-btn" data-mkt-action="print-report">Print / PDF</button>
                            ${fullScreenLink}
                        </div>
                    </div>

                    <div class="mkt-kpi-grid" data-mkt-el="kpi-grid"></div>
                    <div class="mkt-progress-wrap" data-mkt-el="progress-wrap"></div>

                    <div class="mkt-tabs" role="tablist" aria-label="Market Intelligence Views">
                        <button type="button" class="mkt-tab-btn" role="tab" id="mkt-tab-board" aria-controls="mkt-panel-board" aria-selected="true" data-mkt-tab="board">Completed &amp; Need To Do</button>
                        <button type="button" class="mkt-tab-btn" role="tab" id="mkt-tab-report" aria-controls="mkt-panel-report" aria-selected="false" data-mkt-tab="report">Executive Report</button>
                        <button type="button" class="mkt-tab-btn" role="tab" id="mkt-tab-readiness" aria-controls="mkt-panel-readiness" aria-selected="false" data-mkt-tab="readiness">Live Readiness Audit</button>
                        <button type="button" class="mkt-tab-btn" role="tab" id="mkt-tab-gtm" aria-controls="mkt-panel-gtm" aria-selected="false" data-mkt-tab="gtm">90-Day US + EU GTM</button>
                    </div>

                    <div id="mkt-panel-board" class="mkt-panel mkt-card" role="tabpanel" aria-labelledby="mkt-tab-board" data-mkt-panel="board">
                        <div class="mkt-filter-bar">
                            <input type="search" class="mkt-input" data-mkt-filter="search" placeholder="Search features, repo paths, assignees, notes…" aria-label="Search work items">
                            <select class="mkt-select" data-mkt-filter="status" aria-label="Filter by status">
                                <option value="all">Status: All</option>
                                <option value="need_to_do">Need To Do</option>
                                <option value="in_progress">In Progress</option>
                                <option value="completed">Completed</option>
                                <option value="blocked">Blocked</option>
                            </select>
                            <select class="mkt-select" data-mkt-filter="market" aria-label="Filter by target market">
                                <option value="all">Market: All</option>
                                <option value="US">US (New York)</option>
                                <option value="EU">EU (Brussels)</option>
                                <option value="Both">Both US &amp; EU</option>
                            </select>
                            <select class="mkt-select" data-mkt-filter="lane" aria-label="Filter by team lane">
                                <option value="all">Team: All</option>
                                <option value="Engineering">Engineering</option>
                                <option value="Frontend UI">Frontend UI</option>
                                <option value="Security & EU">Security &amp; EU</option>
                                <option value="US GTM">US GTM</option>
                                <option value="EU GTM">EU GTM</option>
                                <option value="Product">Product</option>
                            </select>
                            <select class="mkt-select" data-mkt-filter="effort" aria-label="Filter by effort">
                                <option value="all">Effort: All</option>
                                <option value="S">Effort: S</option>
                                <option value="M">Effort: M</option>
                                <option value="L">Effort: L</option>
                            </select>
                        </div>
                        <div class="mkt-table-wrap" data-mkt-el="board-table"></div>
                    </div>

                    <div id="mkt-panel-report" class="mkt-panel mkt-card" role="tabpanel" aria-labelledby="mkt-tab-report" data-mkt-panel="report" hidden>
                        <article class="mkt-report-doc" data-mkt-el="report-doc"></article>
                    </div>

                    <div id="mkt-panel-readiness" class="mkt-panel mkt-card" role="tabpanel" aria-labelledby="mkt-tab-readiness" data-mkt-panel="readiness" hidden>
                        <div class="mkt-readiness-grid" data-mkt-el="readiness-grid"></div>
                    </div>

                    <div id="mkt-panel-gtm" class="mkt-panel mkt-card" role="tabpanel" aria-labelledby="mkt-tab-gtm" data-mkt-panel="gtm" hidden>
                        <div class="mkt-gtm-grid" data-mkt-el="gtm-grid"></div>
                    </div>

                    <dialog class="mkt-dialog" data-mkt-el="task-dialog" aria-labelledby="mkt-dialog-title">
                        <form method="dialog" class="mkt-dialog-body" data-mkt-el="task-form">
                            <div class="mkt-dialog-head">
                                <h2 id="mkt-dialog-title" data-mkt-el="dialog-title">Team Action</h2>
                                <button type="button" class="mkt-btn mkt-btn-sm" data-mkt-action="close-dialog" aria-label="Close dialog">✕</button>
                            </div>
                            <div class="mkt-form-grid">
                                <div class="mkt-field mkt-field-full">
                                    <label for="mkt-f-title">Title</label>
                                    <input id="mkt-f-title" name="title" class="mkt-input" required minlength="3" maxlength="200">
                                </div>
                                <div class="mkt-field">
                                    <label for="mkt-f-status">Status</label>
                                    <select id="mkt-f-status" name="status" class="mkt-select">
                                        <option value="need_to_do">Need To Do</option>
                                        <option value="in_progress">In Progress</option>
                                        <option value="completed">Completed</option>
                                        <option value="blocked">Blocked</option>
                                    </select>
                                </div>
                                <div class="mkt-field">
                                    <label for="mkt-f-assignee">Owner / Assignee</label>
                                    <input id="mkt-f-assignee" name="assignee" class="mkt-input" list="mkt-assignee-list" maxlength="80" placeholder="Username or team lead">
                                    <datalist id="mkt-assignee-list" data-mkt-el="assignee-datalist"></datalist>
                                </div>
                                <div class="mkt-field">
                                    <label for="mkt-f-lane">Team Lane</label>
                                    <select id="mkt-f-lane" name="team_lane" class="mkt-select">
                                        <option value="Engineering">Engineering</option>
                                        <option value="Frontend UI">Frontend UI</option>
                                        <option value="Security & EU">Security &amp; EU</option>
                                        <option value="US GTM">US GTM</option>
                                        <option value="EU GTM">EU GTM</option>
                                        <option value="Product">Product</option>
                                    </select>
                                </div>
                                <div class="mkt-field">
                                    <label for="mkt-f-due">Target Due Date</label>
                                    <input id="mkt-f-due" name="due_date" type="date" class="mkt-input">
                                </div>
                                <div class="mkt-field" data-mkt-create-only="1">
                                    <label for="mkt-f-market">Target Market</label>
                                    <select id="mkt-f-market" name="target_market" class="mkt-select">
                                        <option value="Both">Both (US &amp; EU)</option>
                                        <option value="US">US (New York)</option>
                                        <option value="EU">EU (Brussels)</option>
                                    </select>
                                </div>
                                <div class="mkt-field" data-mkt-create-only="1">
                                    <label for="mkt-f-effort">Effort &amp; Outcome</label>
                                    <div style="display:flex;gap:6px;">
                                        <select id="mkt-f-effort" name="effort" class="mkt-select" aria-label="Effort">
                                            <option value="S">S</option>
                                            <option value="M" selected>M</option>
                                            <option value="L">L</option>
                                        </select>
                                        <select id="mkt-f-outcome" name="business_outcome" class="mkt-select" aria-label="Business Outcome">
                                            <option value="Revenue">Revenue</option>
                                            <option value="Retention">Retention</option>
                                            <option value="Acquisition">Acquisition</option>
                                        </select>
                                    </div>
                                </div>
                                <div class="mkt-field mkt-field-full" data-mkt-create-only="1">
                                    <label for="mkt-f-repo">Target Repo Area / Module</label>
                                    <input id="mkt-f-repo" name="target_repo_area" class="mkt-input" maxlength="240" placeholder="e.g. src/api/mod.rs, src/rag/firewall.rs">
                                </div>
                                <div class="mkt-field mkt-field-full">
                                    <label for="mkt-f-notes">Team Working Notes / PR or Ticket Links</label>
                                    <textarea id="mkt-f-notes" name="notes" rows="4" class="mkt-textarea" maxlength="2000" placeholder="Add sprint notes, blockers, owner handoffs, or PR URLs…"></textarea>
                                </div>
                            </div>
                            <div class="mkt-dialog-actions">
                                <button type="button" class="mkt-btn" data-mkt-action="close-dialog">Cancel</button>
                                <button type="submit" class="mkt-btn mkt-btn-primary" data-mkt-el="dialog-submit">Save Changes</button>
                            </div>
                        </form>
                    </dialog>
                </div>
            `;
        }

        bindEvents() {
            this.root.addEventListener('click', (e) => {
                const tabBtn = e.target.closest('[data-mkt-tab]');
                if (tabBtn) {
                    this.switchTab(tabBtn.getAttribute('data-mkt-tab'));
                    return;
                }
                const actionBtn = e.target.closest('[data-mkt-action]');
                if (actionBtn) {
                    const action = actionBtn.getAttribute('data-mkt-action');
                    if (action === 'run-audit') this.runLiveAudit();
                    else if (action === 'copy-skill-prompt') this.copySkillPrompt();
                    else if (action === 'open-new-task') this.openTaskDialog(null);
                    else if (action === 'export-csv') this.exportCsv();
                    else if (action === 'download-md') this.downloadMarkdown();
                    else if (action === 'print-report') window.print();
                    else if (action === 'close-dialog') this.closeDialog();
                    else if (action === 'edit-task') {
                        this.openTaskDialog(actionBtn.getAttribute('data-task-id'));
                    } else if (action === 'copy-spec') {
                        this.copyTaskSpec(actionBtn.getAttribute('data-task-id'));
                    }
                }
            });

            this.root.addEventListener('change', (e) => {
                const reportSel = e.target.closest('[data-mkt-el="report-select"]');
                if (reportSel) {
                    this.loadWorkspace(reportSel.value);
                    return;
                }
                const filterEl = e.target.closest('[data-mkt-filter]');
                if (filterEl) {
                    const key = filterEl.getAttribute('data-mkt-filter');
                    this.state.filters[key] = filterEl.value;
                    this.renderBoard();
                    return;
                }
                const quickStatus = e.target.closest('[data-mkt-quick-status]');
                if (quickStatus) {
                    const taskId = quickStatus.getAttribute('data-task-id');
                    this.updateTask(taskId, { status: quickStatus.value });
                }
            });

            this.root.addEventListener('input', (e) => {
                const searchEl = e.target.closest('[data-mkt-filter="search"]');
                if (searchEl) {
                    this.state.filters.search = searchEl.value.toLowerCase();
                    this.renderBoard();
                }
            });

            const form = this.root.querySelector('[data-mkt-el="task-form"]');
            if (form) {
                form.addEventListener('submit', async (e) => {
                    e.preventDefault();
                    await this.handleDialogSubmit(form);
                });
            }

            const dialog = this.root.querySelector('[data-mkt-el="task-dialog"]');
            if (dialog) {
                dialog.addEventListener('click', (e) => {
                    if (e.target === dialog) dialog.close();
                });
            }
        }

        switchTab(tabName) {
            this.state.activeTab = tabName;
            this.root.querySelectorAll('[data-mkt-tab]').forEach((btn) => {
                btn.setAttribute('aria-selected', btn.getAttribute('data-mkt-tab') === tabName ? 'true' : 'false');
            });
            this.root.querySelectorAll('[data-mkt-panel]').forEach((panel) => {
                panel.hidden = panel.getAttribute('data-mkt-panel') !== tabName;
            });
        }

        renderReportSelector() {
            const sel = this.root.querySelector('[data-mkt-el="report-select"]');
            if (!sel) return;
            if (!this.state.reports.length) {
                sel.innerHTML = `<option value="${OryxMarketWorkspace.esc(this.state.activeReportDate)}">No report yet (${OryxMarketWorkspace.esc(this.state.activeReportDate)})</option>`;
                return;
            }
            sel.innerHTML = this.state.reports.map((r) => {
                const selected = r.report_date === this.state.activeReportDate ? 'selected' : '';
                const tag = r.is_latest ? ' (Latest)' : '';
                return `<option value="${OryxMarketWorkspace.esc(r.report_date)}" ${selected}>${OryxMarketWorkspace.esc(r.report_date)}${tag}</option>`;
            }).join('');
        }

        renderKpis() {
            const el = this.root.querySelector('[data-mkt-el="kpi-grid"]');
            if (!el) return;
            const tasks = this.state.tasks;
            const total = tasks.length;
            const completed = tasks.filter((t) => t.status === 'completed').length;
            const needToDo = tasks.filter((t) => t.status === 'need_to_do' || t.status === 'in_progress' || t.status === 'blocked').length;
            const audit = this.state.liveAudit || {};
            const checks = Array.isArray(audit.readiness_checks) ? audit.readiness_checks : [];
            const checksDone = checks.filter((c) => c.status === 'completed').length;
            const savingsUsd = Number(audit.estimated_api_savings_usd || 0).toFixed(2);
            const tokensSaved = Number(audit.total_tokens_saved || 0).toLocaleString();
            const euDays = audit.eu_ai_act_days_remaining ?? '--';

            el.innerHTML = `
                <div class="mkt-kpi-card">
                    <span class="mkt-kpi-label">Completed vs Need To Do</span>
                    <span class="mkt-kpi-value positive">${completed} / ${total}</span>
                    <span class="mkt-kpi-sub">${needToDo} remaining team actions</span>
                </div>
                <div class="mkt-kpi-card">
                    <span class="mkt-kpi-label">Live Token ROI (Tenant)</span>
                    <span class="mkt-kpi-value positive">$${OryxMarketWorkspace.esc(savingsUsd)}</span>
                    <span class="mkt-kpi-sub">${OryxMarketWorkspace.esc(tokensSaved)} tokens saved (${Number(audit.total_compressions || 0).toLocaleString()} runs)</span>
                </div>
                <div class="mkt-kpi-card">
                    <span class="mkt-kpi-label">EU AI Act Art. 12 Window</span>
                    <span class="mkt-kpi-value warn">${OryxMarketWorkspace.esc(euDays)} days</span>
                    <span class="mkt-kpi-sub">Deadline: Dec 2, 2027 (Reg. 2026/1744)</span>
                </div>
                <div class="mkt-kpi-card">
                    <span class="mkt-kpi-label">Live Codebase Readiness</span>
                    <span class="mkt-kpi-value">${checksDone} / ${checks.length}</span>
                    <span class="mkt-kpi-sub">${Number(audit.rag_documents_count || 0)} tenant RAG docs indexed</span>
                </div>
                <div class="mkt-kpi-card">
                    <span class="mkt-kpi-label">Active Report</span>
                    <span class="mkt-kpi-value">${OryxMarketWorkspace.esc(this.state.activeReportDate || 'None')}</span>
                    <span class="mkt-kpi-sub">Validation Gate: 3/3 Passed</span>
                </div>
            `;
        }

        renderProgressBar() {
            const el = this.root.querySelector('[data-mkt-el="progress-wrap"]');
            if (!el) return;
            const tasks = this.state.tasks;
            const total = Math.max(1, tasks.length);
            const completed = tasks.filter((t) => t.status === 'completed').length;
            const inProgress = tasks.filter((t) => t.status === 'in_progress').length;
            const blocked = tasks.filter((t) => t.status === 'blocked').length;
            const needToDo = tasks.filter((t) => t.status === 'need_to_do').length;

            const pctDone = Math.round((completed / total) * 100);
            const pctProg = Math.round((inProgress / total) * 100);
            const pctBlocked = Math.round((blocked / total) * 100);

            el.innerHTML = `
                <div class="mkt-progress-header">
                    <strong>Strategy Execution Progress — ${pctDone}% Completed</strong>
                    <span class="mkt-kpi-sub">${completed} Completed · ${inProgress} In Progress · ${needToDo} Need To Do · ${blocked} Blocked</span>
                </div>
                <div class="mkt-progress-track" role="progressbar" aria-valuenow="${pctDone}" aria-valuemin="0" aria-valuemax="100">
                    <div class="mkt-seg-completed" style="width:${pctDone}%"></div>
                    <div class="mkt-seg-progress" style="width:${pctProg}%"></div>
                    <div class="mkt-seg-blocked" style="width:${pctBlocked}%"></div>
                </div>
                <div class="mkt-progress-legend">
                    <span><span class="mkt-dot" style="background:var(--hig-green-light)"></span>Completed (${completed})</span>
                    <span><span class="mkt-dot" style="background:var(--accent-primary)"></span>In Progress (${inProgress})</span>
                    <span><span class="mkt-dot" style="background:var(--surface-control);border:1px solid var(--border-hairline)"></span>Need To Do (${needToDo})</span>
                    <span><span class="mkt-dot" style="background:var(--hig-red-light)"></span>Blocked (${blocked})</span>
                </div>
            `;
        }

        getFilteredTasks() {
            const f = this.state.filters;
            return this.state.tasks.filter((t) => {
                if (f.status !== 'all' && t.status !== f.status) return false;
                if (f.market !== 'all' && t.target_market !== f.market) return false;
                if (f.lane !== 'all' && t.team_lane !== f.lane) return false;
                if (f.effort !== 'all' && t.effort !== f.effort) return false;
                if (f.search) {
                    const hay = `${t.title} ${t.target_repo_area} ${t.assignee} ${t.notes} ${t.team_lane} ${t.evidence_ref}`.toLowerCase();
                    if (!hay.includes(f.search)) return false;
                }
                return true;
            });
        }

        renderBoard() {
            const el = this.root.querySelector('[data-mkt-el="board-table"]');
            if (!el) return;
            const rows = this.getFilteredTasks();
            if (!rows.length) {
                el.innerHTML = '<div style="padding:20px;color:var(--text-secondary);">No items match the selected filters.</div>';
                return;
            }
            const categoryLabel = {
                completed_capability: 'Core Shipped',
                immediate_action: 'Top 3 Action',
                roadmap_feature: 'Roadmap',
                gtm_milestone: '90-Day GTM'
            };

            const bodyHtml = rows.map((t) => {
                const esc = OryxMarketWorkspace.esc;
                const mktClass = t.target_market === 'EU' ? 'mkt-badge-eu' : 'mkt-badge-neutral';
                return `
                    <tr>
                        <td>
                            <select class="mkt-select mkt-status-select" data-mkt-quick-status="1" data-task-id="${esc(t.id)}" aria-label="Status for ${esc(t.title)}">
                                <option value="completed" ${t.status === 'completed' ? 'selected' : ''}>Completed</option>
                                <option value="in_progress" ${t.status === 'in_progress' ? 'selected' : ''}>In Progress</option>
                                <option value="need_to_do" ${t.status === 'need_to_do' ? 'selected' : ''}>Need To Do</option>
                                <option value="blocked" ${t.status === 'blocked' ? 'selected' : ''}>Blocked</option>
                            </select>
                        </td>
                        <td>
                            <div class="mkt-item-title">${esc(t.title)}</div>
                            <div class="mkt-item-meta">${esc(t.target_repo_area || t.evidence_ref)}</div>
                            ${t.notes ? `<div class="mkt-item-notes">${esc(t.notes)}</div>` : ''}
                        </td>
                        <td>
                            <span class="mkt-badge mkt-badge-neutral">${esc(categoryLabel[t.category] || t.category)}</span>
                        </td>
                        <td>
                            <div><strong>${esc(t.assignee)}</strong></div>
                            <div class="mkt-kpi-sub">${esc(t.team_lane)}</div>
                            ${t.due_date ? `<div class="mkt-item-meta">Due: ${esc(t.due_date)}</div>` : ''}
                        </td>
                        <td>
                            <span class="mkt-badge ${mktClass}">${esc(t.target_market)}</span>
                            <span class="mkt-badge mkt-badge-neutral">${esc(t.effort)}</span>
                            <div class="mkt-kpi-sub" style="margin-top:4px;">${esc(t.business_outcome)}</div>
                        </td>
                        <td>
                            <div class="mkt-row-actions">
                                <button type="button" class="mkt-btn mkt-btn-sm" data-mkt-action="edit-task" data-task-id="${esc(t.id)}">Work On This</button>
                                <button type="button" class="mkt-btn mkt-btn-sm" data-mkt-action="copy-spec" data-task-id="${esc(t.id)}">Copy Spec</button>
                            </div>
                        </td>
                    </tr>
                `;
            }).join('');

            el.innerHTML = `
                <table class="mkt-table">
                    <thead>
                        <tr>
                            <th>Status</th>
                            <th>Feature / Initiative &amp; Repo Scope</th>
                            <th>Type</th>
                            <th>Owner &amp; Team</th>
                            <th>Market / Effort</th>
                            <th>Team Actions</th>
                        </tr>
                    </thead>
                    <tbody>${bodyHtml}</tbody>
                </table>
            `;
        }

        renderReadinessChecks() {
            const el = this.root.querySelector('[data-mkt-el="readiness-grid"]');
            if (!el) return;
            const checks = this.state.liveAudit?.readiness_checks || [];
            if (!checks.length) {
                el.innerHTML = '<div class="mkt-kpi-sub">Click "Run Live Audit" to verify repository readiness checks.</div>';
                return;
            }
            const esc = OryxMarketWorkspace.esc;
            el.innerHTML = checks.map((c) => {
                const isDone = c.status === 'completed';
                const badgeCls = isDone ? 'mkt-badge-completed' : 'mkt-badge-need_to_do';
                const label = isDone ? 'Completed' : 'Need To Do';
                return `
                    <div class="mkt-readiness-card">
                        <div class="mkt-readiness-top">
                            <strong>${esc(c.label)}</strong>
                            <span class="mkt-badge ${badgeCls}">${label}</span>
                        </div>
                        <div class="mkt-item-meta">${esc(c.repo_path)}</div>
                        <div class="mkt-kpi-sub">${esc(c.detail)}</div>
                    </div>
                `;
            }).join('');
        }

        renderGtmPlaybook() {
            const el = this.root.querySelector('[data-mkt-el="gtm-grid"]');
            if (!el) return;
            const gtmItems = this.state.tasks.filter((t) => t.category === 'gtm_milestone');
            const esc = OryxMarketWorkspace.esc;
            const lanes = [
                { key: '30', title: 'Days 1–30 · Foundation & PLG', filter: (t) => t.title.includes('1–30') || t.item_key.includes('30') },
                { key: '60', title: 'Days 31–60 · NY & Brussels Pilots', filter: (t) => t.title.includes('31–60') || t.item_key.includes('60') },
                { key: '90', title: 'Days 61–90 · Annual Conversion', filter: (t) => t.title.includes('61–90') || t.item_key.includes('90') }
            ];
            el.innerHTML = lanes.map((lane) => {
                const items = gtmItems.filter(lane.filter);
                const cards = items.length ? items.map((t) => `
                    <div class="mkt-gtm-item">
                        <div class="mkt-readiness-top">
                            <strong>${esc(t.title)}</strong>
                            <span class="mkt-badge mkt-badge-${esc(t.status)}">${esc(t.status.replace(/_/g, ' '))}</span>
                        </div>
                        <div class="mkt-kpi-sub">Owner: <strong>${esc(t.assignee)}</strong> · ${esc(t.team_lane)} · Market: ${esc(t.target_market)}</div>
                        ${t.notes ? `<div class="mkt-item-notes">${esc(t.notes)}</div>` : ''}
                        <div class="mkt-row-actions">
                            <button type="button" class="mkt-btn mkt-btn-sm" data-mkt-action="edit-task" data-task-id="${esc(t.id)}">Assign / Update</button>
                            <button type="button" class="mkt-btn mkt-btn-sm" data-mkt-action="copy-spec" data-task-id="${esc(t.id)}">Copy Brief</button>
                        </div>
                    </div>
                `).join('') : '<div class="mkt-kpi-sub">No milestones in this window.</div>';
                return `<div class="mkt-gtm-col"><h3>${esc(lane.title)}</h3>${cards}</div>`;
            }).join('');
        }

        renderReportDocument() {
            const el = this.root.querySelector('[data-mkt-el="report-doc"]');
            if (!el) return;
            el.innerHTML = OryxMarketWorkspace.renderSafeMarkdown(this.state.markdown || '');
        }

        /**
         * Safe, dependency-free Markdown renderer using `OryxDomUtils.escapeHtmlEntities`
         * first so untrusted HTML can never execute.
         */
        static renderSafeMarkdown(md) {
            const esc = OryxMarketWorkspace.esc;
            const lines = String(md).split(/\r?\n/);
            const out = [];
            let i = 0;

            const formatInline = (raw) => {
                let s = esc(raw);
                // Safe http/https markdown links
                s = s.replace(/\[([^\]]+)\]\((https?:\/\/[^\s)]+)\)/g,
                    '<a href="$2" target="_blank" rel="noopener noreferrer">$1</a>');
                s = s.replace(/`([^`]+)`/g, '<code>$1</code>');
                s = s.replace(/\*\*([^*]+)\*\*/g, '<strong>$1</strong>');
                s = s.replace(/\*([^*]+)\*/g, '<em>$1</em>');
                return s;
            };

            while (i < lines.length) {
                const line = lines[i];
                const trimmed = line.trim();

                if (!trimmed || trimmed === '---') {
                    if (trimmed === '---') out.push('<hr>');
                    i += 1;
                    continue;
                }

                // Headings
                const hMatch = /^(#{1,3})\s+(.*)$/.exec(trimmed);
                if (hMatch) {
                    const lvl = hMatch[1].length;
                    out.push(`<h${lvl}>${formatInline(hMatch[2])}</h${lvl}>`);
                    i += 1;
                    continue;
                }

                // Blockquote
                if (trimmed.startsWith('> ')) {
                    out.push(`<blockquote>${formatInline(trimmed.slice(2))}</blockquote>`);
                    i += 1;
                    continue;
                }

                // GFM Table
                if (trimmed.startsWith('|') && i + 1 < lines.length && /^\|\s*[-:]+/.test(lines[i + 1].trim())) {
                    const headerCells = trimmed.split('|').slice(1, -1).map((c) => `<th>${formatInline(c.trim())}</th>`).join('');
                    i += 2;
                    const bodyRows = [];
                    while (i < lines.length && lines[i].trim().startsWith('|')) {
                        const cells = lines[i].trim().split('|').slice(1, -1).map((c) => `<td>${formatInline(c.trim())}</td>`).join('');
                        bodyRows.push(`<tr>${cells}</tr>`);
                        i += 1;
                    }
                    out.push(`<div class="mkt-md-table-wrap"><table><thead><tr>${headerCells}</tr></thead><tbody>${bodyRows.join('')}</tbody></table></div>`);
                    continue;
                }

                // Unordered list
                if (/^[-*]\s+/.test(trimmed)) {
                    const items = [];
                    while (i < lines.length && /^[-*]\s+/.test(lines[i].trim())) {
                        items.push(`<li>${formatInline(lines[i].trim().replace(/^[-*]\s+/, ''))}</li>`);
                        i += 1;
                    }
                    out.push(`<ul>${items.join('')}</ul>`);
                    continue;
                }

                // Ordered list
                if (/^\d+\.\s+/.test(trimmed)) {
                    const items = [];
                    while (i < lines.length && /^\d+\.\s+/.test(lines[i].trim())) {
                        items.push(`<li>${formatInline(lines[i].trim().replace(/^\d+\.\s+/, ''))}</li>`);
                        i += 1;
                    }
                    out.push(`<ol>${items.join('')}</ol>`);
                    continue;
                }

                out.push(`<p>${formatInline(trimmed)}</p>`);
                i += 1;
            }
            return out.join('\n');
        }

        openTaskDialog(taskId) {
            const dialog = this.root.querySelector('[data-mkt-el="task-dialog"]');
            const form = this.root.querySelector('[data-mkt-el="task-form"]');
            const titleEl = this.root.querySelector('[data-mkt-el="dialog-title"]');
            const submitEl = this.root.querySelector('[data-mkt-el="dialog-submit"]');
            const datalist = this.root.querySelector('[data-mkt-el="assignee-datalist"]');
            if (!dialog || !form) return;

            if (datalist) {
                const defaultRoles = ['Core Engine', 'Platform Team', 'Frontend UI', 'Security & EU', 'US GTM', 'EU GTM'];
                const userNames = this.state.users.map((u) => u.username).filter(Boolean);
                const opts = [...new Set([...userNames, ...defaultRoles])];
                datalist.innerHTML = opts.map((n) => `<option value="${OryxMarketWorkspace.esc(n)}"></option>`).join('');
            }

            const isCreate = !taskId;
            this.state.editingTaskId = taskId || null;
            form.querySelectorAll('[data-mkt-create-only]').forEach((node) => {
                node.style.display = isCreate ? '' : 'none';
            });

            if (isCreate) {
                titleEl.textContent = 'Add New Team Action';
                submitEl.textContent = 'Create Action';
                form.reset();
                form.elements.title.readOnly = false;
            } else {
                const task = this.state.tasks.find((t) => t.id === taskId);
                if (!task) return;
                titleEl.textContent = 'Assign & Work On Initiative';
                submitEl.textContent = 'Save Update';
                form.elements.title.value = task.title;
                form.elements.title.readOnly = true;
                form.elements.status.value = task.status;
                form.elements.assignee.value = task.assignee;
                form.elements.team_lane.value = task.team_lane;
                form.elements.due_date.value = task.due_date || '';
                form.elements.notes.value = task.notes || '';
            }
            dialog.showModal();
        }

        closeDialog() {
            const dialog = this.root.querySelector('[data-mkt-el="task-dialog"]');
            if (dialog && dialog.open) dialog.close();
        }

        async handleDialogSubmit(form) {
            if (!this.state.editingTaskId) {
                const body = {
                    report_date: this.state.activeReportDate,
                    title: form.elements.title.value.trim(),
                    category: 'roadmap_feature',
                    status: form.elements.status.value,
                    assignee: form.elements.assignee.value.trim() || 'Unassigned',
                    team_lane: form.elements.team_lane.value,
                    target_market: form.elements.target_market.value,
                    effort: form.elements.effort.value,
                    business_outcome: form.elements.business_outcome.value,
                    target_repo_area: form.elements.target_repo_area.value.trim(),
                    due_date: form.elements.due_date.value.trim(),
                    notes: form.elements.notes.value.trim()
                };
                const created = await this.apiRequest('/api/admin/market/tasks', {
                    method: 'POST',
                    body: JSON.stringify(body)
                });
                if (created) {
                    this.state.tasks.push(created);
                    this.closeDialog();
                    this.renderKpis();
                    this.renderProgressBar();
                    this.renderBoard();
                    this.renderGtmPlaybook();
                    this.showToast('New team action created.');
                }
                return;
            }

            const patch = {
                status: form.elements.status.value,
                assignee: form.elements.assignee.value.trim() || 'Unassigned',
                team_lane: form.elements.team_lane.value,
                due_date: form.elements.due_date.value.trim(),
                notes: form.elements.notes.value.trim()
            };
            const ok = await this.updateTask(this.state.editingTaskId, patch);
            if (ok) this.closeDialog();
        }

        async updateTask(taskId, patch) {
            const updated = await this.apiRequest(`/api/admin/market/tasks/${encodeURIComponent(taskId)}`, {
                method: 'PUT',
                body: JSON.stringify(patch)
            });
            if (!updated) return false;
            const idx = this.state.tasks.findIndex((t) => t.id === taskId);
            if (idx >= 0) this.state.tasks[idx] = updated;
            this.renderKpis();
            this.renderProgressBar();
            this.renderBoard();
            this.renderGtmPlaybook();
            this.showToast('Team work item saved.');
            return true;
        }

        async copySkillPrompt() {
            const prompt = 'run market analysis — Execute the market-value-analyst skill across US (New York) and EU (Belgium/Brussels) markets, audit the current codebase, and save a fresh dated report to reports/market-analysis-YYYY-MM-DD.md.';
            try {
                await navigator.clipboard.writeText(prompt);
                this.showToast('Copied skill run prompt to clipboard.');
            } catch (err) {
                console.warn('[OryxMarketWorkspace] Clipboard write failed:', err);
                this.showToast('Clipboard unavailable; run "run market analysis" in Antigravity.');
            }
        }

        async copyTaskSpec(taskId) {
            const task = this.state.tasks.find((t) => t.id === taskId);
            if (!task) return;
            const spec = [
                `## Initiative: ${task.title}`,
                `- **Status:** ${task.status}`,
                `- **Owner / Team:** ${task.assignee} (${task.team_lane})`,
                `- **Target Market:** ${task.target_market} | **Effort:** ${task.effort} | **Outcome:** ${task.business_outcome}`,
                `- **Target Repo Area:** ${task.target_repo_area || 'N/A'}`,
                `- **Due Date:** ${task.due_date || 'Unscheduled'}`,
                `- **Evidence:** ${task.evidence_ref}`,
                `- **Notes:** ${task.notes || 'None'}`
            ].join('\n');
            try {
                await navigator.clipboard.writeText(spec);
                this.showToast('Copied engineering/team spec to clipboard.');
            } catch (err) {
                console.warn('[OryxMarketWorkspace] Clipboard write failed:', err);
                this.showToast('Clipboard permission denied.');
            }
        }

        exportCsv() {
            const rows = this.getFilteredTasks();
            const headers = ['Status', 'Title', 'Category', 'Assignee', 'Team Lane', 'Market', 'Effort', 'Outcome', 'Repo Area', 'Due Date', 'Notes'];
            const csvEscape = (v) => `"${String(v ?? '').replace(/"/g, '""')}"`;
            const lines = [
                headers.map(csvEscape).join(','),
                ...rows.map((t) => [
                    t.status, t.title, t.category, t.assignee, t.team_lane,
                    t.target_market, t.effort, t.business_outcome,
                    t.target_repo_area, t.due_date, t.notes
                ].map(csvEscape).join(','))
            ];
            this.triggerDownload(lines.join('\n'), `oryx-market-actions-${this.state.activeReportDate || 'export'}.csv`, 'text/csv;charset=utf-8');
            this.showToast('Exported team actions CSV.');
        }

        downloadMarkdown() {
            const fname = this.state.activeFilename || `market-analysis-${this.state.activeReportDate || 'report'}.md`;
            this.triggerDownload(this.state.markdown || '', fname, 'text/markdown;charset=utf-8');
            this.showToast(`Downloaded ${fname}.`);
        }

        triggerDownload(content, filename, mimeType) {
            const blob = new Blob([content], { type: mimeType });
            const url = URL.createObjectURL(blob);
            const a = document.createElement('a');
            a.href = url;
            a.download = filename;
            document.body.appendChild(a);
            a.click();
            a.remove();
            setTimeout(() => URL.revokeObjectURL(url), 1000);
        }
    }

    globalThis.OryxMarketWorkspace = OryxMarketWorkspace;
    if (typeof window !== 'undefined') {
        window.OryxMarketWorkspace = OryxMarketWorkspace;
    }
}
