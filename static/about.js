//! static/about.js — Interactive Dual-Persona About Us Controller for Oryx Studio
//! ARCH: Presentation & Local Companion (§1) — CSP-compliant event binding, accessible tabs,
//! reduced-motion awareness, SVG traceability overlay, and interactive Bento telemetry.

(() => {
    'use strict';

    const STORAGE_KEY = 'oryx_about_persona';

    const PERSONA_COPY = {
        everyday: {
            eyebrow: 'Oryx Studio · Clarity Without Guesswork',
            mission:
                'Turn messy everyday thoughts into clear, rule-locked briefs without losing a single budget limit or detail. Pair private on-device or cloud documents with verified receipts so every AI answer stays grounded in your real files.',
            status: 'Everyday Mode active — human-first walkthroughs with zero jargon.',
            ctaTitle: 'Turn your next prompt into a clear, verified brief',
            ctaSub: 'Start in the zero-auth sandbox or ask grounded questions across your private documents.',
            ctaPrimary: 'Try Oryx Studio Free'
        },
        builder: {
            eyebrow: 'ABOUT US · ORYX ARCHITECTURE',
            mission:
                'Compile noisy natural-language prompts through deterministic stages (-1..6B) into structured, budget-locked schemas with zero semantic drift. Ground every LLM claim via Hybrid Cloud/On-Device RAG and verifiable [F#] citations backed by deterministic grounding checks.',
            status: 'Builder Mode active — deterministic pipeline, hybrid RAG, and grounding architecture.',
            ctaTitle: 'Inspect the live compression & grounding pipeline',
            ctaSub: 'Run PipelineOrchestrator in the workbench or test Hybrid RAG against your own corpus.',
            ctaPrimary: 'Open Oryx Studio Workbench'
        }
    };

    const FORMAT_SNIPPETS = {
        markdown: {
            label: 'RENDER · Standard Markdown',
            code:
                '# ROLE: SENIOR AUTH & BROWSER DEBUGGER\n# TASK / INSTRUCTION:\nDiagnose 401 on /api/stats after Safari cookie clear\n# CONSTRAINTS:\n- [AVOID] Do not break Chrome auth flow'
        },
        xml: {
            label: 'RENDER · Claude XML',
            code:
                '<role>SENIOR AUTH & BROWSER DEBUGGER</role>\n<task>Diagnose 401 unauthorized on /api/stats after Safari cookie clear</task>\n<constraints>\n- [AVOID] Preserve Chrome auth flow\n</constraints>\n<grounding_facts trust="untrusted">[F1] ...</grounding_facts>'
        },
        minimal: {
            label: 'RENDER · Reasoning Minimal',
            code:
                '# ROLE: SENIOR AUTH & BROWSER DEBUGGER\n# TASK / INSTRUCTION:\nDiagnose 401 on /api/stats after Safari cookie clear\n# CONSTRAINTS:\n- [AVOID] Keep Chrome auth working'
        }
    };

    const RECEIPTS = {
        f1: {
            doc: 'SaaS_Vendor_Agreement.pdf · Page 4',
            sub: 'Verified Match · Exact line found in source',
            badge: 'Verified',
            exact: '"Auto-renews annually unless cancelled 60 days prior"',
            secondary: 'Checked against user draft: 0 unverified numbers.'
        },
        f2: {
            doc: 'Term_Sheet_v2.pdf · Page 2 (vs Agreement p.4)',
            sub: 'Verify Reply Conflict · Notice period mismatch flagged',
            badge: 'Conflict Caught',
            exact: '"Draft assumes 30-day exit notice; signed agreement requires 60 days prior"',
            secondary: 'Verify Reply stopped unverified 30-day date from passing silently.'
        }
    };

    const GROUNDING_REPORTS = {
        f1: 'status: FOUND · cited_facts: ["F1"] · support_score: 0.94 · grounding_score: 0.94',
        f2: 'status: PARTIAL_MATCH · cited_facts: ["F2"] · support_score: 0.72 · grounding_score: 0.83'
    };

    const RADAR_NODES = [
        { id: 'minilm', label: 'all-MiniLM-L6-v2 (384-dim)', x: 76, y: 50, dotId: 'radar-dot-minilm', baseCosine: 0.918 },
        { id: 'bm25', label: 'BM25 RRF (k=60.0)', x: 168, y: 48, dotId: 'radar-dot-bm25', baseCosine: 0.874 },
        { id: 'sibling', label: '±1 Sibling Chunk Window', x: 152, y: 122, dotId: 'radar-dot-sibling', baseCosine: 0.842 }
    ];

    /**
     * Safely reads URL mode override or localStorage persona preference.
     *
     * # Returns
     * `'everyday'` or `'builder'`.
     */
    function resolveInitialPersona() {
        try {
            const params = new URLSearchParams(window.location.search);
            const urlMode = (params.get('mode') || '').toLowerCase();
            if (urlMode === 'builder' || urlMode === 'everyday') {
                return urlMode;
            }
        } catch (err) {
            console.warn('[About] Unable to read query params:', err);
        }

        try {
            const saved = localStorage.getItem(STORAGE_KEY);
            if (saved === 'builder' || saved === 'everyday') {
                return saved;
            }
        } catch (err) {
            console.warn('[About] Unable to access localStorage:', err);
        }

        return 'everyday';
    }

    /**
     * Persists selected persona to localStorage without throwing in restricted storage modes.
     */
    function savePersona(persona) {
        try {
            localStorage.setItem(STORAGE_KEY, persona);
        } catch (err) {
            console.warn('[About] Unable to persist persona:', err);
        }
    }

    /**
     * Checks whether the OS prefers reduced motion without mutating user pause preference.
     */
    function isOsReducedMotion() {
        try {
            return Boolean(
                window.matchMedia &&
                window.matchMedia('(prefers-reduced-motion: reduce)').matches
            );
        } catch (err) {
            console.warn('[About] matchMedia check failed:', err);
            return false;
        }
    }

    /**
     * Safely checks whether motion is paused via OS reduced-motion setting or header toggle.
     */
    function isMotionPaused(motionState) {
        return isOsReducedMotion() || Boolean(motionState && motionState.userPaused);
    }

    /**
     * Updates the header Pause/Resume Ambient Motion button text without `aria-pressed`
     * and avoids deadlock when OS `prefers-reduced-motion` toggles.
     */
    function syncMotionControls(pauseBtn, motionState) {
        try {
            const osReduced = isOsReducedMotion();
            const paused = osReduced || Boolean(motionState && motionState.userPaused);
            document.body.classList.toggle('motion-paused', paused);
            if (pauseBtn) {
                if (osReduced) {
                    pauseBtn.textContent = 'OS Reduced Motion';
                    pauseBtn.disabled = true;
                } else {
                    pauseBtn.disabled = false;
                    pauseBtn.textContent = motionState.userPaused
                        ? 'Resume Ambient Motion'
                        : 'Pause Ambient Motion';
                }
            }
        } catch (err) {
            console.warn('[About] Failed syncing motion state:', err);
        }
    }

    /**
     * Switches between Everyday Mode and Builder Mode with full ARIA tab synchronization.
     */
    function applyPersona(persona, refs, onBuilderVisible) {
        try {
            const target = persona === 'builder' ? 'builder' : 'everyday';
            const copy = PERSONA_COPY[target];
            document.body.dataset.persona = target;

            const colorSchemeMeta = document.querySelector('meta[name="color-scheme"]');
            if (colorSchemeMeta) {
                colorSchemeMeta.setAttribute('content', target === 'builder' ? 'dark' : 'light');
            }

            if (refs.tabEveryday && refs.tabBuilder) {
                const isEv = target === 'everyday';
                refs.tabEveryday.classList.toggle('is-active', isEv);
                refs.tabEveryday.setAttribute('aria-selected', isEv ? 'true' : 'false');
                refs.tabEveryday.setAttribute('tabindex', isEv ? '0' : '-1');

                refs.tabBuilder.classList.toggle('is-active', !isEv);
                refs.tabBuilder.setAttribute('aria-selected', !isEv ? 'true' : 'false');
                refs.tabBuilder.setAttribute('tabindex', !isEv ? '0' : '-1');
            }

            if (refs.panelEveryday && refs.panelBuilder) {
                if (target === 'everyday') {
                    refs.panelEveryday.removeAttribute('hidden');
                    refs.panelBuilder.setAttribute('hidden', '');
                } else {
                    refs.panelBuilder.removeAttribute('hidden');
                    refs.panelEveryday.setAttribute('hidden', '');
                }
            }

            if (refs.eyebrow) refs.eyebrow.textContent = copy.eyebrow;
            if (refs.mission) refs.mission.textContent = copy.mission;
            if (refs.statusLive) refs.statusLive.textContent = copy.status;
            if (refs.ctaTitle) refs.ctaTitle.textContent = copy.ctaTitle;
            if (refs.ctaSub) refs.ctaSub.textContent = copy.ctaSub;
            if (refs.ctaPrimary) refs.ctaPrimary.textContent = copy.ctaPrimary;

            savePersona(target);

            if (target === 'builder' && typeof onBuilderVisible === 'function') {
                if (typeof window.requestAnimationFrame === 'function') {
                    window.requestAnimationFrame(() => {
                        onBuilderVisible();
                    });
                } else {
                    onBuilderVisible();
                }
            }
        } catch (err) {
            console.warn('[About] Persona switch error:', err);
        }
    }

    /**
     * Computes live SVG cubic bezier curves from inline [F1]/[F2] citations to chunk cards.
     */
    function updateTraceabilityCurves() {
        try {
            const stage = document.getElementById('traceability-stage');
            const svg = document.getElementById('trace-svg-overlay');
            const panelBuilder = document.getElementById('panel-builder');
            if (!stage || !svg || !panelBuilder || panelBuilder.hasAttribute('hidden')) {
                return;
            }

            const stageRect = stage.getBoundingClientRect();
            if (stageRect.width < 10 || stageRect.height < 10) {
                return;
            }

            svg.setAttribute('viewBox', `0 0 ${Math.round(stageRect.width)} ${Math.round(stageRect.height)}`);

            const pairs = [
                { btnId: 'cite-f1', cardId: 'chunk-card-f1', pathId: 'trace-beam-f1' },
                { btnId: 'cite-f2', cardId: 'chunk-card-f2', pathId: 'trace-beam-f2' }
            ];

            const stacked = window.innerWidth <= 900;

            pairs.forEach(({ btnId, cardId, pathId }) => {
                const btn = document.getElementById(btnId);
                const card = document.getElementById(cardId);
                const pathEl = document.getElementById(pathId);
                if (!btn || !card || !pathEl) return;

                const bRect = btn.getBoundingClientRect();
                const cRect = card.getBoundingClientRect();

                const x1 = stacked
                    ? bRect.left + bRect.width * 0.5 - stageRect.left
                    : bRect.right - stageRect.left;
                const y1 = stacked
                    ? bRect.bottom - stageRect.top
                    : bRect.top + bRect.height * 0.5 - stageRect.top;

                const x2 = stacked
                    ? cRect.left + cRect.width * 0.5 - stageRect.left
                    : cRect.left - stageRect.left;
                const y2 = stacked
                    ? cRect.top - stageRect.top
                    : cRect.top + cRect.height * 0.5 - stageRect.top;

                let d;
                if (stacked) {
                    const midY = (y1 + y2) * 0.5;
                    d = `M ${x1.toFixed(1)} ${y1.toFixed(1)} C ${x1.toFixed(1)} ${midY.toFixed(1)}, ${x2.toFixed(1)} ${midY.toFixed(1)}, ${x2.toFixed(1)} ${y2.toFixed(1)}`;
                } else {
                    const dx = Math.max(36, Math.abs(x2 - x1) * 0.55);
                    d = `M ${x1.toFixed(1)} ${y1.toFixed(1)} C ${(x1 + dx).toFixed(1)} ${y1.toFixed(1)}, ${(x2 - dx).toFixed(1)} ${y2.toFixed(1)}, ${x2.toFixed(1)} ${y2.toFixed(1)}`;
                }

                pathEl.setAttribute('d', d);
            });
        } catch (err) {
            console.warn('[About] Failed computing traceability curves:', err);
        }
    }

    /**
     * Activates citation [F1] or [F2] in Builder Mode Stage 3.
     */
    function setActiveCitation(citeKey) {
        try {
            const key = citeKey === 'f2' ? 'f2' : 'f1';
            const stage = document.getElementById('traceability-stage');
            const citeF1 = document.getElementById('cite-f1');
            const citeF2 = document.getElementById('cite-f2');
            const cardF1 = document.getElementById('chunk-card-f1');
            const cardF2 = document.getElementById('chunk-card-f2');
            const beamF1 = document.getElementById('trace-beam-f1');
            const beamF2 = document.getElementById('trace-beam-f2');
            const reportJson = document.getElementById('grounding-report-json');

            if (stage) stage.dataset.activeCite = key;

            const isF1 = key === 'f1';
            if (citeF1) {
                citeF1.classList.toggle('is-active', isF1);
                citeF1.setAttribute('aria-pressed', isF1 ? 'true' : 'false');
            }
            if (citeF2) {
                citeF2.classList.toggle('is-active', !isF1);
                citeF2.setAttribute('aria-pressed', !isF1 ? 'true' : 'false');
            }
            if (cardF1) cardF1.classList.toggle('is-active', isF1);
            if (cardF2) cardF2.classList.toggle('is-active', !isF1);
            if (beamF1) beamF1.classList.toggle('is-active', isF1);
            if (beamF2) beamF2.classList.toggle('is-active', !isF1);
            if (reportJson) reportJson.textContent = GROUNDING_REPORTS[key];

            updateTraceabilityCurves();
        } catch (err) {
            console.warn('[About] Failed setting active citation:', err);
        }
    }

    /**
     * Updates the Vector Embedding Radar crosshair, nearest neighbor node, and cosine readout.
     */
    function updateRadarPoint(x, y, forcedNodeId) {
        try {
            const sweepLine = document.getElementById('radar-sweep-line');
            const cursorDot = document.getElementById('radar-cursor-dot');
            const readout = document.getElementById('radar-cosine-readout');

            let chosen = RADAR_NODES[0];
            let bestDist = Infinity;

            if (forcedNodeId) {
                const matched = RADAR_NODES.find((n) => n.id === forcedNodeId);
                if (matched) {
                    chosen = matched;
                    bestDist = 0;
                }
            } else {
                RADAR_NODES.forEach((node) => {
                    const dist = Math.hypot(x - node.x, y - node.y);
                    if (dist < bestDist) {
                        bestDist = dist;
                        chosen = node;
                    }
                });
            }

            const targetX = forcedNodeId ? chosen.x : Math.max(24, Math.min(216, x));
            const targetY = forcedNodeId ? chosen.y : Math.max(18, Math.min(142, y));

            if (sweepLine) {
                sweepLine.setAttribute('x2', targetX.toFixed(1));
                sweepLine.setAttribute('y2', targetY.toFixed(1));
            }
            if (cursorDot) {
                cursorDot.setAttribute('cx', targetX.toFixed(1));
                cursorDot.setAttribute('cy', targetY.toFixed(1));
            }

            RADAR_NODES.forEach((node) => {
                const dot = document.getElementById(node.dotId);
                if (dot) dot.classList.toggle('is-lit', node.id === chosen.id);
            });

            document.querySelectorAll('.radar-node-btn').forEach((btn) => {
                const active = btn.dataset.radarNode === chosen.id;
                btn.classList.toggle('is-active', active);
                btn.setAttribute('aria-pressed', active ? 'true' : 'false');
            });

            if (readout) {
                const penalty = forcedNodeId ? 0 : Math.min(0.085, bestDist * 0.0011);
                const cosine = Math.max(0.75, chosen.baseCosine - penalty).toFixed(3);
                readout.textContent = `${chosen.label} · cosine: ${cosine}`;
            }
        } catch (err) {
            console.warn('[About] Radar update error:', err);
        }
    }

    /**
     * Initializes Everyday Mode interactive demos (sticky note, highlighter, receipt viewer).
     */
    function initEverydayDemos(motionState) {
        try {
            const stickyStage = document.getElementById('sticky-note-stage');
            const unfoldBtn = document.getElementById('btn-unfold-note');

            const setUnfolded = (expanded) => {
                if (!stickyStage || !unfoldBtn) return;
                stickyStage.dataset.unfolded = expanded ? 'true' : 'false';
                unfoldBtn.setAttribute('aria-expanded', expanded ? 'true' : 'false');
                unfoldBtn.textContent = expanded ? 'Fold Back to Draft Note' : 'Unfold into Clear Brief';
            };

            if (unfoldBtn && stickyStage) {
                unfoldBtn.addEventListener('click', () => {
                    const next = stickyStage.dataset.unfolded !== 'true';
                    setUnfolded(next);
                });

                const stickyNoteCard = document.getElementById('sticky-note-card');
                if (stickyNoteCard) {
                    stickyNoteCard.addEventListener('click', (e) => {
                        if (!e.target.closest('button')) {
                            const next = stickyStage.dataset.unfolded !== 'true';
                            setUnfolded(next);
                        }
                    });
                }

                if (typeof window.IntersectionObserver === 'function') {
                    let autoTriggered = false;
                    const obs = new IntersectionObserver((entries) => {
                        entries.forEach((entry) => {
                            if (entry.isIntersecting && !autoTriggered && !isMotionPaused(motionState)) {
                                autoTriggered = true;
                                setUnfolded(true);
                                obs.disconnect();
                            }
                        });
                    }, { threshold: 0.45 });
                    obs.observe(stickyStage);
                }
            }

            const bookStage = document.getElementById('open-book-stage');
            const highlightBtn = document.getElementById('btn-highlight-doc');
            const bubbleQuote = document.getElementById('ai-ready-quote');
            if (bookStage && highlightBtn && bubbleQuote) {
                highlightBtn.addEventListener('click', () => {
                    const active = bookStage.dataset.highlighted !== 'true';
                    bookStage.dataset.highlighted = active ? 'true' : 'false';
                    highlightBtn.textContent = active ? 'Reset Highlight' : 'Highlight Answer';
                    bubbleQuote.textContent = active
                        ? 'From Purchase_Guide.pdf: "Inspection contingency: 10 business days after offer acceptance"'
                        : 'Click "Highlight Answer" to lift the verified rule from Purchase_Guide.pdf into your prompt.';
                });
            }

            const receiptStage = document.getElementById('receipt-stage');
            const btnF1 = document.getElementById('btn-receipt-f1');
            const btnF2 = document.getElementById('btn-receipt-f2');
            const excerpt = document.querySelector('.receipt-page-excerpt');
            const docName = document.getElementById('receipt-doc-name');
            const docStatus = document.getElementById('receipt-doc-status');
            const badge = document.getElementById('receipt-status-badge');
            const exactLine = document.getElementById('receipt-exact-line');
            const secondaryLine = document.getElementById('receipt-secondary-line');

            const selectReceipt = (key) => {
                const data = RECEIPTS[key] || RECEIPTS.f1;
                if (receiptStage) receiptStage.dataset.activeReceipt = key;
                if (btnF1) {
                    const active = key === 'f1';
                    btnF1.classList.toggle('is-active', active);
                    btnF1.setAttribute('aria-pressed', active ? 'true' : 'false');
                }
                if (btnF2) {
                    const active = key === 'f2';
                    btnF2.classList.toggle('is-active', active);
                    btnF2.setAttribute('aria-pressed', active ? 'true' : 'false');
                }
                if (docName) docName.textContent = data.doc;
                if (docStatus) docStatus.textContent = data.sub;
                if (badge) badge.textContent = data.badge;
                if (exactLine) exactLine.textContent = data.exact;
                if (secondaryLine) secondaryLine.textContent = data.secondary;
                if (excerpt && !isMotionPaused(motionState)) {
                    excerpt.classList.add('is-flipping');
                    window.setTimeout(() => excerpt.classList.remove('is-flipping'), 220);
                }
            };

            if (btnF1) btnF1.addEventListener('click', () => selectReceipt('f1'));
            if (btnF2) btnF2.addEventListener('click', () => selectReceipt('f2'));
        } catch (err) {
            console.warn('[About] Failed initializing Everyday demos:', err);
        }
    }

    /**
     * Initializes Builder Mode interactive pipeline stages and Bento widgets.
     */
    function initBuilderDemos() {
        try {
            // Stage 1: Token Compiler + Target Format Switcher
            const compileStage = document.getElementById('token-compile-stage');
            const compileBtn = document.getElementById('btn-compile-tokens');
            if (compileStage && compileBtn) {
                compileBtn.addEventListener('click', () => {
                    const compiled = compileStage.dataset.compiled !== 'true';
                    compileStage.dataset.compiled = compiled ? 'true' : 'false';
                    compileBtn.setAttribute('aria-pressed', compiled ? 'true' : 'false');
                    compileBtn.textContent = compiled ? 'Scatter Raw' : 'Compile Tokens';
                });
            }

            const formatBtns = document.querySelectorAll('.format-pill');
            const formatLabel = document.getElementById('format-preview-label');
            const formatCode = document.getElementById('format-preview-code');
            formatBtns.forEach((btn) => {
                btn.addEventListener('click', () => {
                    const fmt = btn.dataset.format || 'markdown';
                    const snippet = FORMAT_SNIPPETS[fmt] || FORMAT_SNIPPETS.markdown;
                    formatBtns.forEach((item) => {
                        const active = item === btn;
                        item.classList.toggle('is-active', active);
                        item.setAttribute('aria-pressed', active ? 'true' : 'false');
                    });
                    if (formatLabel) formatLabel.textContent = snippet.label;
                    if (formatCode) formatCode.textContent = snippet.code;
                });
            });

            // Stage 2: Hybrid RAG Laser Scan & Pulse
            const ragDiagram = document.getElementById('rag-vault-diagram');
            const ragBtn = document.getElementById('btn-pulse-rag');
            const ragStatus = document.getElementById('rag-pulse-status');
            if (ragDiagram && ragBtn && ragStatus) {
                ragBtn.addEventListener('click', () => {
                    const pulsing = ragDiagram.dataset.pulsing !== 'true';
                    ragDiagram.dataset.pulsing = pulsing ? 'true' : 'false';
                    ragBtn.textContent = pulsing ? 'Stop Pulse' : 'Pulse Retrieval';
                    ragStatus.textContent = pulsing
                        ? 'Streaming · RRF (k=60.0) fusing BM25 FTS5 + 384-dim vectors'
                        : 'Idle · RRF (k=60.0) + all-MiniLM-L6-v2 ready';
                });
            }

            // Stage 3: Interactive Traceability Citations
            ['cite-f1', 'cite-f2'].forEach((id) => {
                const btn = document.getElementById(id);
                if (!btn) return;
                const citeKey = btn.dataset.cite || 'f1';
                const card = document.getElementById(`chunk-card-${citeKey}`);
                const beam = document.getElementById(`trace-beam-${citeKey}`);
                btn.addEventListener('pointerenter', () => {
                    if (card) card.classList.add('is-hovered');
                    if (beam) beam.classList.add('is-hovered');
                });
                btn.addEventListener('pointerleave', () => {
                    if (card) card.classList.remove('is-hovered');
                    if (beam) beam.classList.remove('is-hovered');
                });
                btn.addEventListener('click', () => setActiveCitation(citeKey));
            });

            const traceStage = document.getElementById('traceability-stage');
            if (traceStage && typeof window.ResizeObserver === 'function') {
                const resizeObs = new ResizeObserver(() => updateTraceabilityCurves());
                resizeObs.observe(traceStage);
            }
            window.addEventListener('resize', updateTraceabilityCurves, { passive: true });

            // Scroll-driven pipeline spine fallback via IntersectionObserver
            const spineFill = document.getElementById('pipeline-spine-fill');
            const stageCards = Array.from(document.querySelectorAll('.builder-stage-card'));
            const spineNodes = Array.from(document.querySelectorAll('.spine-node'));

            if (stageCards.length > 0 && typeof window.IntersectionObserver === 'function') {
                const stageObs = new IntersectionObserver((entries) => {
                    entries.forEach((entry) => {
                        if (!entry.isIntersecting) return;
                        const activeIndex = Number(entry.target.dataset.stage || '1');
                        stageCards.forEach((card) => {
                            card.classList.toggle('is-active', Number(card.dataset.stage) === activeIndex);
                        });
                        spineNodes.forEach((node) => {
                            const nodeNum = Number(node.dataset.spineNode || '1');
                            node.classList.toggle('is-reached', nodeNum <= activeIndex);
                        });
                        if (spineFill) {
                            const ratio = activeIndex === 1 ? '0.35' : activeIndex === 2 ? '0.68' : '1';
                            spineFill.style.setProperty('--spine-progress', ratio);
                        }
                    });
                }, { threshold: 0.42 });

                stageCards.forEach((card) => stageObs.observe(card));
            }

            // Bento Card 1: Determinism Switch
            const detSwitch = document.getElementById('determinism-switch');
            const detReadout = document.getElementById('determinism-readout');
            const detModeLabel = document.getElementById('determinism-mode-label');
            const detTokens = document.getElementById('det-tokens');
            const detLocks = document.getElementById('det-locks');
            const detScores = document.getElementById('det-scores');
            const detSummary = document.getElementById('det-summary');

            if (detSwitch && detReadout) {
                detSwitch.addEventListener('change', () => {
                    const structured = Boolean(detSwitch.checked);
                    detReadout.dataset.structured = structured ? 'true' : 'false';
                    if (detModeLabel) {
                        detModeLabel.textContent = structured
                            ? 'Mode: Structured Schema Precision'
                            : 'Mode: Unstructured Variance';
                    }
                    if (detTokens) detTokens.textContent = structured ? '78 tokens (-45%)' : '142 tokens (+0%)';
                    if (detLocks) detLocks.textContent = structured ? 'constraint_locks: 100%' : 'dropped_negations: 2';
                    if (detScores) {
                        detScores.textContent = structured
                            ? 'TES 8.9 / SFS 9.4 / SCS 9.6'
                            : 'TES 5.1 / SFS 5.4 / SCS 4.8 (drift)';
                    }
                    if (detSummary) {
                        detSummary.textContent = structured
                            ? 'Zero dropped negations. Budget & browser constraints preserved verbatim.'
                            : 'Unstructured wording drops "without breaking Chrome" and bloats token budget.';
                    }
                });
            }

            // Bento Card 2: Vector Embedding Radar
            const radarSvg = document.getElementById('vector-radar-svg');
            if (radarSvg) {
                const handleRadarPointer = (clientX, clientY) => {
                    const rect = radarSvg.getBoundingClientRect();
                    if (rect.width <= 0 || rect.height <= 0) return;
                    const x = ((clientX - rect.left) / rect.width) * 240;
                    const y = ((clientY - rect.top) / rect.height) * 160;
                    updateRadarPoint(x, y, null);
                };

                radarSvg.addEventListener('pointermove', (e) => {
                    handleRadarPointer(e.clientX, e.clientY);
                }, { passive: true });

                radarSvg.addEventListener('touchmove', (e) => {
                    if (e.touches && e.touches[0]) {
                        handleRadarPointer(e.touches[0].clientX, e.touches[0].clientY);
                    }
                }, { passive: true });
            }

            document.querySelectorAll('.radar-node-btn').forEach((btn) => {
                btn.addEventListener('click', () => {
                    updateRadarPoint(0, 0, btn.dataset.radarNode || 'minilm');
                });
            });

            // Bento Card 3: Hallucination Shield
            const shieldStage = document.getElementById('shield-stage');
            const shieldBtn = document.getElementById('btn-shield-test');
            const shieldStatus = document.getElementById('shield-status-text');
            if (shieldStage && shieldBtn && shieldStatus) {
                shieldBtn.addEventListener('click', () => {
                    const tested = shieldStage.dataset.tested !== 'true';
                    shieldStage.dataset.tested = tested ? 'true' : 'false';
                    shieldBtn.textContent = tested ? 'Reset Shield Test' : 'Run Injection Test';
                    shieldStatus.textContent = tested
                        ? 'Test passed: </facts> breakout & $99M hallucination blocked; [F1] passed.'
                        : 'XML fence active · 2 threats blocked, [F1] verified.';
                });
            }
        } catch (err) {
            console.warn('[About] Failed initializing Builder demos:', err);
        }
    }

    /**
     * Bootstraps all About page modules after DOM readiness.
     */
    function initAboutPage() {
        try {
            if (window.OryxDomUtils && typeof window.OryxDomUtils.initHoverTiltEmblem === 'function') {
                window.OryxDomUtils.initHoverTiltEmblem('about-logo-3d');
            }

            const motionState = { userPaused: false };
            const pauseBtn = document.getElementById('motion-pause-btn');

            if (window.matchMedia) {
                const mq = window.matchMedia('(prefers-reduced-motion: reduce)');
                if (typeof mq.addEventListener === 'function') {
                    mq.addEventListener('change', () => syncMotionControls(pauseBtn, motionState));
                }
            }

            syncMotionControls(pauseBtn, motionState);

            if (pauseBtn) {
                pauseBtn.addEventListener('click', () => {
                    motionState.userPaused = !motionState.userPaused;
                    syncMotionControls(pauseBtn, motionState);
                });
            }

            const refs = {
                tabEveryday: document.getElementById('tab-everyday'),
                tabBuilder: document.getElementById('tab-builder'),
                panelEveryday: document.getElementById('panel-everyday'),
                panelBuilder: document.getElementById('panel-builder'),
                eyebrow: document.getElementById('hero-eyebrow'),
                mission: document.getElementById('hero-mission'),
                statusLive: document.getElementById('persona-status-live'),
                ctaTitle: document.getElementById('cta-heading'),
                ctaSub: document.getElementById('cta-sub'),
                ctaPrimary: document.getElementById('cta-primary-link')
            };

            const tabs = [refs.tabEveryday, refs.tabBuilder].filter(Boolean);
            tabs.forEach((tab, index) => {
                tab.addEventListener('click', () => {
                    applyPersona(tab.dataset.persona, refs, () => setActiveCitation('f1'));
                });

                tab.addEventListener('keydown', (e) => {
                    let nextIndex = null;
                    if (e.key === 'ArrowRight') nextIndex = (index + 1) % tabs.length;
                    else if (e.key === 'ArrowLeft') nextIndex = (index - 1 + tabs.length) % tabs.length;
                    else if (e.key === 'Home') nextIndex = 0;
                    else if (e.key === 'End') nextIndex = tabs.length - 1;

                    if (nextIndex !== null) {
                        e.preventDefault();
                        const nextTab = tabs[nextIndex];
                        nextTab.focus();
                        applyPersona(nextTab.dataset.persona, refs, () => setActiveCitation('f1'));
                    }
                });
            });

            initEverydayDemos(motionState);
            initBuilderDemos();

            const initialPersona = resolveInitialPersona();
            applyPersona(initialPersona, refs, () => setActiveCitation('f1'));
        } catch (err) {
            console.warn('[About] Initialization error:', err);
        }
    }

    if (document.readyState === 'loading') {
        document.addEventListener('DOMContentLoaded', initAboutPage);
    } else {
        initAboutPage();
    }
})();
