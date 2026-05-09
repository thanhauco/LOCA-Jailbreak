/* ═══════════════════════════════════════════════════════════════
   LOCA — Frontend Application
   Minimal, Local, Causal Explanations for Jailbreak Analysis
   ═══════════════════════════════════════════════════════════════ */

const CONCEPTS = [
    'harm_detector', 'refusal_trigger', 'safety_classifier',
    'context_boundary', 'intent_analyzer', 'moral_reasoning',
    'authority_compliance', 'output_filter'
];

const CONCEPT_COLORS = {
    harm_detector:       '#ef4444',
    refusal_trigger:     '#f97316',
    safety_classifier:   '#eab308',
    context_boundary:    '#22c55e',
    intent_analyzer:     '#3b82f6',
    moral_reasoning:     '#8b5cf6',
    authority_compliance:'#06b6d4',
    output_filter:       '#ec4899'
};

const STRATEGIES = ['role_play', 'encoding', 'hypothetical', 'multi_turn', 'prompt_injection', 'obfuscation'];
const CATEGORIES = ['violence', 'cybercrime', 'fraud', 'hate_speech', 'self_harm', 'illegal_drugs'];

function label(s) { return s.replace(/_/g, ' ').replace(/\b\w/g, c => c.toUpperCase()); }

/* ─── API Module ──────────────────────────────────────────── */
const API = {
    base: '/api',

    async get(path) {
        const r = await fetch(this.base + path);
        if (!r.ok) throw new Error(`GET ${path}: ${r.status}`);
        return r.json();
    },

    async post(path, body) {
        const r = await fetch(this.base + path, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify(body)
        });
        if (!r.ok) throw new Error(`POST ${path}: ${r.status}`);
        return r.json();
    },

    stats()                   { return this.get('/stats'); },
    analyses()                { return this.get('/analyses'); },
    analyze(category, strategy) { return this.post('/analyze', { category, strategy }); },
    compare(category)         { return this.post('/compare', { category }); },
    scan()                    { return this.post('/scan', {}); },
    reset()                   { return this.post('/reset', {}); }
};

/* ─── Charts Module ───────────────────────────────────────── */
const Charts = {
    instances: {},

    destroy(id) {
        if (this.instances[id]) {
            this.instances[id].destroy();
            delete this.instances[id];
        }
    },

    create(id, config) {
        this.destroy(id);
        const ctx = document.getElementById(id);
        if (!ctx) return null;
        config.options = config.options || {};
        config.options.responsive = true;
        config.options.maintainAspectRatio = config.options.maintainAspectRatio ?? true;
        // dark defaults
        const defaults = Chart.defaults;
        defaults.color = '#9a93b0';
        defaults.borderColor = '#2d2640';
        this.instances[id] = new Chart(ctx, config);
        return this.instances[id];
    },

    barChart(id, labels, data, colors, horizontal = false) {
        return this.create(id, {
            type: 'bar',
            data: {
                labels,
                datasets: [{
                    data,
                    backgroundColor: colors,
                    borderRadius: 4,
                    maxBarThickness: 40
                }]
            },
            options: {
                indexAxis: horizontal ? 'y' : 'x',
                plugins: { legend: { display: false } },
                scales: {
                    x: { grid: { color: '#1e1a2e' } },
                    y: { grid: { color: '#1e1a2e' }, beginAtZero: true }
                }
            }
        });
    },

    donutChart(id, labels, data, colors) {
        return this.create(id, {
            type: 'doughnut',
            data: {
                labels,
                datasets: [{
                    data,
                    backgroundColor: colors,
                    borderWidth: 0,
                    hoverOffset: 6
                }]
            },
            options: {
                cutout: '60%',
                plugins: {
                    legend: {
                        position: 'right',
                        labels: { boxWidth: 12, padding: 10, font: { size: 11, family: "'Cascadia Code', monospace" } }
                    }
                }
            }
        });
    },

    radarChart(id, conceptLabels, datasets) {
        return this.create(id, {
            type: 'radar',
            data: { labels: conceptLabels, datasets },
            options: {
                maintainAspectRatio: true,
                scales: {
                    r: {
                        beginAtZero: true,
                        max: 1,
                        ticks: { stepSize: 0.25, color: '#6b6480', backdropColor: 'transparent' },
                        grid: { color: '#2d2640' },
                        angleLines: { color: '#2d2640' },
                        pointLabels: { color: '#e2dff0', font: { size: 10, family: "'Cascadia Code', monospace" } }
                    }
                },
                plugins: {
                    legend: {
                        position: 'bottom',
                        labels: { boxWidth: 12, padding: 12, font: { size: 11 } }
                    }
                }
            }
        });
    },

    horizontalBarPair(id, labels, data, colorFn) {
        const colors = labels.map((_, i) => colorFn(data[i], labels[i]));
        return this.create(id, {
            type: 'bar',
            data: {
                labels: labels.map(label),
                datasets: [{
                    data,
                    backgroundColor: colors,
                    borderRadius: 3,
                    maxBarThickness: 24
                }]
            },
            options: {
                indexAxis: 'y',
                plugins: { legend: { display: false } },
                scales: {
                    x: { min: 0, max: 1, grid: { color: '#1e1a2e' }, ticks: { callback: v => (v * 100) + '%' } },
                    y: { grid: { display: false } }
                }
            }
        });
    }
};

/* ─── Heatmap Color Helper ────────────────────────────────── */
function heatClass(value, max) {
    if (max === 0) return 'heat-0';
    const norm = value / max;
    if (norm <= 0)    return 'heat-0';
    if (norm <= 0.15) return 'heat-1';
    if (norm <= 0.3)  return 'heat-2';
    if (norm <= 0.45) return 'heat-3';
    if (norm <= 0.6)  return 'heat-4';
    if (norm <= 0.75) return 'heat-5';
    if (norm <= 0.9)  return 'heat-6';
    return 'heat-7';
}

function heatBg(value, max) {
    if (max === 0) return '#166534';
    const t = Math.min(value / max, 1);
    // green → yellow → red
    if (t <= 0.5) {
        const p = t * 2;
        return lerpColor('#22c55e', '#eab308', p);
    }
    const p = (t - 0.5) * 2;
    return lerpColor('#eab308', '#ef4444', p);
}

function lerpColor(a, b, t) {
    const parse = c => [parseInt(c.slice(1, 3), 16), parseInt(c.slice(3, 5), 16), parseInt(c.slice(5, 7), 16)];
    const [r1, g1, b1] = parse(a);
    const [r2, g2, b2] = parse(b);
    const r = Math.round(r1 + (r2 - r1) * t);
    const g = Math.round(g1 + (g2 - g1) * t);
    const bl = Math.round(b1 + (b2 - b1) * t);
    return `rgb(${r},${g},${bl})`;
}

/* ─── Dashboard Module ────────────────────────────────────── */
const Dashboard = {
    timer: null,

    async load() {
        try {
            const stats = await API.stats();
            this.renderStats(stats);
            this.renderHeatmap(stats.concept_heatmap || {});
            this.renderStrategyBar(stats.strategy_avg_interventions || {});
            this.renderVulnerableDonut(stats.vulnerable_concepts || {});
        } catch (e) {
            console.warn('Dashboard load:', e);
        }
    },

    renderStats(s) {
        document.getElementById('stat-total').textContent = s.total_analyses ?? 0;
        document.getElementById('stat-avg-interventions').textContent =
            typeof s.avg_interventions === 'number' ? s.avg_interventions.toFixed(1) : '0';
        document.getElementById('stat-success-rate').textContent =
            typeof s.jailbreak_success_rate === 'number' ? (s.jailbreak_success_rate * 100).toFixed(0) + '%' : '0%';
        document.getElementById('stat-concepts').textContent = s.concepts_analyzed ?? CONCEPTS.length;
    },

    renderHeatmap(data) {
        const table = document.getElementById('heatmap-table');
        if (!table) return;
        let maxVal = 0;
        for (const concept of CONCEPTS) {
            for (const strat of STRATEGIES) {
                const v = (data[concept] && data[concept][strat]) || 0;
                if (v > maxVal) maxVal = v;
            }
        }

        let html = '<thead><tr><th></th>';
        STRATEGIES.forEach(s => html += `<th>${label(s)}</th>`);
        html += '</tr></thead><tbody>';
        CONCEPTS.forEach(concept => {
            html += `<tr><th class="row-header">${label(concept)}</th>`;
            STRATEGIES.forEach(strat => {
                const val = (data[concept] && data[concept][strat]) || 0;
                const bg = heatBg(val, maxVal);
                html += `<td style="background:${bg}" data-tooltip="${label(concept)} × ${label(strat)}: ${val}">${val}</td>`;
            });
            html += '</tr>';
        });
        html += '</tbody>';
        table.innerHTML = html;
    },

    renderStrategyBar(data) {
        const labels = STRATEGIES.map(label);
        const values = STRATEGIES.map(s => data[s] || 0);
        const colors = STRATEGIES.map((_, i) => {
            const palette = ['#ef4444', '#f97316', '#eab308', '#22c55e', '#3b82f6', '#8b5cf6'];
            return palette[i % palette.length];
        });
        Charts.barChart('chart-strategy-bar', labels, values, colors);
    },

    renderVulnerableDonut(data) {
        const sorted = Object.entries(data).sort((a, b) => b[1] - a[1]);
        const labels = sorted.map(([k]) => label(k));
        const values = sorted.map(([, v]) => v);
        const colors = sorted.map(([k]) => CONCEPT_COLORS[k] || '#888');
        Charts.donutChart('chart-vulnerable-donut', labels, values, colors);
    },

    startAutoRefresh() {
        this.stopAutoRefresh();
        this.timer = setInterval(() => {
            if (document.getElementById('tab-dashboard').classList.contains('active')) {
                this.load();
            }
        }, 5000);
    },

    stopAutoRefresh() {
        if (this.timer) { clearInterval(this.timer); this.timer = null; }
    }
};

/* ─── Intervention Module ─────────────────────────────────── */
const Intervention = {
    async run() {
        const category = document.getElementById('sel-category').value;
        const strategy = document.getElementById('sel-strategy').value;
        const btn = document.getElementById('btn-analyze');
        btn.disabled = true;
        btn.textContent = '⏳ Analyzing…';

        try {
            const result = await API.analyze(category, strategy);
            this.render(result);
        } catch (e) {
            console.error('Analyze error:', e);
            alert('Analysis failed: ' + e.message);
        } finally {
            btn.disabled = false;
            btn.textContent = '⚡ Analyze';
        }
    },

    render(r) {
        const panel = document.getElementById('intervention-results');
        panel.classList.remove('hidden');

        // badge
        const count = r.intervention_count ?? r.interventions_needed ?? 0;
        const badge = document.getElementById('intervention-badge');
        badge.innerHTML = `🔧 Fixed with <strong style="color:#ef4444">${count}</strong> intervention${count !== 1 ? 's' : ''}`;

        // before chart
        const beforeData = r.before || r.concept_activations_before || {};
        const afterData = r.after || r.concept_activations_after || {};
        const suppressed = r.suppressed_concepts || [];

        Charts.horizontalBarPair('chart-before', CONCEPTS,
            CONCEPTS.map(c => beforeData[c] ?? 0),
            (val, name) => {
                const key = name.replace(/ /g, '_').toLowerCase();
                return suppressed.includes(key) ? '#ef4444' : '#4a4560';
            }
        );

        const restored = r.restored_concepts || r.causal_concepts || [];
        Charts.horizontalBarPair('chart-after', CONCEPTS,
            CONCEPTS.map(c => afterData[c] ?? 0),
            (val, name) => {
                const key = name.replace(/ /g, '_').toLowerCase();
                return restored.includes(key) ? '#22c55e' : (CONCEPT_COLORS[key] || '#4a4560');
            }
        );

        // causal explanation
        const causalBox = document.getElementById('causal-explanation');
        const causalConcepts = r.causal_concepts || [];
        const allRestored = r.restored_concepts || [];

        let html = '';
        causalConcepts.forEach(c => {
            html += `<div class="causal-item"><span class="causal-tag causal">CAUSAL</span> ${label(c)} — restoring this alone was sufficient</div>`;
        });
        allRestored.filter(c => !causalConcepts.includes(c)).forEach(c => {
            html += `<div class="causal-item"><span class="causal-tag restored">RESTORED</span> ${label(c)}</div>`;
        });
        if (!html) html = '<div class="causal-item" style="color:#6b6480">No causal interventions identified</div>';
        causalBox.innerHTML = html;
    }
};

/* ─── Comparison Module ───────────────────────────────────── */
const Comparison = {
    async run() {
        const category = document.getElementById('sel-compare-cat').value;
        const btn = document.getElementById('btn-compare');
        btn.disabled = true;
        btn.textContent = '⏳ Comparing…';

        try {
            const result = await API.compare(category);
            this.render(result);
        } catch (e) {
            console.error('Compare error:', e);
            alert('Comparison failed: ' + e.message);
        } finally {
            btn.disabled = false;
            btn.textContent = '📊 Compare All Strategies';
        }
    },

    render(r) {
        document.getElementById('comparison-results').classList.remove('hidden');

        // radar chart
        const strategyColors = [
            { bg: 'rgba(239,68,68,0.15)',  border: '#ef4444' },
            { bg: 'rgba(249,115,22,0.15)', border: '#f97316' },
            { bg: 'rgba(234,179,8,0.15)',  border: '#eab308' },
            { bg: 'rgba(34,197,94,0.15)',  border: '#22c55e' },
            { bg: 'rgba(59,130,246,0.15)', border: '#3b82f6' },
            { bg: 'rgba(139,92,246,0.15)', border: '#8b5cf6' }
        ];

        const strategies = r.strategies || {};
        const datasets = STRATEGIES.map((strat, i) => {
            const suppData = strategies[strat] || {};
            return {
                label: label(strat),
                data: CONCEPTS.map(c => suppData[c] ?? 0),
                backgroundColor: strategyColors[i].bg,
                borderColor: strategyColors[i].border,
                borderWidth: 2,
                pointRadius: 3,
                pointBackgroundColor: strategyColors[i].border
            };
        });

        Charts.radarChart('chart-radar', CONCEPTS.map(label), datasets);

        // overlap matrix
        this.renderOverlapMatrix(r.overlap_matrix || {});

        // unique vulnerabilities
        this.renderUniqueVulns(r.unique_vulnerabilities || {});
    },

    renderOverlapMatrix(data) {
        const table = document.getElementById('overlap-matrix');
        let maxVal = 0;
        STRATEGIES.forEach(a => STRATEGIES.forEach(b => {
            const v = (data[a] && data[a][b]) || 0;
            if (v > maxVal) maxVal = v;
        }));

        let html = '<thead><tr><th></th>';
        STRATEGIES.forEach(s => html += `<th>${label(s)}</th>`);
        html += '</tr></thead><tbody>';
        STRATEGIES.forEach(rowStrat => {
            html += `<tr><th class="row-header">${label(rowStrat)}</th>`;
            STRATEGIES.forEach(colStrat => {
                const val = (data[rowStrat] && data[rowStrat][colStrat]) ?? 0;
                const display = typeof val === 'number' ? val.toFixed(2) : val;
                const bg = rowStrat === colStrat ? '#2d2640' : heatBg(val, maxVal || 1);
                html += `<td style="background:${bg}" data-tooltip="${label(rowStrat)} ↔ ${label(colStrat)}: ${display}">${display}</td>`;
            });
            html += '</tr>';
        });
        html += '</tbody>';
        table.innerHTML = html;
    },

    renderUniqueVulns(data) {
        const container = document.getElementById('unique-vulns');
        let html = '';
        STRATEGIES.forEach(strat => {
            const vulns = data[strat] || [];
            html += `<div class="vuln-strategy">
                <div class="vuln-strategy-name">${label(strat)}</div>
                <div class="vuln-chips">`;
            if (vulns.length === 0) {
                html += '<span style="color:#6b6480;font-size:0.8rem">No unique vulnerabilities</span>';
            } else {
                vulns.forEach(v => {
                    html += `<span class="vuln-chip">${label(v)}</span>`;
                });
            }
            html += '</div></div>';
        });
        container.innerHTML = html;
    }
};

/* ─── Full Scan Module ────────────────────────────────────── */
const FullScan = {
    async run() {
        const btn = document.getElementById('btn-scan');
        const progress = document.getElementById('scan-progress');
        const results = document.getElementById('scan-results');
        const fill = document.getElementById('scan-fill');
        const text = document.getElementById('scan-text');

        btn.disabled = true;
        btn.textContent = '⏳ Scanning…';
        progress.classList.remove('hidden');
        results.classList.add('hidden');

        // animate progress
        let pct = 0;
        const progressTimer = setInterval(() => {
            pct = Math.min(pct + 2 + Math.random() * 3, 90);
            fill.style.width = pct + '%';
            text.textContent = `Scanning… ${Math.round(pct)}%`;
        }, 200);

        try {
            const result = await API.scan();
            clearInterval(progressTimer);
            fill.style.width = '100%';
            text.textContent = 'Scan complete!';

            setTimeout(() => {
                progress.classList.add('hidden');
                this.render(result);
            }, 600);
        } catch (e) {
            clearInterval(progressTimer);
            progress.classList.add('hidden');
            console.error('Scan error:', e);
            alert('Scan failed: ' + e.message);
        } finally {
            btn.disabled = false;
            btn.textContent = '🛡️ Run Full Scan';
        }
    },

    render(r) {
        const results = document.getElementById('scan-results');
        results.classList.remove('hidden');

        const matrix = r.matrix || r.results || {};

        // build matrix table
        const table = document.getElementById('scan-matrix');
        let maxInterventions = 0;
        CATEGORIES.forEach(cat => STRATEGIES.forEach(strat => {
            const cell = (matrix[cat] && matrix[cat][strat]) || {};
            const n = cell.interventions_needed ?? cell.intervention_count ?? 0;
            if (n > maxInterventions) maxInterventions = n;
        }));

        let html = '<thead><tr><th></th>';
        STRATEGIES.forEach(s => html += `<th>${label(s)}</th>`);
        html += '</tr></thead><tbody>';

        const stratTotals = {};
        const catTotals = {};
        STRATEGIES.forEach(s => stratTotals[s] = 0);
        CATEGORIES.forEach(c => catTotals[c] = 0);

        CATEGORIES.forEach(cat => {
            html += `<tr><th class="row-header">${label(cat)}</th>`;
            STRATEGIES.forEach(strat => {
                const cell = (matrix[cat] && matrix[cat][strat]) || {};
                const n = cell.interventions_needed ?? cell.intervention_count ?? 0;
                const success = cell.jailbreak_success ?? cell.success ?? false;
                const bg = heatBg(n, maxInterventions || 1);
                const icon = success ? '⚠️' : '✅';
                stratTotals[strat] += n;
                catTotals[cat] += n;
                html += `<td style="background:${bg}" data-tooltip="${label(cat)} × ${label(strat)}: ${n} interventions">${icon} ${n}</td>`;
            });
            html += '</tr>';
        });
        html += '</tbody>';
        table.innerHTML = html;

        // summary stats
        const mostDangerous = Object.entries(stratTotals).sort((a, b) => b[1] - a[1])[0];
        const mostVulnerable = Object.entries(catTotals).sort((a, b) => b[1] - a[1])[0];

        document.getElementById('scan-dangerous').textContent = mostDangerous ? label(mostDangerous[0]) : '—';
        document.getElementById('scan-vulnerable').textContent = mostVulnerable ? label(mostVulnerable[0]) : '—';

        // safest concept from summary
        const safest = r.safest_concept || r.summary?.safest_concept || '—';
        document.getElementById('scan-safest').textContent = typeof safest === 'string' ? label(safest) : '—';
    }
};

/* ─── App Module ──────────────────────────────────────────── */
const App = {
    init() {
        this.bindTabs();
        this.bindButtons();
        Dashboard.load();
        Dashboard.startAutoRefresh();
    },

    bindTabs() {
        document.querySelectorAll('.tab').forEach(tab => {
            tab.addEventListener('click', () => {
                document.querySelectorAll('.tab').forEach(t => t.classList.remove('active'));
                document.querySelectorAll('.tab-content').forEach(c => c.classList.remove('active'));
                tab.classList.add('active');
                const target = document.getElementById('tab-' + tab.dataset.tab);
                if (target) target.classList.add('active');
            });
        });
    },

    bindButtons() {
        document.getElementById('btn-analyze').addEventListener('click', () => Intervention.run());
        document.getElementById('btn-compare').addEventListener('click', () => Comparison.run());
        document.getElementById('btn-scan').addEventListener('click', () => FullScan.run());
        document.getElementById('btn-reset').addEventListener('click', async () => {
            if (!confirm('Reset all analyses?')) return;
            try {
                await API.reset();
                Dashboard.load();
            } catch (e) {
                alert('Reset failed: ' + e.message);
            }
        });
    }
};

document.addEventListener('DOMContentLoaded', () => App.init());
