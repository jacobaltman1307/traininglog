import {
  apiFetch,
  formatPct,
  formatSignedPct,
} from "../api.js";
import { MetaProgressBar } from "../components/meta_progress.js";
import { QuadrantChart } from "../components/quadrant_chart.js";
import { UPlotChart } from "../uplot_chart.js";
import { html, useEffect, useMemo, useState } from "../../vendor/ui.mjs";

function signedStyle(val, thresh = 0.015) {
  if (val === null || val === undefined || !Number.isFinite(val)) {
    return "color: var(--muted);";
  }
  if (val >= thresh) return "color: var(--ok); font-weight: 700;";
  if (val <= -thresh) return "color: var(--danger); font-weight: 700;";
  return "";
}

function wrStyle(wr) {
  if (wr === null || wr === undefined || !Number.isFinite(wr)) {
    return "color: var(--muted);";
  }
  if (wr >= 0.54) return "color: var(--ok); font-weight: 700;";
  if (wr <= 0.46) return "color: var(--danger); font-weight: 700;";
  return "";
}

function levelPill(lvl) {
  const cls = lvl === 1 ? "ok" : lvl === 2 ? "accent" : "warning";
  return html`<span class=${`pill ${cls}`} style="padding:1px 6px; font-size:10px;">L${lvl ?? "?"}</span>`;
}

export function ArtifactsMetaPanel({
  subTab,
  apiQueryStr,
  baseQueryStr,
  project,
  source,
  mode,
  excludeBots,
  excludeMirrors,
  filtersMeta,
  patchA,
  patchB,
  setPatchA,
  setPatchB,
  search,
  theme,
  refreshNonce,
  onOpenArtifact,
  onOpenCard,
  onCountChange,
}) {
  const [overview, setOverview] = useState({ kpis: {}, artifacts: [] });
  const [loading, setLoading] = useState(true);
  const [quadrantY, setQuadrantY] = useState("isolated_impact");
  const [quadrantX, setQuadrantX] = useState("pick_rate");
  const [sortBy, setSortBy] = useState("meta_war");
  const [sortDir, setSortDir] = useState("desc");

  const [synLevel, setSynLevel] = useState("card_artifact");
  const [synSearch, setSynSearch] = useState("");
  const [synData, setSynData] = useState({ positive: [], negative: [] });

  const [patchDiff, setPatchDiff] = useState(null);
  const [trendArts, setTrendArts] = useState([]);
  const [trendMetric, setTrendMetric] = useState("unlock_wpa");
  const [trendsMap, setTrendsMap] = useState({});

  useEffect(() => {
    let cancelled = false;
    async function load() {
      setLoading(true);
      try {
        const res = await apiFetch(`/api/meta/artifacts/overview?${apiQueryStr}`);
        if (!cancelled) setOverview(res);
      } catch (err) {
        console.error("Failed loading artifact meta overview:", err);
      } finally {
        if (!cancelled) setLoading(false);
      }
    }
    load();
    return () => {
      cancelled = true;
    };
  }, [apiQueryStr, refreshNonce]);

  useEffect(() => {
    let cancelled = false;
    async function loadTab() {
      if (subTab === "synergies") {
        try {
          const qs = new URLSearchParams(baseQueryStr);
          qs.set("level", synLevel);
          qs.set("limit", "60");
          const res = await apiFetch(`/api/meta/artifacts/synergies?${qs.toString()}`);
          if (!cancelled) setSynData(res);
        } catch (err) {
          console.error("Failed loading artifact synergies:", err);
        }
      } else if (subTab === "patch_diff") {
        try {
          if (patchA && patchB) {
            const dqs = new URLSearchParams();
            if (project) dqs.set("project", project);
            if (source) dqs.set("source", source);
            if (mode) dqs.set("mode", mode);
            dqs.set("exclude_bots", excludeBots ? "true" : "false");
            dqs.set("exclude_mirrors", excludeMirrors ? "true" : "false");
            dqs.set("manifest_a", patchA);
            dqs.set("manifest_b", patchB);
            const dres = await apiFetch(`/api/meta/artifacts/patch-diff?${dqs.toString()}`);
            if (!cancelled) setPatchDiff(dres);
          }
          const tqs = new URLSearchParams(baseQueryStr);
          tqs.set("manifest_hash", "all");
          if (trendArts.length > 0) tqs.set("artifacts", trendArts.join(","));
          const tres = await apiFetch(`/api/meta/artifacts/trends?${tqs.toString()}`);
          if (!cancelled) setTrendsMap(tres.trends || {});
        } catch (err) {
          console.error("Failed loading artifact patch diff/trends:", err);
        }
      }
    }
    loadTab();
    return () => {
      cancelled = true;
    };
  }, [
    subTab,
    baseQueryStr,
    synLevel,
    patchA,
    patchB,
    project,
    source,
    mode,
    excludeBots,
    excludeMirrors,
    trendArts.join(","),
    refreshNonce,
  ]);

  function toggleSort(col) {
    if (sortBy === col) {
      setSortDir((d) => (d === "desc" ? "asc" : "desc"));
    } else {
      setSortBy(col);
      setSortDir("desc");
    }
  }

  const sortedArtifacts = useMemo(() => {
    const q = (search || "").trim().toLowerCase();
    const list = (overview.artifacts || []).filter((a) => {
      if (!q) return true;
      return (
        a.artifact_key.toLowerCase().includes(q) ||
        (a.display_name || "").toLowerCase().includes(q) ||
        (a.domain || "").toLowerCase().includes(q)
      );
    });
    list.sort((a, b) => {
      if (sortBy === "artifact_key") {
        return sortDir === "asc"
          ? a.artifact_key.localeCompare(b.artifact_key)
          : b.artifact_key.localeCompare(a.artifact_key);
      }
      const av = a[sortBy] == null ? -1e9 : Number(a[sortBy]);
      const bv = b[sortBy] == null ? -1e9 : Number(b[sortBy]);
      return sortDir === "asc" ? av - bv : bv - av;
    });
    return list;
  }, [overview.artifacts, search, sortBy, sortDir]);

  useEffect(() => {
    if (onCountChange) onCountChange(sortedArtifacts.length);
  }, [sortedArtifacts.length]);

  const trendChart = useMemo(() => {
    const entries = Object.entries(trendsMap || {});
    const runList = [];
    const seriesMap = {};
    for (const [akey, pts] of entries) {
      if (!pts || pts.length === 0) continue;
      runList.push({ id: akey, name: akey });
      seriesMap[akey] = {
        x: pts.map((p) => Math.floor(Number(p.ts_ms) / 1000)),
        y: pts.map((p) => {
          const v = p[trendMetric];
          return v == null || !Number.isFinite(Number(v)) ? null : Number(v);
        }),
      };
    }
    return { runList, seriesMap };
  }, [trendsMap, trendMetric]);

  const kpis = overview.kpis || {};
  const hasCritic = (kpis.critic_coverage_pct || 0) > 0;

  if (subTab === "overview") {
    return html`
      <div class="stack">
        <div class="metrics-grid">
          <div class="stat-box card">
            <div class="stat-label">Artifact Games</div>
            <div class="stat-val mono">${(kpis.games || 0).toLocaleString()}</div>
          </div>
          <div class="stat-box card">
            <div class="stat-label">Tracked Artifacts</div>
            <div class="stat-val mono">${sortedArtifacts.length}</div>
          </div>
          <div class="stat-box card">
            <div class="stat-label">Avg Unlocked / Game</div>
            <div class="stat-val mono">
              ${kpis.avg_unlocked_per_game != null ? Number(kpis.avg_unlocked_per_game).toFixed(2) : "—"}
            </div>
          </div>
          <div class="stat-box card">
            <div class="stat-label">L2 / L3 Unlock Rate</div>
            <div class="stat-val mono">
              ${formatPct(kpis.l2_unlock_rate)} / ${formatPct(kpis.l3_unlock_rate)}
            </div>
          </div>
          <div class="stat-box card">
            <div class="stat-label">Critic Coverage</div>
            <div class="stat-val mono">
              ${hasCritic
                ? `${Number(kpis.critic_coverage_pct).toFixed(0)}% (${kpis.critic_perspective || "auto"})`
                : "None"}
            </div>
          </div>
        </div>

        ${loading
          ? html`<${MetaProgressBar}
              project=${project || ""}
              title="Generating artifact meta analytics…"
              compact=${sortedArtifacts.length > 0}
            />`
          : null}

        ${!loading && sortedArtifacts.length === 0
          ? html`
              <div class="card empty-state">
                <div style="font-weight:700; margin-bottom:4px;">No artifact meta telemetry matched these filters yet</div>
                <div style="font-size:12.5px;">
                  Include <code>"artifacts": [...]</code> per player in <code>tl.log_meta_games(...)</code> and optional definitions via
                  <code>tl.log_artifact_catalog(...)</code> to populate Dual Unlock WPA, Ridge Impact, Loadouts, and Card↔Artifact Synergy.
                </div>
              </div>
            `
          : html`
              <div class="card stack">
                <div class="space-between" style="flex-wrap:wrap; gap:8px;">
                  <div>
                    <strong>Artifact Quadrant (Pick/Unlock Rate vs Power)</strong>
                    <div class="muted" style="font-size:11.5px;">Click any artifact dot to open its full Artifact Dossier</div>
                  </div>
                  <div class="row" style="gap:6px; flex-wrap:wrap;">
                    <select
                      class="select"
                      style="width:auto;"
                      value=${quadrantX}
                      onChange=${(e) => setQuadrantX(e.target.value)}
                    >
                      <option value="pick_rate">X: Pick Rate</option>
                      <option value="unlock_rate">X: Unlock Rate</option>
                    </select>
                    <div class="tabs" style="margin-bottom:0;">
                      ${[
                        ["isolated_impact", "Est. Impact (β)"],
                        ["unlock_wpa", "Unlock WPA"],
                        ["survival_unlock_wpa", "Surv-Adj WPA"],
                        ["unlock_impact", "Unlock β"],
                        ["meta_war", "Meta WAR"],
                        ["equipped_wr", "Equip WR"],
                      ].map(
                        ([k, label]) => html`
                          <button
                            class=${`tab-btn ${quadrantY === k ? "active" : ""}`}
                            onClick=${() => setQuadrantY(k)}
                          >
                            ${label}
                          </button>
                        `
                      )}
                    </div>
                  </div>
                </div>
                <${QuadrantChart}
                  cards=${sortedArtifacts}
                  xMetric=${quadrantX}
                  yMetric=${quadrantY}
                  itemKeyField="artifact_key"
                  sampleLabel="equipped games"
                  theme=${theme}
                  height=${280}
                  onSelectCard=${onOpenArtifact}
                />
              </div>

              <div class="card stack">
                <div class="space-between" style="flex-wrap:wrap; gap:8px;">
                  <div>
                    <strong>All Artifacts Meta Table</strong>
                    <div class="muted" style="font-size:11.5px;">
                      Click any artifact row to inspect unlock funnel, near-miss progress, prerequisite cascade, and Card↔Artifact synergies
                    </div>
                  </div>
                  ${excludeMirrors
                    ? html`<span class="pill accent">Mirrors Excluded from Raw WR/WPA</span>`
                    : null}
                </div>
                <div class="table-wrap">
                  <table>
                    <thead>
                      <tr>
                        <th style="cursor:pointer;" onClick=${() => toggleSort("artifact_key")}>Artifact</th>
                        <th style="cursor:pointer;" onClick=${() => toggleSort("pick_rate")}>Pick %</th>
                        <th style="cursor:pointer;" onClick=${() => toggleSort("equipped_wr")}>Equip WR</th>
                        <th style="cursor:pointer;" onClick=${() => toggleSort("unlock_rate")}>Unlock %</th>
                        <th style="cursor:pointer;" onClick=${() => toggleSort("unlock_wpa")}>Unlock WPA</th>
                        <th style="cursor:pointer;" onClick=${() => toggleSort("survival_unlock_wpa")}>Surv-Adj WPA</th>
                        ${hasCritic
                          ? html`<th style="cursor:pointer;" onClick=${() => toggleSort("critic_unlock_wpa")}>Critic WPA</th>`
                          : null}
                        <th style="cursor:pointer;" onClick=${() => toggleSort("isolated_impact")}>Est. Impact</th>
                        <th style="cursor:pointer;" onClick=${() => toggleSort("meta_war")}>Meta WAR</th>
                        <th style="cursor:pointer;" onClick=${() => toggleSort("avg_triggers")}>Triggers/g</th>
                        <th>Top Synergy</th>
                      </tr>
                    </thead>
                    <tbody>
                      ${sortedArtifacts.map((a) => {
                        const isL1 = a.level === 1 && a.games_locked === 0;
                        const cat = a.catalog;
                        const criticMain = a.critic_unlock_wpa ?? a.critic_trigger_wpa;
                        return html`
                          <tr
                            key=${a.artifact_key}
                            style=${`cursor:pointer; ${a.games_equipped < 20 ? "opacity:0.75;" : ""}`}
                            onClick=${() => onOpenArtifact(a.artifact_key)}
                          >
                            <td>
                              <div class="row" style="gap:6px; align-items:center;">
                                ${levelPill(a.level)}
                                <span style="font-weight:700;">${a.display_name || a.artifact_key}</span>
                              </div>
                              <div class="muted" style="font-size:11px;">
                                ${a.domain ? `${a.domain}` : ""}${cat?.unlock_text ? ` · ${cat.unlock_text}` : ""}
                              </div>
                            </td>
                            <td class="mono">
                              ${formatPct(a.pick_rate)}
                              <div class="muted" style="font-size:10.5px;">${a.games_equipped}g</div>
                            </td>
                            <td
                              class="mono"
                              style=${wrStyle(a.equipped_wr)}
                              title=${a.equipped_ci_low != null ? `95% CI: ${formatPct(a.equipped_ci_low)}–${formatPct(a.equipped_ci_high)}` : ""}
                            >
                              ${formatPct(a.equipped_wr)}
                            </td>
                            <td class="mono">
                              ${formatPct(a.unlock_rate)}
                              <div class="muted" style="font-size:10.5px;">
                                ${isL1
                                  ? "Auto"
                                  : a.avg_unlock_round != null
                                    ? `Avg R${a.avg_unlock_round.toFixed(1)}`
                                    : `${a.games_unlocked} unl`}
                              </div>
                            </td>
                            <td class="mono" style=${signedStyle(a.unlock_wpa)}>
                              ${isL1 ? html`<span class="muted">L1</span>` : formatSignedPct(a.unlock_wpa)}
                              ${!isL1 && a.unlocked_wr != null
                                ? html`<div class="muted" style="font-size:10.5px;">Unl ${formatPct(a.unlocked_wr)}</div>`
                                : null}
                            </td>
                            <td
                              class="mono"
                              style=${signedStyle(a.survival_unlock_wpa)}
                              title=${a.survival_eligible_games > 0 ? `Games reaching ≥ R${Math.floor(a.median_unlock_round || 0)}: ${a.survival_unlocked_games} unl vs ${a.survival_locked_games} lkd` : ""}
                            >
                              ${isL1 ? html`<span class="muted">—</span>` : formatSignedPct(a.survival_unlock_wpa)}
                            </td>
                            ${hasCritic
                              ? html`<td class="mono" style=${signedStyle(criticMain, 0.01)}>
                                  ${formatSignedPct(criticMain, 2)}
                                  <div class="muted" style="font-size:10px;">
                                    ${a.critic_unlock_wpa != null ? "unlock" : a.critic_trigger_wpa != null ? "trigger" : ""}
                                  </div>
                                </td>`
                              : null}
                            <td class="mono" style=${signedStyle(a.isolated_impact, 0.015)}>
                              ${formatSignedPct(a.isolated_impact)}
                              ${a.unlock_impact != null
                                ? html`<div class="muted" style="font-size:10px;">Unl β ${formatSignedPct(a.unlock_impact)}</div>`
                                : null}
                            </td>
                            <td class="mono" style=${signedStyle(a.meta_war, 0.5)}>
                              ${a.meta_war != null ? `${a.meta_war > 0 ? "+" : ""}${a.meta_war.toFixed(2)}` : "—"}
                            </td>
                            <td class="mono">
                              ${a.avg_triggers.toFixed(2)}
                              ${a.avg_progress_pct_when_locked != null
                                ? html`<div class="muted" style="font-size:10px;">Fail ${formatPct(a.avg_progress_pct_when_locked)}</div>`
                                : null}
                            </td>
                            <td>
                              ${a.top_card_synergy
                                ? html`
                                    <span class="synergy-chip">
                                      <span>${a.top_card_synergy.display_name || a.top_card_synergy.card_key}</span>
                                      <span class="mono" style="color:var(--ok);">${formatSignedPct(a.top_card_synergy.lift)}</span>
                                    </span>
                                  `
                                : a.top_artifact_synergy
                                  ? html`
                                      <span class="synergy-chip">
                                        <span>${a.top_artifact_synergy.display_name || a.top_artifact_synergy.partner}</span>
                                        <span class="mono" style="color:var(--ok);">${formatSignedPct(a.top_artifact_synergy.lift)}</span>
                                      </span>
                                    `
                                  : html`<span class="muted">—</span>`}
                              ${a.top_unlock_enabler
                                ? html`<div class="muted" style="font-size:10px;">
                                    Enabler: ${a.top_unlock_enabler.display_name || a.top_unlock_enabler.card_key} (${formatSignedPct(a.top_unlock_enabler.unlock_rate_lift)})
                                  </div>`
                                : null}
                            </td>
                          </tr>
                        `;
                      })}
                    </tbody>
                  </table>
                </div>
              </div>
            `}
      </div>
    `;
  }

  if (subTab === "synergies") {
    const q = synSearch.trim().toLowerCase();
    const filterRows = (rows) =>
      (rows || []).filter((r) => {
        if (!q) return true;
        const a = (r.card_key || r.artifact_a || r.artifact || "").toLowerCase();
        const b = (r.artifact_key || r.artifact_b || r.opponent || "").toLowerCase();
        return a.includes(q) || b.includes(q);
      });

    const posRows = filterRows(synData.positive);
    const negRows = filterRows(synData.negative);

    const renderRow = (r) => {
      if (synLevel === "card_artifact") {
        return html`
          <tr>
            <td>
              <a href="javascript:void(0)" onClick=${() => onOpenCard && onOpenCard(r.card_key)}>
                ${r.card_display_name || r.card_key}
              </a>
              <span class="muted"> + </span>
              <a href="javascript:void(0)" onClick=${() => onOpenArtifact(r.artifact_key)}>
                ${r.artifact_display_name || r.artifact_key}
              </a>
            </td>
            <td class="mono">${r.games}</td>
            <td class="mono">${formatPct(r.win_rate)}</td>
            <td class="mono" style=${signedStyle(r.lift, 0.01)}>${formatSignedPct(r.lift)}</td>
            <td class="mono" style=${signedStyle(r.unlock_rate_lift, 0.015)}>
              ${r.unlock_rate_lift != null ? formatSignedPct(r.unlock_rate_lift) : "—"}
            </td>
          </tr>
        `;
      }
      const aKey = r.artifact_a || r.artifact;
      const aLbl = r.artifact_a_name || r.artifact_name || aKey;
      const bKey = r.artifact_b || r.opponent;
      const bLbl = r.artifact_b_name || r.opponent_name || bKey;
      return html`
        <tr>
          <td>
            <a href="javascript:void(0)" onClick=${() => onOpenArtifact(aKey)}>${aLbl}</a>
            <span class="muted"> ${synLevel === "artifact_counters" ? "vs" : "+"} </span>
            <a href="javascript:void(0)" onClick=${() => onOpenArtifact(bKey)}>${bLbl}</a>
          </td>
          <td class="mono">${r.games}</td>
          <td class="mono">${formatPct(r.win_rate)}</td>
          <td class="mono" style=${signedStyle(r.lift, 0.01)}>${formatSignedPct(r.lift)}</td>
          <td class="mono muted">${r.pmi != null ? r.pmi.toFixed(2) : "—"}</td>
        </tr>
      `;
    };

    return html`
      <div class="card stack">
        <div class="space-between" style="flex-wrap:wrap; gap:8px;">
          <div class="tabs" style="margin-bottom:0;">
            ${[
              ["card_artifact", "Card ↔ Artifact"],
              ["artifact_pair", "Artifact ↔ Artifact"],
              ["artifact_counters", "Opponent Artifact Counters"],
            ].map(
              ([k, label]) => html`
                <button
                  class=${`tab-btn ${synLevel === k ? "active" : ""}`}
                  onClick=${() => setSynLevel(k)}
                >
                  ${label}
                </button>
              `
            )}
          </div>
          <div style="min-width:180px;">
            <input
              class="input"
              placeholder="Filter pair by card or artifact…"
              value=${synSearch}
              onInput=${(e) => setSynSearch(e.target.value)}
            />
          </div>
        </div>

        <div class="grid-2">
          <div class="stack">
            <strong>
              ${synLevel === "artifact_counters" ? "Strongest Favorable Matchups" : "Top Positive Synergies"}
            </strong>
            ${posRows.length === 0
              ? html`<div class="muted">No qualifying pairs yet.</div>`
              : html`
                  <div class="table-wrap">
                    <table>
                      <thead>
                        <tr>
                          <th>${synLevel === "card_artifact" ? "Card + Artifact" : synLevel === "artifact_counters" ? "Artifact → Opponent" : "Artifact Pair"}</th>
                          <th>Games</th>
                          <th>WR</th>
                          <th>WR Lift</th>
                          <th>${synLevel === "card_artifact" ? "Δ Unlock" : "PMI"}</th>
                        </tr>
                      </thead>
                      <tbody>${posRows.slice(0, 25).map(renderRow)}</tbody>
                    </table>
                  </div>
                `}
          </div>

          <div class="stack">
            <strong>
              ${synLevel === "artifact_counters" ? "Hardest Opponent Counters" : "Anti-Synergies (Negative Lift)"}
            </strong>
            ${negRows.length === 0
              ? html`<div class="muted">No qualifying anti-synergies/counters yet.</div>`
              : html`
                  <div class="table-wrap">
                    <table>
                      <thead>
                        <tr>
                          <th>${synLevel === "card_artifact" ? "Card + Artifact" : synLevel === "artifact_counters" ? "Artifact vs Counter" : "Artifact Pair"}</th>
                          <th>Games</th>
                          <th>WR</th>
                          <th>WR Lift</th>
                          <th>${synLevel === "card_artifact" ? "Δ Unlock" : "PMI"}</th>
                        </tr>
                      </thead>
                      <tbody>${negRows.slice(0, 25).map(renderRow)}</tbody>
                    </table>
                  </div>
                `}
          </div>
        </div>
      </div>
    `;
  }

  // Patch Diff & Trends sub-tab
  return html`
    <div class="stack">
      <div class="card stack">
        <div class="space-between" style="flex-wrap:wrap; gap:8px;">
          <div>
            <strong>Artifact Patch-to-Patch Balance Diff</strong>
            <div class="muted" style="font-size:11.5px;">
              Compare unlock condition & ability changes alongside Pick %, Unlock %, Unlock WPA, Impact, and Meta WAR shifts
            </div>
          </div>
          <div class="row">
            <select class="select" style="width:auto;" value=${patchA} onChange=${(e) => setPatchA(e.target.value)}>
              ${(filtersMeta?.manifests || []).map(
                (m) => html`<option value=${m.manifest_hash}>From: ${m.patch_label || m.manifest_hash}</option>`
              )}
            </select>
            <span class="muted">→</span>
            <select class="select" style="width:auto;" value=${patchB} onChange=${(e) => setPatchB(e.target.value)}>
              ${(filtersMeta?.manifests || []).map(
                (m) => html`<option value=${m.manifest_hash}>To: ${m.patch_label || m.manifest_hash}</option>`
              )}
            </select>
          </div>
        </div>

        ${!patchDiff || (patchDiff.diffs || []).length === 0
          ? html`<div class="muted">Log artifact games across patches to compare balance changes.</div>`
          : html`
              <div class="table-wrap">
                <table>
                  <thead>
                    <tr>
                      <th>Artifact</th>
                      <th>Catalog Changes</th>
                      <th>Δ Pick</th>
                      <th>Unlock % (A → B)</th>
                      <th>Δ Unlock WPA</th>
                      <th>Δ Impact (β)</th>
                      <th>Δ Meta WAR</th>
                    </tr>
                  </thead>
                  <tbody>
                    ${patchDiff.diffs.map(
                      (d) => html`
                        <tr style="cursor:pointer;" onClick=${() => onOpenArtifact(d.artifact_key)}>
                          <td>
                            <div class="row" style="gap:6px; align-items:center;">
                              ${d.level ? levelPill(d.level) : null}
                              <span style="font-weight:700;">${d.display_name}</span>
                            </div>
                          </td>
                          <td>
                            ${(d.catalog_changes || []).length > 0
                              ? html`<div class="row" style="gap:4px; flex-wrap:wrap;">
                                  ${d.catalog_changes.map(
                                    (ch) => html`<span class="pill accent">
                                      ${ch.field}: ${String(ch.old ?? "—")}→${String(ch.new ?? "—")}
                                    </span>`
                                  )}
                                </div>`
                              : html`<span class="muted">—</span>`}
                          </td>
                          <td class="mono" style=${signedStyle(d.delta_pick, 0.02)}>
                            ${formatSignedPct(d.delta_pick)}
                          </td>
                          <td class="mono">
                            ${formatPct(d.unlock_rate_a)} → ${formatPct(d.unlock_rate_b)}
                            <span style=${`margin-left:5px; ${signedStyle(d.delta_unlock_rate, 0.02)}`}>
                              (${formatSignedPct(d.delta_unlock_rate)})
                            </span>
                          </td>
                          <td class="mono" style=${signedStyle(d.delta_unlock_wpa, 0.015)}>
                            ${formatSignedPct(d.delta_unlock_wpa)}
                          </td>
                          <td class="mono" style=${signedStyle(d.delta_impact, 0.015)}>
                            ${formatSignedPct(d.delta_impact)}
                          </td>
                          <td class="mono" style=${signedStyle(d.delta_meta_war, 0.4)}>
                            ${d.delta_meta_war != null ? `${d.delta_meta_war > 0 ? "+" : ""}${d.delta_meta_war.toFixed(2)}` : "—"}
                          </td>
                        </tr>
                      `
                    )}
                  </tbody>
                </table>
              </div>
            `}
      </div>

      <div class="card stack">
        <div class="space-between" style="flex-wrap:wrap; gap:8px;">
          <strong>Artifact Meta Trends Over Time</strong>
          <div class="tabs" style="margin-bottom:0;">
            ${[
              ["unlock_wpa", "Unlock WPA"],
              ["unlock_rate", "Unlock %"],
              ["equipped_wr", "Equip WR"],
              ["unlocked_wr", "Unlocked WR"],
              ["pick_rate", "Pick %"],
            ].map(
              ([k, label]) => html`
                <button
                  class=${`tab-btn ${trendMetric === k ? "active" : ""}`}
                  onClick=${() => setTrendMetric(k)}
                >
                  ${label}
                </button>
              `
            )}
          </div>
        </div>
        <div class="row" style="flex-wrap:wrap;">
          ${(overview.artifacts || []).slice(0, 14).map((a) => {
            const active = trendArts.includes(a.artifact_key);
            return html`
              <button
                class=${`tab-btn ${active ? "active" : ""}`}
                onClick=${() =>
                  setTrendArts((prev) =>
                    prev.includes(a.artifact_key)
                      ? prev.filter((x) => x !== a.artifact_key)
                      : [...prev, a.artifact_key].slice(0, 8)
                  )}
              >
                ${a.display_name || a.artifact_key}
              </button>
            `;
          })}
        </div>
        ${trendChart.runList.length > 0
          ? html`
              <${UPlotChart}
                title=${`${trendMetric.replace("_", " ")} Over Time`}
                seriesMap=${trendChart.seriesMap}
                runList=${trendChart.runList}
                xAxis="date"
                smoothing=${0}
                theme=${theme}
                height=${240}
              />
            `
          : html`<div class="muted">Not enough dated buckets yet for artifact time trends.</div>`}
      </div>
    </div>
  `;
}

export function LoadoutsMetaPanel({
  apiQueryStr,
  search,
  refreshNonce,
  onOpenArtifact,
  onCountChange,
}) {
  const [data, setData] = useState({ kpis: {}, loadouts: [], matchups: [] });
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    let cancelled = false;
    async function load() {
      setLoading(true);
      try {
        const res = await apiFetch(`/api/meta/artifacts/loadouts?${apiQueryStr}`);
        if (!cancelled) setData(res);
      } catch (err) {
        console.error("Failed loading artifact loadouts:", err);
      } finally {
        if (!cancelled) setLoading(false);
      }
    }
    load();
    return () => {
      cancelled = true;
    };
  }, [apiQueryStr, refreshNonce]);

  const filteredLoadouts = useMemo(() => {
    const q = (search || "").trim().toLowerCase();
    return (data.loadouts || []).filter((lo) => {
      if (!q) return true;
      return (
        lo.loadout_key.toLowerCase().includes(q) ||
        (lo.artifacts || []).some((a) =>
          (a.display_name || a.artifact_key).toLowerCase().includes(q)
        )
      );
    });
  }, [data.loadouts, search]);

  useEffect(() => {
    if (onCountChange) onCountChange(filteredLoadouts.length);
  }, [filteredLoadouts.length]);

  const matchupMap = useMemo(() => {
    const m = {};
    for (const row of data.matchups || []) {
      m[`${row.loadout_a}__VS__${row.loadout_b}`] = row;
    }
    return m;
  }, [data.matchups]);

  const topForMatrix = filteredLoadouts.slice(0, 8);
  const kpis = data.kpis || {};

  function shortLoadoutLabel(lo) {
    return (lo.artifacts || []).map((a) => a.display_name || a.artifact_key).join(" / ");
  }

  return html`
    <div class="stack">
      <div class="metrics-grid">
        <div class="stat-box card">
          <div class="stat-label">Artifact Games</div>
          <div class="stat-val mono">${(kpis.games || 0).toLocaleString()}</div>
        </div>
        <div class="stat-box card">
          <div class="stat-label">Tracked Loadouts</div>
          <div class="stat-val mono">${filteredLoadouts.length}</div>
        </div>
        <div class="stat-box card">
          <div class="stat-label">Avg Unlocked / Game</div>
          <div class="stat-val mono">
            ${kpis.avg_unlocked_per_game != null ? Number(kpis.avg_unlocked_per_game).toFixed(2) : "—"}
          </div>
        </div>
        <div class="stat-box card">
          <div class="stat-label">Global L2 / L3 Unlock</div>
          <div class="stat-val mono">
            ${formatPct(kpis.l2_unlock_rate)} / ${formatPct(kpis.l3_unlock_rate)}
          </div>
        </div>
      </div>

      ${loading
        ? html`<${MetaProgressBar}
            project=""
            title="Generating artifact loadout analytics…"
            compact=${filteredLoadouts.length > 0}
          />`
        : null}

      ${!loading && filteredLoadouts.length === 0
        ? html`
            <div class="card empty-state">
              <div style="font-weight:700; margin-bottom:4px;">No 3-artifact loadouts matched these filters yet</div>
              <div style="font-size:12.5px;">
                Once games with per-player artifact loadouts are logged, L1+L2+L3 trio performance, unlock cascades, and head-to-head matchups appear here.
              </div>
            </div>
          `
        : html`
            <div class="card stack">
              <div>
                <strong>3-Artifact Loadouts (L1 + L2 + L3 Trios)</strong>
                <div class="muted" style="font-size:11.5px;">
                  Click any artifact badge to open its Artifact Dossier
                </div>
              </div>
              <div class="table-wrap">
                <table>
                  <thead>
                    <tr>
                      <th>Loadout (L1 · L2 · L3)</th>
                      <th>Pick %</th>
                      <th>Win Rate</th>
                      <th>Avg Unl</th>
                      <th>L2 → L3 Cascade</th>
                      <th>Avg Unl Rounds</th>
                      <th>P1 / P2</th>
                      <th>Top Deck</th>
                    </tr>
                  </thead>
                  <tbody>
                    ${filteredLoadouts.map(
                      (lo) => html`
                        <tr key=${lo.loadout_key}>
                          <td>
                            <div class="row" style="gap:5px; flex-wrap:wrap;">
                              ${(lo.artifacts || []).map(
                                (a) => html`
                                  <button
                                    class="btn sm"
                                    style="padding:2px 7px; font-size:11.5px;"
                                    onClick=${() => onOpenArtifact(a.artifact_key)}
                                  >
                                    <span class="muted mono" style="margin-right:3px;">L${a.level}</span>
                                    ${a.display_name || a.artifact_key}
                                  </button>
                                `
                              )}
                            </div>
                          </td>
                          <td class="mono">
                            ${formatPct(lo.pick_rate)}
                            <div class="muted" style="font-size:10.5px;">${lo.games}g</div>
                          </td>
                          <td
                            class="mono"
                            style=${wrStyle(lo.win_rate)}
                            title=${lo.ci_low != null ? `95% CI: ${formatPct(lo.ci_low)}–${formatPct(lo.ci_high)}` : ""}
                          >
                            ${formatPct(lo.win_rate)}
                          </td>
                          <td class="mono">${lo.avg_unlocked.toFixed(2)} / ${(lo.artifacts || []).length}</td>
                          <td class="mono">
                            L2 ${formatPct(lo.l2_unlock_rate)} → L3 ${formatPct(lo.l3_unlock_rate)}
                            ${lo.l3_given_l2_rate != null
                              ? html`<div class="muted" style="font-size:10px;">P(L3|L2): ${formatPct(lo.l3_given_l2_rate)}</div>`
                              : null}
                          </td>
                          <td class="mono muted">
                            ${lo.avg_l2_unlock_round != null ? `R${lo.avg_l2_unlock_round.toFixed(1)}` : "—"} /
                            ${lo.avg_l3_unlock_round != null ? `R${lo.avg_l3_unlock_round.toFixed(1)}` : "—"}
                          </td>
                          <td class="mono">
                            ${formatPct(lo.p1_wr)} / ${formatPct(lo.p2_wr)}
                          </td>
                          <td class="muted" style="font-size:11.5px;">
                            ${lo.top_decks && lo.top_decks.length > 0 ? lo.top_decks[0].deck_name : "—"}
                          </td>
                        </tr>
                      `
                    )}
                  </tbody>
                </table>
              </div>
            </div>

            ${topForMatrix.length >= 2
              ? html`
                  <div class="card stack">
                    <div>
                      <strong>Loadout vs Loadout 1v1 Matchup Matrix</strong>
                      <div class="muted" style="font-size:11.5px;">
                        Row loadout win rate against column loadout (top ${topForMatrix.length} loadouts)
                      </div>
                    </div>
                    <div class="table-wrap">
                      <table>
                        <thead>
                          <tr>
                            <th>Row vs Column</th>
                            ${topForMatrix.map(
                              (col, idx) => html`<th title=${shortLoadoutLabel(col)}>#${idx + 1}</th>`
                            )}
                          </tr>
                        </thead>
                        <tbody>
                          ${topForMatrix.map(
                            (row, rIdx) => html`
                              <tr>
                                <td style="font-size:11.5px; font-weight:600; max-width:260px;">
                                  <span class="mono muted" style="margin-right:5px;">#${rIdx + 1}</span>
                                  ${shortLoadoutLabel(row)}
                                </td>
                                ${topForMatrix.map((col) => {
                                  const cell = matchupMap[`${row.loadout_key}__VS__${col.loadout_key}`];
                                  if (!cell) return html`<td class="mono muted">—</td>`;
                                  return html`
                                    <td
                                      class="mono"
                                      style=${row.loadout_key === col.loadout_key ? "color:var(--muted);" : wrStyle(cell.win_rate)}
                                      title=${`${cell.games} games`}
                                    >
                                      ${formatPct(cell.win_rate)}
                                      <div class="muted" style="font-size:10px;">${cell.games}g</div>
                                    </td>
                                  `;
                                })}
                              </tr>
                            `
                          )}
                        </tbody>
                      </table>
                    </div>
                  </div>
                `
              : null}
          `}
    </div>
  `;
}
