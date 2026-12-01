import {
  apiFetch,
  formatPct,
  formatSignedPct,
} from "../api.js";
import { QuadrantChart } from "../components/quadrant_chart.js";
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

export function UpgradesMetaPanel({
  apiQueryStr,
  filtersMeta,
  excludeMirrors,
  search,
  theme,
  refreshNonce,
  onOpenCard,
}) {
  const [data, setData] = useState({ kpis: {}, upgrades: [] });
  const [loading, setLoading] = useState(true);
  const [upgradeScope, setUpgradeScope] = useState("");
  const [upgradeType, setUpgradeType] = useState("");
  const [quadrantX, setQuadrantX] = useState("upgrade_rate");
  const [quadrantY, setQuadrantY] = useState("upgrade_wpa");
  const [sortBy, setSortBy] = useState("upgrade_wpa");
  const [sortDir, setSortDir] = useState("desc");

  useEffect(() => {
    let cancelled = false;
    async function load() {
      setLoading(true);
      try {
        const qs = new URLSearchParams(apiQueryStr || "");
        if (upgradeScope) qs.set("upgrade_scope", upgradeScope);
        if (upgradeType) qs.set("upgrade_type", upgradeType);
        const res = await apiFetch(`/api/meta/upgrades/overview?${qs.toString()}`);
        if (!cancelled) setData(res);
      } catch (err) {
        console.error("Failed loading card upgrades overview:", err);
      } finally {
        if (!cancelled) setLoading(false);
      }
    }
    load();
    return () => {
      cancelled = true;
    };
  }, [apiQueryStr, upgradeScope, upgradeType, refreshNonce]);

  function toggleSort(col) {
    if (sortBy === col) {
      setSortDir((d) => (d === "desc" ? "asc" : "desc"));
    } else {
      setSortBy(col);
      setSortDir("desc");
    }
  }

  const sortedUpgrades = useMemo(() => {
    const q = (search || "").trim().toLowerCase();
    const list = (data.upgrades || []).filter((u) => {
      if (!q) return true;
      return (
        u.card_key.toLowerCase().includes(q) ||
        (u.display_name || "").toLowerCase().includes(q) ||
        (u.upgrade_type || "").toLowerCase().includes(q) ||
        (u.top_source || "").toLowerCase().includes(q)
      );
    });
    list.sort((a, b) => {
      if (sortBy === "card_key") {
        return sortDir === "asc"
          ? a.card_key.localeCompare(b.card_key)
          : b.card_key.localeCompare(a.card_key);
      }
      const av = a[sortBy] == null ? -1e9 : Number(a[sortBy]);
      const bv = b[sortBy] == null ? -1e9 : Number(b[sortBy]);
      return sortDir === "asc" ? av - bv : bv - av;
    });
    return list;
  }, [data.upgrades, search, sortBy, sortDir]);

  const kpis = data.kpis || {};
  const hasCritic =
    (kpis.critic_upgrade_coverage_pct || 0) > 0 ||
    sortedUpgrades.some((u) => u.critic_play_wpa_delta != null || u.critic_upgrade_event_wpa != null);
  const upgradeTypes = filtersMeta?.upgrade_types || [];

  return html`
    <div class="stack">
      <div class="card row" style="gap:8px; flex-wrap:wrap; align-items:center; justify-content:space-between;">
        <div class="tabs" style="margin-bottom:0;">
          ${[
            ["", "All Upgradeable"],
            ["normal", "Normal (All Copies)"],
            ["unique", "Unique (1 Copy)"],
            ["continual", "Continual (+2/+3+)"],
            ["self", "Self-Upgrading"],
          ].map(
            ([k, label]) => html`
              <button
                class=${`tab-btn ${upgradeScope === k ? "active" : ""}`}
                onClick=${() => setUpgradeScope(k)}
              >
                ${label}
              </button>
            `
          )}
        </div>
        ${upgradeTypes.length > 0
          ? html`
              <select
                class="select"
                style="width:auto;"
                value=${upgradeType}
                onChange=${(e) => setUpgradeType(e.target.value)}
              >
                <option value="">All Upgrade Types</option>
                ${upgradeTypes.map((t) => html`<option value=${t}>Type: ${t}</option>`)}
              </select>
            `
          : null}
      </div>

      <div class="metrics-grid">
        <div class="stat-box card">
          <div class="stat-label">Games w/ Upgrades</div>
          <div class="stat-val mono">
            ${(kpis.upgrade_games || 0).toLocaleString()}
            <span class="muted" style="font-size:12px;"> / ${(kpis.games || 0).toLocaleString()}</span>
          </div>
        </div>
        <div class="stat-box card">
          <div class="stat-label">Upgraded Cards</div>
          <div class="stat-val mono">${sortedUpgrades.length}</div>
        </div>
        <div class="stat-box card">
          <div class="stat-label">Avg Upgrades / Player</div>
          <div class="stat-val mono">
            ${kpis.avg_upgrades_per_game != null ? Number(kpis.avg_upgrades_per_game).toFixed(2) : "—"}
          </div>
        </div>
        <div class="stat-box card">
          <div class="stat-label">Avg Wasted Upgrade %</div>
          <div class="stat-val mono">
            ${formatPct(kpis.avg_wasted_rate)}
          </div>
        </div>
        <div class="stat-box card">
          <div class="stat-label">Critic Upgrade Coverage</div>
          <div class="stat-val mono">
            ${(kpis.critic_upgrade_coverage_pct || 0) > 0
              ? `${Number(kpis.critic_upgrade_coverage_pct).toFixed(0)}%`
              : "None"}
          </div>
        </div>
      </div>

      ${!loading && sortedUpgrades.length === 0
        ? html`
            <div class="card empty-state">
              <div style="font-weight:700; margin-bottom:4px;">No card upgrade telemetry matched these filters yet</div>
              <div style="font-size:12.5px;">
                Tag <code>"upgrade_level": 1</code> (or 2, 3...) on <code>plays[]</code> and optionally log per-player
                <code>"upgrades": [...]</code> events in <code>tl.log_meta_games(...)</code> to rank upgrade targets,
                measure Dual Upgrade WPA, Normal vs Unique copy payoff, and Continual tier scaling.
              </div>
            </div>
          `
        : html`
            <div class="card stack">
              <div class="space-between" style="flex-wrap:wrap; gap:8px;">
                <div>
                  <strong>Upgrade Value Quadrant (Upgrade Frequency vs Power Gain)</strong>
                  <div class="muted" style="font-size:11.5px;">
                    Click any card dot to inspect its full Tier Scaling Breakdown (Base → +1 → +2 → +3+)
                  </div>
                </div>
                <div class="row" style="gap:6px; flex-wrap:wrap;">
                  <select
                    class="select"
                    style="width:auto;"
                    value=${quadrantX}
                    onChange=${(e) => setQuadrantX(e.target.value)}
                  >
                    <option value="upgrade_rate">X: Upgrade Rate</option>
                    <option value="upgraded_play_share">X: Upgraded Play Share</option>
                  </select>
                  <div class="tabs" style="margin-bottom:0;">
                    ${[
                      ["upgrade_wpa", "Upgrade WPA"],
                      ["survival_upgrade_wpa", "Surv-Adj WPA"],
                      ["upgrade_impact", "Upgrade β"],
                      ["critic_play_wpa_delta", "Critic Play Δ"],
                      ["upgrade_war", "Upgrade WAR"],
                      ["upgraded_played_wr", "Upg Play WR"],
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
                cards=${sortedUpgrades}
                xMetric=${quadrantX}
                yMetric=${quadrantY}
                itemKeyField="card_key"
                sampleLabel="upgraded games"
                theme=${theme}
                height=${280}
                onSelectCard=${onOpenCard}
              />
            </div>

            <div class="card stack">
              <div class="space-between" style="flex-wrap:wrap; gap:8px;">
                <div>
                  <strong>Upgrade Targets Ranking</strong>
                  <div class="muted" style="font-size:11.5px;">
                    Compares Upgraded vs Base-only plays, Survival-Adjusted WPA, Ridge β, Normal copy payoff, and wasted upgrade rate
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
                      <th style="cursor:pointer;" onClick=${() => toggleSort("card_key")}>Card</th>
                      <th style="cursor:pointer;" onClick=${() => toggleSort("upgrade_rate")}>Upg %</th>
                      <th style="cursor:pointer;" onClick=${() => toggleSort("upgraded_played_wr")}>Base → Upg WR</th>
                      <th style="cursor:pointer;" onClick=${() => toggleSort("upgrade_wpa")}>Upgrade WPA</th>
                      <th style="cursor:pointer;" onClick=${() => toggleSort("survival_upgrade_wpa")}>Surv-Adj WPA</th>
                      ${hasCritic
                        ? html`<th style="cursor:pointer;" onClick=${() => toggleSort("critic_play_wpa_delta")}>Critic Δ / Event</th>`
                        : null}
                      <th style="cursor:pointer;" onClick=${() => toggleSort("upgrade_impact")}>Est. Upg β</th>
                      <th style="cursor:pointer;" onClick=${() => toggleSort("copies_cashed_in")}>Copies / Waste</th>
                      <th style="cursor:pointer;" onClick=${() => toggleSort("max_upgrade_level_seen")}>Tier / Turn</th>
                      <th>Top Source</th>
                    </tr>
                  </thead>
                  <tbody>
                    ${sortedUpgrades.map((u) => {
                      const highWaste = u.wasted_upgrade_rate != null && u.wasted_upgrade_rate >= 0.25;
                      return html`
                        <tr
                          key=${u.card_key}
                          style=${`cursor:pointer; ${u.games_upgraded < 15 ? "opacity:0.75;" : ""}`}
                          onClick=${() => onOpenCard(u.card_key)}
                        >
                          <td>
                            <div class="row" style="gap:5px; align-items:center; flex-wrap:wrap;">
                              <span style="font-weight:700;">${u.display_name || u.card_key}</span>
                              ${u.is_unique
                                ? html`<span class="pill warning" style="padding:1px 5px; font-size:10px;" title="Unique card: upgraded 1 copy at a time">Unique</span>`
                                : html`<span class="pill" style="padding:1px 5px; font-size:10px;" title="Normal card: upgrades all copies for the game">All Copies</span>`}
                              ${u.continual_upgrade
                                ? html`<span class="pill accent" style="padding:1px 5px; font-size:10px;">Continual</span>`
                                : null}
                            </div>
                            <div class="muted" style="font-size:11px;">
                              ${u.upgrade_type ? `${u.upgrade_type}` : ""}${u.is_self_upgrading ? " · Self" : ""}${u.upgrade_requirement ? ` · ${u.upgrade_requirement}` : ""}
                            </div>
                          </td>
                          <td class="mono">
                            ${formatPct(u.upgrade_rate)}
                            <div class="muted" style="font-size:10.5px;">${u.games_upgraded}g</div>
                          </td>
                          <td class="mono">
                            <span class="muted">${formatPct(u.base_only_played_wr)}</span>
                            <span class="muted"> → </span>
                            <span style=${wrStyle(u.upgraded_played_wr)}>${formatPct(u.upgraded_played_wr)}</span>
                            <div class="muted" style="font-size:10px;">
                              ${u.games_played_base_only}b / ${u.games_played_upgraded}u
                            </div>
                          </td>
                          <td
                            class="mono"
                            style=${signedStyle(u.upgrade_wpa)}
                            title=${u.upgrade_wpa_raw != null ? `Raw: ${formatSignedPct(u.upgrade_wpa_raw)}` : ""}
                          >
                            ${formatSignedPct(u.upgrade_wpa)}
                          </td>
                          <td
                            class="mono"
                            style=${signedStyle(u.survival_upgrade_wpa)}
                            title=${u.survival_eligible_games > 0 ? `Games reaching ≥ T${Math.floor(u.median_upgrade_turn || 0)}: ${u.survival_upgraded_games} upg vs ${u.survival_base_games} base` : ""}
                          >
                            ${formatSignedPct(u.survival_upgrade_wpa)}
                          </td>
                          ${hasCritic
                            ? html`<td class="mono">
                                <span style=${signedStyle(u.critic_play_wpa_delta, 0.01)}>
                                  ${formatSignedPct(u.critic_play_wpa_delta, 2)}
                                </span>
                                ${u.critic_upgrade_event_wpa != null
                                  ? html`<div class="muted" style="font-size:10px;">
                                      Ev: ${formatSignedPct(u.critic_upgrade_event_wpa, 2)}
                                    </div>`
                                  : null}
                              </td>`
                            : null}
                          <td class="mono" style=${signedStyle(u.upgrade_impact, 0.015)}>
                            ${formatSignedPct(u.upgrade_impact)}
                            ${u.upgrade_war != null
                              ? html`<div class="muted" style="font-size:10px;">
                                  WAR ${u.upgrade_war > 0 ? "+" : ""}${u.upgrade_war.toFixed(2)}
                                </div>`
                              : null}
                          </td>
                          <td class="mono">
                            ${u.copies_cashed_in != null ? `${u.copies_cashed_in.toFixed(2)}x` : "—"}
                            <div
                              style=${`font-size:10.5px; ${highWaste ? "color: var(--danger); font-weight:700;" : "color: var(--muted);"}`}
                              title="Upgraded in-game but 0 upgraded copies played"
                            >
                              Waste ${formatPct(u.wasted_upgrade_rate)}
                            </div>
                          </td>
                          <td class="mono">
                            +${u.max_upgrade_level_seen}
                            <div class="muted" style="font-size:10.5px;">
                              ${u.avg_upgrade_turn != null ? `T${u.avg_upgrade_turn.toFixed(1)}` : "—"}
                            </div>
                          </td>
                          <td class="muted" style="font-size:11.5px;">
                            ${u.top_source || "—"}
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
