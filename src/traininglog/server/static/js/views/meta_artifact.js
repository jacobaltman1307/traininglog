import {
  apiFetch,
  formatPct,
  formatSignedPct,
} from "../api.js";
import { MetaProgressBar } from "../components/meta_progress.js";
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

function levelBadge(lvl) {
  if (lvl === 1) return html`<span class="pill ok">L1 · Auto-Unlocked</span>`;
  if (lvl === 2) return html`<span class="pill accent">L2 · Mid-Tier</span>`;
  if (lvl === 3) return html`<span class="pill warning">L3 · Capstone</span>`;
  return html`<span class="pill">L${lvl ?? "?"}</span>`;
}

export function MetaArtifactView({
  artifactKey,
  queryStr = "",
  theme,
  onBack,
  onOpenArtifact,
  onOpenCard,
}) {
  const baseParams = useMemo(() => new URLSearchParams(queryStr || ""), [queryStr]);
  const [manifestOverride, setManifestOverride] = useState(
    baseParams.get("manifest_hash") || ""
  );
  const [filtersMeta, setFiltersMeta] = useState(null);
  const [detail, setDetail] = useState(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");

  useEffect(() => {
    setManifestOverride(baseParams.get("manifest_hash") || "");
  }, [artifactKey, queryStr]);

  useEffect(() => {
    let cancelled = false;
    async function load() {
      setLoading(true);
      setError("");
      try {
        const proj = baseParams.get("project");
        const fqs = proj ? `?project=${encodeURIComponent(proj)}` : "";
        const qs = new URLSearchParams(baseParams.toString());
        qs.delete("tab");
        qs.delete("entity");
        qs.delete("q");
        qs.delete("artifact_level");
        qs.delete("domain");
        if (manifestOverride) qs.set("manifest_hash", manifestOverride);

        const [fRes, dRes] = await Promise.all([
          apiFetch(`/api/meta/filters${fqs}`),
          apiFetch(`/api/meta/artifacts/${encodeURIComponent(artifactKey)}?${qs.toString()}`),
        ]);
        if (!cancelled) {
          setFiltersMeta(fRes);
          setDetail(dRes);
        }
      } catch (err) {
        if (!cancelled) setError(err.message || "Failed loading artifact dossier");
      } finally {
        if (!cancelled) setLoading(false);
      }
    }
    load();
    return () => {
      cancelled = true;
    };
  }, [artifactKey, queryStr, manifestOverride]);

  const unlockRoundChart = useMemo(() => {
    const uc = detail?.unlock_round_curve || [];
    if (uc.length === 0) return { runList: [], seriesMap: {} };
    const xs = uc.map((t) => Number(t.round));
    return {
      runList: [
        { id: "wr", name: "Win Rate %" },
        { id: "share", name: "Unlock Share %" },
      ],
      seriesMap: {
        wr: { x: xs, y: uc.map((t) => (t.win_rate != null ? t.win_rate * 100 : null)) },
        share: { x: xs, y: uc.map((t) => (t.share != null ? t.share * 100 : 0)) },
      },
    };
  }, [detail]);

  const triggerRoundChart = useMemo(() => {
    const tc = detail?.trigger_round_curve || [];
    if (tc.length === 0) return { runList: [], seriesMap: {} };
    const xs = tc.map((t) => Number(t.round));
    return {
      runList: [
        { id: "wr", name: "Win Rate %" },
        { id: "share", name: "Trigger Share %" },
      ],
      seriesMap: {
        wr: { x: xs, y: tc.map((t) => (t.win_rate != null ? t.win_rate * 100 : null)) },
        share: { x: xs, y: tc.map((t) => (t.share != null ? t.share * 100 : 0)) },
      },
    };
  }, [detail]);

  const trendChart = useMemo(() => {
    const tr = detail?.trend || [];
    if (tr.length < 2) return { runList: [], seriesMap: {} };
    const xs = tr.map((p) => Math.floor(Number(p.ts_ms) / 1000));
    const isL1 = detail?.artifact?.level === 1;
    return {
      runList: isL1
        ? [
            { id: "eq", name: "Equipped WR %" },
            { id: "pick", name: "Pick Rate %" },
          ]
        : [
            { id: "eq", name: "Equipped WR %" },
            { id: "un", name: "Unlock Rate %" },
            { id: "wpa", name: "Unlock WPA %" },
            { id: "pick", name: "Pick Rate %" },
          ],
      seriesMap: isL1
        ? {
            eq: { x: xs, y: tr.map((p) => (p.equipped_wr != null ? p.equipped_wr * 100 : null)) },
            pick: { x: xs, y: tr.map((p) => p.pick_rate * 100) },
          }
        : {
            eq: { x: xs, y: tr.map((p) => (p.equipped_wr != null ? p.equipped_wr * 100 : null)) },
            un: { x: xs, y: tr.map((p) => p.unlock_rate * 100) },
            wpa: { x: xs, y: tr.map((p) => (p.unlock_wpa != null ? p.unlock_wpa * 100 : null)) },
            pick: { x: xs, y: tr.map((p) => p.pick_rate * 100) },
          },
    };
  }, [detail]);

  const art = detail?.artifact;
  const cat = art?.catalog;
  const funnel = detail?.funnel;
  const seat = detail?.seat_split;
  const isUnlockable = art && (art.level > 1 || art.games_locked > 0);

  return html`
    <div class="stack">
      <div class="space-between" style="flex-wrap:wrap; gap:8px;">
        <div class="row">
          <button class="btn sm" onClick=${() => onBack(queryStr)}>← Back to Artifacts</button>
          <div>
            <h2 style="margin:0; font-size:18px;">
              ${art ? art.display_name || art.artifact_key : artifactKey}
            </h2>
            ${art && art.display_name !== art.artifact_key
              ? html`<div class="mono muted" style="font-size:11px;">${art.artifact_key}</div>`
              : null}
          </div>
        </div>
        ${(filtersMeta?.manifests || []).length > 0
          ? html`
              <select
                class="select"
                style="width:auto;"
                value=${manifestOverride}
                onChange=${(e) => setManifestOverride(e.target.value)}
              >
                <option value="all">All Patches</option>
                ${(filtersMeta.manifests || []).map(
                  (m) => html`<option value=${m.manifest_hash}>
                    ${m.patch_label ? `${m.patch_label} (${m.manifest_hash})` : m.manifest_hash}
                  </option>`
                )}
              </select>
            `
          : null}
      </div>

      ${loading
        ? html`<${MetaProgressBar}
            project=${baseParams.get("project") || ""}
            title=${`Generating artifact dossier for ${artifactKey}…`}
          />`
        : error
          ? html`<div class="card pill critical">${error}</div>`
          : html`
              <div class="card stack" style="gap:6px;">
                <div class="row" style="flex-wrap:wrap; gap:6px;">
                  ${levelBadge(art.level)}
                  ${art.domain ? html`<span class="pill">${art.domain}</span>` : null}
                  ${cat?.unlock_text
                    ? html`<span class="pill accent">Unlock: ${cat.unlock_text}${cat.unlock_scope ? ` (${cat.unlock_scope})` : ""}</span>`
                    : null}
                  ${cat?.unlock_event && cat?.unlock_amount != null
                    ? html`<span class="pill mono">${cat.unlock_event} ×${cat.unlock_amount}</span>`
                    : null}
                  ${cat?.ability_value != null
                    ? html`<span class="pill mono">Val: ${cat.ability_value}${cat.ability_value_aux != null ? ` / ${cat.ability_value_aux}` : ""}</span>`
                    : null}
                </div>
                ${cat?.text ? html`<div style="font-size:13px;">${cat.text}</div>` : null}
              </div>

              <div class="metrics-grid">
                <div class="stat-box card">
                  <div class="stat-label">Equipped Win Rate</div>
                  <div class="stat-val mono">${formatPct(art.equipped_wr)}</div>
                  <div class="muted mono" style="font-size:10.5px;">
                    ${art.equipped_ci_low != null
                      ? `95% CI: ${formatPct(art.equipped_ci_low)}–${formatPct(art.equipped_ci_high)}`
                      : `${art.games_equipped} equipped`}
                  </div>
                </div>

                <div class="stat-box card">
                  <div class="stat-label">Unlock Rate</div>
                  <div class="stat-val mono">${formatPct(art.unlock_rate)}</div>
                  <div class="muted mono" style="font-size:10.5px;">
                    ${isUnlockable
                      ? `Avg R${art.avg_unlock_round != null ? art.avg_unlock_round.toFixed(1) : "—"} · Med R${art.median_unlock_round != null ? art.median_unlock_round.toFixed(1) : "—"}`
                      : "Starts unlocked (L1)"}
                  </div>
                </div>

                <div class="stat-box card">
                  <div class="stat-label">Unlock WPA (Empirical)</div>
                  <div class="stat-val mono" style=${signedStyle(art.unlock_wpa)}>
                    ${isUnlockable ? formatSignedPct(art.unlock_wpa) : "N/A (L1)"}
                  </div>
                  <div class="muted mono" style="font-size:10.5px;">
                    ${isUnlockable
                      ? `Surv-Adj: ${formatSignedPct(art.survival_unlock_wpa)} · Raw: ${formatSignedPct(art.unlock_wpa_raw)}`
                      : `Trigger Lift: ${formatSignedPct(art.trigger_lift)}`}
                  </div>
                </div>

                <div class="stat-box card">
                  <div class="stat-label">Critic WPA (Unlock / Trigger)</div>
                  <div class="stat-val mono" style=${signedStyle(art.critic_unlock_wpa ?? art.critic_trigger_wpa, 0.01)}>
                    ${art.critic_unlock_wpa != null
                      ? formatSignedPct(art.critic_unlock_wpa, 2)
                      : art.critic_trigger_wpa != null
                        ? formatSignedPct(art.critic_trigger_wpa, 2)
                        : "—"}
                  </div>
                  <div class="muted mono" style="font-size:10.5px;">
                    ${art.critic_unlock_samples > 0
                      ? `Unlock (${art.critic_unlock_samples}) · Trig/g: ${formatSignedPct(art.critic_trigger_wpa_per_game, 2)}`
                      : art.critic_trigger_samples > 0
                        ? `Per trigger (${art.critic_trigger_samples}) · /g: ${formatSignedPct(art.critic_trigger_wpa_per_game, 2)}`
                        : "No critic values logged"}
                  </div>
                </div>

                <div class="stat-box card">
                  <div class="stat-label">Est. Impact (β)</div>
                  <div class="stat-val mono" style=${signedStyle(art.isolated_impact)}>
                    ${formatSignedPct(art.isolated_impact)}
                  </div>
                  <div class="muted mono" style="font-size:10.5px;">
                    ${art.unlock_impact != null
                      ? `Unlock β: ${formatSignedPct(art.unlock_impact)}`
                      : "Card & rating adjusted"}
                  </div>
                </div>

                <div class="stat-box card">
                  <div class="stat-label">Meta WAR</div>
                  <div class="stat-val mono" style=${signedStyle(art.meta_war, 0.5)}>
                    ${art.meta_war != null ? `${art.meta_war > 0 ? "+" : ""}${art.meta_war.toFixed(2)}` : "—"}
                  </div>
                  <div class="muted mono" style="font-size:10.5px;">
                    Pick: ${formatPct(art.pick_rate)} · ${art.avg_triggers.toFixed(2)} trig/g
                  </div>
                </div>
              </div>

              <div class="grid-2">
                <div class="card stack">
                  <strong>Unlock & Trigger Funnel</strong>
                  <div class="funnel-list">
                    ${[
                      ["Equipped", funnel.equipped, funnel.equipped_wr, 1.0],
                      ...(funnel.prereq_met > 0
                        ? [["Prereq Met (L2)", funnel.prereq_met, null, funnel.equipped ? funnel.prereq_met / funnel.equipped : 0]]
                        : []),
                      ["Unlocked", funnel.unlocked, funnel.unlocked_wr, funnel.equipped ? funnel.unlocked / funnel.equipped : 0],
                      ["Triggered (≥1x)", funnel.triggered, funnel.triggered_wr, funnel.equipped ? funnel.triggered / funnel.equipped : 0],
                      ...(funnel.locked > 0
                        ? [["Never Unlocked", funnel.locked, funnel.locked_wr, funnel.equipped ? funnel.locked / funnel.equipped : 0]]
                        : []),
                    ].map(
                      ([lbl, cnt, wr, ratio]) => html`
                        <div class="funnel-row">
                          <span>${lbl}</span>
                          <div class="prob-bar-track">
                            <div
                              class="prob-bar-fill"
                              style=${`width:${Math.max(2, Math.min(100, ratio * 100))}%`}
                            ></div>
                          </div>
                          <span class="mono">${cnt}g${wr != null ? ` · ${formatPct(wr)}` : ""}</span>
                        </div>
                      `
                    )}
                  </div>

                  ${isUnlockable && funnel.locked > 0
                    ? html`
                        <div class="stack" style="gap:4px; margin-top:6px; padding-top:8px; border-top:1px solid var(--border);">
                          <strong style="font-size:12px;">Failed-Unlock & Prerequisite Diagnostics</strong>
                          <div class="muted mono" style="font-size:11.5px;">
                            Avg Progress When Locked: ${art.avg_progress_when_locked != null ? art.avg_progress_when_locked.toFixed(2) : "—"}
                            ${art.avg_progress_pct_when_locked != null ? ` (${formatPct(art.avg_progress_pct_when_locked)})` : ""} ·
                            Near-Miss (≥50%): ${formatPct(art.near_miss_rate)}
                          </div>
                          ${art.prereq_met_games > 0 || art.prereq_blocked_games > 0
                            ? html`
                                <div class="muted mono" style="font-size:11.5px;">
                                  P(Unlock | Prereq Met): ${formatPct(art.unlock_rate_given_prereq)} ·
                                  Blocked by L2: ${formatPct(art.prereq_blocked_rate)} (${art.prereq_blocked_games}g)
                                  ${art.avg_rounds_after_prereq != null ? ` · +${art.avg_rounds_after_prereq.toFixed(1)}r after L2` : ""}
                                </div>
                              `
                            : null}
                          ${art.survival_eligible_games > 0
                            ? html`
                                <div class="muted mono" style="font-size:11.5px;">
                                  Survival-Adj (games ≥ R${Math.floor(art.median_unlock_round || 0)}):
                                  <span style=${signedStyle(art.survival_unlock_wpa)}> ${formatSignedPct(art.survival_unlock_wpa)}</span>
                                  (${art.survival_unlocked_games} unl vs ${art.survival_locked_games} lkd)
                                </div>
                              `
                            : null}
                        </div>
                      `
                    : null}
                </div>

                <div class="card stack">
                  <strong>P1 vs P2 Seat Split & Trigger Activity</strong>
                  <div class="grid-2">
                    <div class="stat-box">
                      <div class="stat-label">Player 1 (First)</div>
                      <div class="stat-val mono">${formatPct(seat.p1_wr)}</div>
                      <div class="muted mono" style="font-size:11px;">
                        ${seat.p1_games}g · Unl ${formatPct(seat.p1_unlock_rate)}
                      </div>
                    </div>
                    <div class="stat-box">
                      <div class="stat-label">Player 2 (Second)</div>
                      <div class="stat-val mono">${formatPct(seat.p2_wr)}</div>
                      <div class="muted mono" style="font-size:11px;">
                        ${seat.p2_games}g · Unl ${formatPct(seat.p2_unlock_rate)}
                      </div>
                    </div>
                  </div>
                  <div class="muted mono" style="font-size:12px;">
                    Seat Delta (P1 − P2): <span style=${signedStyle(seat.seat_delta)}>${formatSignedPct(seat.seat_delta)}</span>
                  </div>
                  <div class="muted mono" style="font-size:12px;">
                    Avg Triggers: ${art.avg_triggers.toFixed(2)}/g
                    ${art.avg_triggers_when_unlocked != null ? ` (${art.avg_triggers_when_unlocked.toFixed(2)} when unlocked)` : ""} ·
                    Trigger Rate: ${formatPct(art.trigger_rate)}
                  </div>
                  <div class="muted mono" style="font-size:12px;">
                    Triggered WR: ${formatPct(art.triggered_wr)} vs Untriggered: ${formatPct(art.untriggered_wr)}
                    (Lift: <span style=${signedStyle(art.trigger_lift)}>${formatSignedPct(art.trigger_lift)}</span>)
                  </div>
                </div>
              </div>

              <div class="grid-2">
                <div class="card stack">
                  <strong>Card Synergies (WR Lift When Drawn Together)</strong>
                  ${(detail.card_synergies?.positive || []).length === 0 &&
                  (detail.card_synergies?.negative || []).length === 0
                    ? html`<div class="muted">Not enough co-occurrence samples with cards yet.</div>`
                    : html`
                        <div class="table-wrap">
                          <table>
                            <thead>
                              <tr>
                                <th>Card</th>
                                <th>WR</th>
                                <th>WR Lift</th>
                                <th>Games</th>
                              </tr>
                            </thead>
                            <tbody>
                              ${[
                                ...(detail.card_synergies?.positive || []).slice(0, 8),
                                ...(detail.card_synergies?.negative || []).slice(0, 3),
                              ].map(
                                (c) => html`
                                  <tr>
                                    <td>
                                      <a href="javascript:void(0)" onClick=${() => onOpenCard && onOpenCard(c.card_key)}>
                                        ${c.display_name || c.card_key}
                                      </a>
                                    </td>
                                    <td class="mono">${formatPct(c.win_rate)}</td>
                                    <td class="mono" style=${signedStyle(c.lift, 0.01)}>${formatSignedPct(c.lift)}</td>
                                    <td class="mono muted">${c.games}</td>
                                  </tr>
                                `
                              )}
                            </tbody>
                          </table>
                        </div>
                      `}
                </div>

                <div class="card stack">
                  <strong>Top Unlock Enablers (Cards Boosting Unlock Rate & Speed)</strong>
                  ${!isUnlockable
                    ? html`<div class="muted">Level 1 artifacts start unlocked automatically.</div>`
                    : (detail.unlock_enablers || []).length === 0
                      ? html`<div class="muted">Not enough card co-occurrence samples yet.</div>`
                      : html`
                          <div class="table-wrap">
                            <table>
                              <thead>
                                <tr>
                                  <th>Card</th>
                                  <th>Unlock %</th>
                                  <th>Δ Unlock</th>
                                  <th>Δ Speed</th>
                                  <th>Games</th>
                                </tr>
                              </thead>
                              <tbody>
                                ${(detail.unlock_enablers || []).slice(0, 10).map(
                                  (c) => html`
                                    <tr>
                                      <td>
                                        <a href="javascript:void(0)" onClick=${() => onOpenCard && onOpenCard(c.card_key)}>
                                          ${c.display_name || c.card_key}
                                        </a>
                                      </td>
                                      <td class="mono">${formatPct(c.unlock_rate)}</td>
                                      <td class="mono" style=${signedStyle(c.unlock_rate_lift, 0.015)}>
                                        ${formatSignedPct(c.unlock_rate_lift)}
                                      </td>
                                      <td class="mono" style=${signedStyle(c.unlock_speed_delta != null ? -c.unlock_speed_delta : null, 0.2)}>
                                        ${c.unlock_speed_delta != null
                                          ? `${c.unlock_speed_delta > 0 ? "+" : ""}${c.unlock_speed_delta.toFixed(1)}r`
                                          : "—"}
                                      </td>
                                      <td class="mono muted">${c.games}</td>
                                    </tr>
                                  `
                                )}
                              </tbody>
                            </table>
                          </div>
                        `}
                </div>
              </div>

              <div class="grid-2">
                <div class="card stack">
                  <strong>Artifact ↔ Artifact Pairings</strong>
                  ${(detail.artifact_synergies?.positive || []).length === 0 &&
                  (detail.artifact_synergies?.negative || []).length === 0
                    ? html`<div class="muted">Not enough paired artifact samples yet.</div>`
                    : html`
                        <div class="table-wrap">
                          <table>
                            <thead>
                              <tr>
                                <th>Partner Artifact</th>
                                <th>WR</th>
                                <th>Lift</th>
                                <th>Games</th>
                              </tr>
                            </thead>
                            <tbody>
                              ${[
                                ...(detail.artifact_synergies?.positive || []).slice(0, 8),
                                ...(detail.artifact_synergies?.negative || []).slice(0, 4),
                              ].map(
                                (p) => html`
                                  <tr>
                                    <td>
                                      <a href="javascript:void(0)" onClick=${() => onOpenArtifact && onOpenArtifact(p.partner)}>
                                        ${p.display_name || p.partner}
                                      </a>
                                    </td>
                                    <td class="mono">${formatPct(p.win_rate)}</td>
                                    <td class="mono" style=${signedStyle(p.lift, 0.01)}>${formatSignedPct(p.lift)}</td>
                                    <td class="mono muted">${p.games}</td>
                                  </tr>
                                `
                              )}
                            </tbody>
                          </table>
                        </div>
                      `}
                </div>

                <div class="card stack">
                  <strong>Opponent Artifact Matchups</strong>
                  ${(detail.counters?.worst_against || []).length === 0 &&
                  (detail.counters?.best_against || []).length === 0
                    ? html`<div class="muted">Not enough 1v1 opponent artifact samples yet.</div>`
                    : html`
                        <div class="table-wrap">
                          <table>
                            <thead>
                              <tr>
                                <th>Opponent Artifact</th>
                                <th>Type</th>
                                <th>WR</th>
                                <th>Δ vs Exp</th>
                                <th>Games</th>
                              </tr>
                            </thead>
                            <tbody>
                              ${[
                                ...(detail.counters?.worst_against || []).slice(0, 5).map((c) => ({ ...c, kind: "Countered By" })),
                                ...(detail.counters?.best_against || []).slice(0, 5).map((c) => ({ ...c, kind: "Strong Into" })),
                              ].map(
                                (c) => html`
                                  <tr>
                                    <td>
                                      <a href="javascript:void(0)" onClick=${() => onOpenArtifact && onOpenArtifact(c.opponent)}>
                                        ${c.display_name || c.opponent}
                                      </a>
                                    </td>
                                    <td>
                                      <span class=${`pill ${c.lift < 0 ? "danger" : "ok"}`}>${c.kind}</span>
                                    </td>
                                    <td class="mono">${formatPct(c.win_rate)}</td>
                                    <td class="mono" style=${signedStyle(c.lift, 0.01)}>${formatSignedPct(c.lift)}</td>
                                    <td class="mono muted">${c.games}</td>
                                  </tr>
                                `
                              )}
                            </tbody>
                          </table>
                        </div>
                      `}
                </div>
              </div>

              <div class="grid-2">
                <div class="card stack">
                  <strong>Unlock Round Timing Curve</strong>
                  ${unlockRoundChart.runList.length > 0
                    ? html`
                        <${UPlotChart}
                          title="Unlock Share % & Win Rate % by Unlock Round"
                          seriesMap=${unlockRoundChart.seriesMap}
                          runList=${unlockRoundChart.runList}
                          xAxis="round"
                          smoothing=${0}
                          theme=${theme}
                          height=${210}
                        />
                      `
                    : triggerRoundChart.runList.length > 0
                      ? html`
                          <${UPlotChart}
                            title="Trigger Share % & Win Rate % by Round"
                            seriesMap=${triggerRoundChart.seriesMap}
                            runList=${triggerRoundChart.runList}
                            xAxis="round"
                            smoothing=${0}
                            theme=${theme}
                            height=${210}
                          />
                        `
                      : html`<div class="muted">No round-level unlock/trigger timing recorded.</div>`}
                </div>

                <div class="card stack">
                  <strong>Top Decks & Loadouts Featuring This Artifact</strong>
                  ${(detail.top_decks || []).length === 0
                    ? html`<div class="muted">No deck names recorded.</div>`
                    : html`
                        <div class="table-wrap">
                          <table>
                            <thead>
                              <tr>
                                <th>Deck</th>
                                <th>Games</th>
                                <th>WR</th>
                                <th>Unlock %</th>
                              </tr>
                            </thead>
                            <tbody>
                              ${detail.top_decks.map(
                                (d) => html`
                                  <tr>
                                    <td style="font-weight:600;">${d.deck_name}</td>
                                    <td class="mono">${d.games}</td>
                                    <td class="mono">${formatPct(d.win_rate)}</td>
                                    <td class="mono">${formatPct(d.unlock_rate)}</td>
                                  </tr>
                                `
                              )}
                            </tbody>
                          </table>
                        </div>
                      `}
                </div>
              </div>

              ${trendChart.runList.length > 0
                ? html`
                    <div class="card stack">
                      <strong>Historical Trend</strong>
                      <${UPlotChart}
                        title="Equipped WR %, Unlock %, Unlock WPA %, and Pick % Over Time"
                        seriesMap=${trendChart.seriesMap}
                        runList=${trendChart.runList}
                        xAxis="date"
                        smoothing=${0}
                        theme=${theme}
                        height=${210}
                      />
                    </div>
                  `
                : null}
            `}
    </div>
  `;
}
