import { apiFetch } from "../api.js";
import { html, useEffect, useState } from "../../vendor/ui.mjs";

export function MetaProgressBar({
  project = "",
  title = "Generating meta analytics…",
  compact = false,
}) {
  const [prog, setProg] = useState(null);
  const [elapsedSec, setElapsedSec] = useState(0);

  useEffect(() => {
    let cancelled = false;
    const startedAt = Date.now();

    async function poll() {
      try {
        const qs = project ? `?project=${encodeURIComponent(project)}` : "";
        const res = await apiFetch(`/api/meta/progress${qs}`);
        if (!cancelled) {
          setProg(res);
          setElapsedSec((Date.now() - startedAt) / 1000);
        }
      } catch {
        if (!cancelled) {
          setElapsedSec((Date.now() - startedAt) / 1000);
        }
      }
    }

    poll();
    const id = setInterval(poll, 250);
    return () => {
      cancelled = true;
      clearInterval(id);
    };
  }, [project]);

  const active = Boolean(prog && prog.active);
  const pct = active ? Math.max(2, Math.min(100, Number(prog.pct || 0))) : null;
  const stageLabel =
    active && prog.label
      ? prog.label
      : "Querying server cache & preparing results…";
  const shownSec =
    active && prog.elapsed_ms > 0
      ? (prog.elapsed_ms / 1000).toFixed(1)
      : elapsedSec.toFixed(1);

  return html`
    <div
      class="card stack"
      style=${compact ? "gap:6px; padding:10px 12px;" : "gap:8px; padding:14px 16px;"}
    >
      <div class="space-between" style="gap:8px; flex-wrap:wrap;">
        <div style="font-weight:600; font-size:13px;">${title}</div>
        <div class="row mono muted" style="gap:8px; font-size:12px;">
          ${pct != null ? html`<span style="color:var(--accent); font-weight:700;">${pct.toFixed(0)}%</span>` : null}
          <span>${shownSec}s</span>
        </div>
      </div>
      <div class="meta-progress-track">
        ${pct != null
          ? html`<div class="meta-progress-fill" style=${`width:${pct}%;`}></div>`
          : html`<div class="meta-progress-fill indeterminate"></div>`}
      </div>
      <div class="muted" style="font-size:11.5px;">${stageLabel}</div>
    </div>
  `;
}
