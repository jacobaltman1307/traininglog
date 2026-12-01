"""Statistical meta-game analytics, Dual WPA, Ridge impact regression, synergy, and 4-lane engine."""

from __future__ import annotations

import json
import math
import threading
import time
from collections import OrderedDict, defaultdict
from dataclasses import asdict, dataclass
from typing import Any, Callable

import numpy as np

from .db import Database, sanitize_json_value

_WPA_SHRINK_K = 20.0
_SYNERGY_SHRINK_K = 30.0
_LANE_SHRINK_K = 15.0
_RIDGE_LAMBDA = 25.0
_PROB_EPS = 0.02


def _clamp_prob(p: float) -> float:
    return max(_PROB_EPS, min(1.0 - _PROB_EPS, float(p)))


def _logit(p: float) -> float:
    cp = _clamp_prob(p)
    return math.log(cp / (1.0 - cp))


def _sigmoid(z: float) -> float:
    if z >= 0:
        ez = math.exp(-min(z, 60.0))
        return 1.0 / (1.0 + ez)
    ez = math.exp(max(z, -60.0))
    return ez / (1.0 + ez)


def _wilson_ci(wins: float, n: int, z: float = 1.96) -> tuple[float | None, float | None]:
    if n <= 0:
        return None, None
    p = max(0.0, min(1.0, wins / n))
    z2 = z * z
    denom = 1.0 + z2 / n
    center = (p + z2 / (2.0 * n)) / denom
    margin = (z * math.sqrt((p * (1.0 - p) + z2 / (4.0 * n)) / n)) / denom
    return max(0.0, center - margin), min(1.0, center + margin)


def _safe_div(num: float, den: float) -> float | None:
    if den <= 0:
        return None
    val = num / den
    return val if math.isfinite(val) else None


@dataclass(frozen=True)
class MetaFilter:
    project: str | None = None
    source: str | None = None
    manifest_hash: str | None = None
    mode: str = "1v1"
    exclude_bots: bool = True
    min_rating: float | None = None
    max_rating: float | None = None
    tier: str | None = None
    top_k_agents: int | None = None
    exclude_mirrors: bool = False
    min_games: int = 10
    min_pair_games: int | None = None
    since_ms: int | None = None
    until_ms: int | None = None
    faction: str | None = None
    card_type: str | None = None
    mana_cost_min: int | None = None
    mana_cost_max: int | None = None
    tag: str | None = None
    critic_perspective: str | None = None
    artifact_level: int | None = None
    domain: str | None = None
    upgrade_type: str | None = None
    upgrade_scope: str | None = None

    def canonical_key(self, prefix: str, project_id: str | None, extra: str = "") -> str:
        payload = asdict(self)
        payload["_prefix"] = prefix
        payload["_project_id"] = project_id or ""
        if extra:
            payload["_extra"] = extra
        return json.dumps(payload, sort_keys=True, separators=(",", ":"))

    def slice_filter(self) -> MetaFilter:
        """Return the base data-slice filter with pure post-filters stripped.

        All views over the same game/player slice (overview, synergies, every card
        or artifact dossier, loadouts, catalog/level/domain/min_games filters) share
        one computed bundle.
        """
        return MetaFilter(
            project=self.project,
            source=self.source,
            manifest_hash=self.manifest_hash,
            mode=self.mode,
            exclude_bots=self.exclude_bots,
            min_rating=self.min_rating,
            max_rating=self.max_rating,
            tier=self.tier,
            top_k_agents=self.top_k_agents,
            exclude_mirrors=self.exclude_mirrors,
            min_games=0,
            min_pair_games=self.min_pair_games,
            since_ms=self.since_ms,
            until_ms=self.until_ms,
            faction=None,
            card_type=None,
            mana_cost_min=None,
            mana_cost_max=None,
            tag=None,
            critic_perspective=self.critic_perspective,
            artifact_level=None,
            domain=None,
        )

    def dataset_key(self, project_id: str | None) -> str:
        """Key identifying the raw SQLite dataset (independent of post-filters & mirrors)."""
        payload = {
            "project_id": project_id or "",
            "source": self.source,
            "manifest_hash": self.manifest_hash,
            "mode": self.mode,
            "exclude_bots": self.exclude_bots,
            "min_rating": self.min_rating,
            "max_rating": self.max_rating,
            "tier": self.tier,
            "top_k_agents": self.top_k_agents,
            "since_ms": self.since_ms,
            "until_ms": self.until_ms,
            "critic_perspective": self.critic_perspective,
        }
        return json.dumps(payload, sort_keys=True, separators=(",", ":"))


class MetaAnalyticsEngine:
    """Computes card & artifact meta analytics over SQLite telemetry with shared bundle caching."""

    def __init__(self, db: Database, max_mem_cache: int = 64, max_concurrent_computes: int = 2):
        self.db = db
        self._max_mem_cache = max_mem_cache
        self._cache_lock = threading.RLock()
        self._mem_cache: OrderedDict[str, tuple[int, dict[str, Any]]] = OrderedDict()
        self._ds_lock = threading.Lock()
        self._ds_cache: tuple[str, int, dict[str, Any]] | None = None
        self._inflight_lock = threading.Lock()
        self._inflight: dict[tuple[str, int], threading.Event] = {}
        self._compute_sem = threading.Semaphore(max(1, int(max_concurrent_computes)))
        self._progress_lock = threading.Lock()
        self._progress: dict[str, dict[str, Any]] = {}
        self._progress_tls = threading.local()
        self._proj_name_to_id: dict[str, str] = {}

    def _remember_project(self, project: str | None, project_id: str | None) -> None:
        if project and project_id:
            with self._progress_lock:
                self._proj_name_to_id[project] = project_id

    def _set_progress(
        self,
        project_id: str | None,
        *,
        active: bool,
        stage: str = "idle",
        label: str = "",
        pct: float = 0.0,
        processed: int = 0,
        total: int = 0,
        total_games: int = 0,
        started_at: float | None = None,
    ) -> float:
        now = time.monotonic()
        key = project_id or "_global"
        with self._progress_lock:
            if not active:
                self._progress.pop(key, None)
                return now
            prev = self._progress.get(key)
            start = (
                started_at
                if started_at is not None
                else (prev["_started_at"] if prev is not None else now)
            )
            self._progress[key] = {
                "active": True,
                "project_id": project_id,
                "stage": stage,
                "label": label,
                "pct": round(max(0.0, min(100.0, float(pct))), 1),
                "processed": int(processed),
                "total": int(total),
                "total_games": int(total_games),
                "elapsed_ms": int((now - start) * 1000),
                "_started_at": start,
            }
            return start

    def get_progress(self, project: str | None = None) -> dict[str, Any]:
        """Return live progress for any in-flight meta computation without touching SQLite."""
        now = time.monotonic()
        with self._progress_lock:
            if not self._progress:
                return {
                    "active": False,
                    "project_id": None,
                    "stage": "idle",
                    "label": "",
                    "pct": 0.0,
                    "processed": 0,
                    "total": 0,
                    "total_games": 0,
                    "elapsed_ms": 0,
                }
            entry: dict[str, Any] | None = None
            if project:
                entry = self._progress.get(project)
                if entry is None:
                    pid = self._proj_name_to_id.get(project)
                    if pid:
                        entry = self._progress.get(pid)
            if entry is None:
                entry = next(iter(self._progress.values()))
            return {
                "active": True,
                "project_id": entry["project_id"],
                "stage": entry["stage"],
                "label": entry["label"],
                "pct": entry["pct"],
                "processed": entry["processed"],
                "total": entry["total"],
                "total_games": entry["total_games"],
                "elapsed_ms": int((now - entry["_started_at"]) * 1000),
            }

    def _get_cached_dataset(
        self,
        flt: MetaFilter,
        project_id: str,
        *,
        include_plays: bool = True,
        include_artifacts: bool = True,
        include_artifact_triggers: bool = True,
        include_upgrades: bool = True,
        progress_started_at: float | None = None,
    ) -> dict[str, Any]:
        wm = self.db.get_meta_watermark(project_id)
        ds_key = flt.dataset_key(project_id)
        with self._ds_lock:
            if self._ds_cache is not None:
                c_key, c_wm, c_ds = self._ds_cache
                if c_key == ds_key and c_wm == wm:
                    has_plays = (not include_plays) or c_ds.get("_has_plays", False)
                    has_arts = (not include_artifacts) or c_ds.get("_has_artifacts", False)
                    has_trigs = (not include_artifact_triggers) or c_ds.get(
                        "_has_artifact_triggers", False
                    )
                    has_upgs = (not include_upgrades) or c_ds.get("_has_upgrades", False)
                    if has_plays and has_arts and has_trigs and has_upgs:
                        return c_ds

        ds = self._load_filtered_dataset(
            flt,
            project_id,
            include_plays=include_plays,
            include_artifacts=include_artifacts,
            include_artifact_triggers=include_artifact_triggers,
            include_upgrades=include_upgrades,
            progress_started_at=progress_started_at,
        )
        ds["_has_plays"] = bool(include_plays)
        ds["_has_artifacts"] = bool(include_artifacts)
        ds["_has_artifact_triggers"] = bool(include_artifact_triggers)
        ds["_has_upgrades"] = bool(include_upgrades)
        if include_plays and include_artifacts and include_upgrades:
            with self._ds_lock:
                self._ds_cache = (ds_key, wm, ds)
        return ds

    def _get_mem_cached(self, cache_key: str, watermark: int) -> dict[str, Any] | None:
        with self._cache_lock:
            item = self._mem_cache.get(cache_key)
            if item is not None:
                cached_wm, payload = item
                if cached_wm == watermark:
                    self._mem_cache.move_to_end(cache_key)
                    return payload
                del self._mem_cache[cache_key]
        return None

    def _get_cached(
        self,
        cache_key: str,
        project_id: str | None,
        watermark: int,
        *,
        check_db: bool = True,
    ) -> dict[str, Any] | None:
        hit = self._get_mem_cached(cache_key, watermark)
        if hit is not None:
            return hit
        if not check_db:
            return None

        db_hit = self.db.get_meta_cache(cache_key, watermark)
        if db_hit is not None:
            with self._cache_lock:
                self._mem_cache[cache_key] = (watermark, db_hit)
                self._mem_cache.move_to_end(cache_key)
                while len(self._mem_cache) > self._max_mem_cache:
                    self._mem_cache.popitem(last=False)
            return db_hit
        return None

    def _put_cached(
        self,
        cache_key: str,
        project_id: str | None,
        watermark: int,
        payload: dict[str, Any],
        *,
        persist_db: bool = True,
    ) -> dict[str, Any]:
        clean = sanitize_json_value(payload)
        with self._cache_lock:
            self._mem_cache[cache_key] = (watermark, clean)
            self._mem_cache.move_to_end(cache_key)
            while len(self._mem_cache) > self._max_mem_cache:
                self._mem_cache.popitem(last=False)
        if persist_db:
            self.db.set_meta_cache(cache_key, project_id, watermark, clean)
        return clean

    def _cached_or_compute(
        self,
        cache_key: str,
        project_id: str | None,
        watermark: int,
        compute_fn: Callable[[], dict[str, Any] | None],
        *,
        persist_db: bool = True,
    ) -> dict[str, Any] | None:
        """Single-flight cache lookup + compute so concurrent identical requests coalesce."""
        flight_key = (cache_key, int(watermark))
        while True:
            cached = self._get_cached(cache_key, project_id, watermark, check_db=persist_db)
            if cached is not None:
                return cached

            with self._inflight_lock:
                cached_mem = self._get_mem_cached(cache_key, watermark)
                if cached_mem is not None:
                    return cached_mem
                wait_ev = self._inflight.get(flight_key)
                if wait_ev is None:
                    my_ev = threading.Event()
                    self._inflight[flight_key] = my_ev
                    is_leader = True
                else:
                    is_leader = False

            if not is_leader:
                wait_ev.wait()
                # If leader computed None (e.g. missing card), avoid spinning forever:
                # only loop once if cache was populated, otherwise fall through or recompute.
                cached_after = self._get_cached(
                    cache_key, project_id, watermark, check_db=persist_db
                )
                if cached_after is not None:
                    return cached_after
                continue

            try:
                payload = compute_fn()
                if payload is None:
                    return None
                return self._put_cached(
                    cache_key, project_id, watermark, payload, persist_db=persist_db
                )
            finally:
                with self._inflight_lock:
                    self._inflight.pop(flight_key, None)
                    my_ev.set()

    # ------------------------------------------------------------------
    # Filters & Catalog Loading
    # ------------------------------------------------------------------

    def get_filters(self, project: str | None = None) -> dict[str, Any]:
        project_id = self.db.resolve_project_id(project)
        self._remember_project(project, project_id)
        wm = self.db.get_meta_watermark(None)
        ck = f"filters:{project_id or ''}"

        def _compute() -> dict[str, Any]:
            with self.db.read_connection() as conn:
                proj_rows = conn.execute(
                    """
                    SELECT p.id, p.name, COUNT(g.id) AS meta_games
                    FROM projects p
                    LEFT JOIN meta_games g ON g.project_id = p.id
                    GROUP BY p.id
                    ORDER BY meta_games DESC, p.created_at DESC
                    """
                ).fetchall()

                if not project_id:
                    return {
                        "project": None,
                        "project_id": None,
                        "projects": [dict(r) for r in proj_rows],
                        "sources": [],
                        "manifests": [],
                        "modes": [],
                        "tiers": [],
                        "factions": [],
                        "card_types": [],
                        "artifact_domains": [],
                        "artifact_levels": [],
                        "upgrade_types": [],
                        "critic_perspectives": [],
                        "rating_range": {"min": None, "max": None},
                        "total_games": 0,
                        "total_artifact_games": 0,
                        "total_upgrade_games": 0,
                        "defaults": {"source": None, "manifest_hash": None},
                    }

                proj_row = conn.execute(
                    "SELECT id, name FROM projects WHERE id = ?", (project_id,)
                ).fetchone()

                src_rows = conn.execute(
                    """
                    SELECT source, COUNT(*) AS games, MAX(played_at) AS latest_at
                    FROM meta_games
                    WHERE project_id = ?
                    GROUP BY source
                    ORDER BY games DESC, latest_at DESC
                    """,
                    (project_id,),
                ).fetchall()

                man_rows = conn.execute(
                    """
                    SELECT m.manifest_hash,
                           m.patch_label,
                           m.notes,
                           m.num_lanes,
                           m.first_seen_at,
                           m.updated_at,
                           COUNT(g.id) AS games,
                           MAX(g.played_at) AS latest_at
                    FROM meta_manifests m
                    LEFT JOIN meta_games g
                        ON g.project_id = m.project_id AND g.manifest_hash = m.manifest_hash
                    WHERE m.project_id = ?
                    GROUP BY m.manifest_hash
                    ORDER BY COALESCE(MAX(g.played_at), m.updated_at) DESC
                    """,
                    (project_id,),
                ).fetchall()

                mode_rows = conn.execute(
                    """
                    SELECT mode, COUNT(*) AS games
                    FROM meta_games
                    WHERE project_id = ?
                    GROUP BY mode
                    ORDER BY games DESC
                    """,
                    (project_id,),
                ).fetchall()

                tier_rows = conn.execute(
                    """
                    SELECT DISTINCT gp.tier
                    FROM meta_game_players gp
                    JOIN meta_games g ON g.id = gp.game_id
                    WHERE g.project_id = ? AND gp.tier IS NOT NULL AND gp.tier != ''
                    ORDER BY gp.tier ASC
                    """,
                    (project_id,),
                ).fetchall()

                persp_rows = conn.execute(
                    """
                    SELECT DISTINCT critic_perspective
                    FROM meta_games
                    WHERE project_id = ? AND critic_perspective IS NOT NULL AND critic_perspective != ''
                    ORDER BY critic_perspective ASC
                    """,
                    (project_id,),
                ).fetchall()

                rating_row = conn.execute(
                    """
                    SELECT MIN(gp.rating) AS min_r, MAX(gp.rating) AS max_r
                    FROM meta_game_players gp
                    JOIN meta_games g ON g.id = gp.game_id
                    WHERE g.project_id = ? AND gp.rating IS NOT NULL
                    """,
                    (project_id,),
                ).fetchone()

                cat_factions = conn.execute(
                    """
                    SELECT DISTINCT faction
                    FROM meta_card_catalog
                    WHERE project_id = ? AND faction IS NOT NULL AND faction != ''
                    ORDER BY faction ASC
                    """,
                    (project_id,),
                ).fetchall()

                cat_types = conn.execute(
                    """
                    SELECT DISTINCT card_type
                    FROM meta_card_catalog
                    WHERE project_id = ? AND card_type IS NOT NULL AND card_type != ''
                    ORDER BY card_type ASC
                    """,
                    (project_id,),
                ).fetchall()

                art_domains = conn.execute(
                    """
                    SELECT DISTINCT domain
                    FROM meta_artifact_catalog
                    WHERE project_id = ? AND domain IS NOT NULL AND domain != ''
                    ORDER BY domain ASC
                    """,
                    (project_id,),
                ).fetchall()

                art_levels = conn.execute(
                    """
                    SELECT DISTINCT level FROM (
                        SELECT level FROM meta_artifact_catalog
                        WHERE project_id = ? AND level IS NOT NULL
                        UNION
                        SELECT ga.level FROM meta_game_artifacts ga
                        JOIN meta_game_players gp ON gp.id = ga.game_player_id
                        JOIN meta_games g ON g.id = gp.game_id
                        WHERE g.project_id = ?
                    )
                    ORDER BY level ASC
                    """,
                    (project_id, project_id),
                ).fetchall()

                art_games_row = conn.execute(
                    """
                    SELECT COUNT(DISTINCT gp.game_id) AS cnt
                    FROM meta_game_artifacts ga
                    JOIN meta_game_players gp ON gp.id = ga.game_player_id
                    JOIN meta_games g ON g.id = gp.game_id
                    WHERE g.project_id = ?
                    """,
                    (project_id,),
                ).fetchone()

                upg_types_rows = conn.execute(
                    """
                    SELECT DISTINCT upgrade_type FROM (
                        SELECT upgrade_type FROM meta_card_catalog
                        WHERE project_id = ? AND upgrade_type IS NOT NULL AND upgrade_type != ''
                        UNION
                        SELECT cu.upgrade_type FROM meta_card_upgrades cu
                        JOIN meta_game_players gp ON gp.id = cu.game_player_id
                        JOIN meta_games g ON g.id = gp.game_id
                        WHERE g.project_id = ? AND cu.upgrade_type IS NOT NULL AND cu.upgrade_type != ''
                    )
                    ORDER BY upgrade_type ASC
                    """,
                    (project_id, project_id),
                ).fetchall()

                upg_games_row = conn.execute(
                    """
                    SELECT COUNT(DISTINCT gp.game_id) AS cnt
                    FROM meta_game_cards gc
                    JOIN meta_game_players gp ON gp.id = gc.game_player_id
                    JOIN meta_games g ON g.id = gp.game_id
                    WHERE g.project_id = ? AND (gc.max_upgrade_level > 0 OR gc.upgrade_count > 0)
                    """,
                    (project_id,),
                ).fetchone()

            sources = [dict(r) for r in src_rows]
            manifests = [dict(r) for r in man_rows]
            default_source = sources[0]["source"] if sources else None
            default_manifest = manifests[0]["manifest_hash"] if manifests else None
            total_games = sum(int(r["games"] or 0) for r in sources)
            total_artifact_games = int(art_games_row["cnt"] or 0) if art_games_row else 0
            total_upgrade_games = int(upg_games_row["cnt"] or 0) if upg_games_row else 0

            return {
                "project": str(proj_row["name"]) if proj_row else project,
                "project_id": project_id,
                "projects": [dict(r) for r in proj_rows],
                "sources": sources,
                "manifests": manifests,
                "modes": [dict(r) for r in mode_rows],
                "tiers": [str(r["tier"]) for r in tier_rows],
                "factions": [str(r["faction"]) for r in cat_factions],
                "card_types": [str(r["card_type"]) for r in cat_types],
                "artifact_domains": [str(r["domain"]) for r in art_domains],
                "artifact_levels": [int(r["level"]) for r in art_levels if r["level"] is not None],
                "upgrade_types": [str(r["upgrade_type"]) for r in upg_types_rows],
                "critic_perspectives": [str(r["critic_perspective"]) for r in persp_rows],
                "rating_range": {
                    "min": rating_row["min_r"] if rating_row else None,
                    "max": rating_row["max_r"] if rating_row else None,
                },
                "total_games": total_games,
                "total_artifact_games": total_artifact_games,
                "total_upgrade_games": total_upgrade_games,
                "defaults": {
                    "source": default_source,
                    "manifest_hash": default_manifest,
                },
            }

        res = self._cached_or_compute(ck, project_id, wm, _compute, persist_db=False)
        assert res is not None
        return res

    def _load_catalog_map(
        self, project_id: str, manifest_hash: str | None
    ) -> dict[int, dict[str, Any]]:
        with self.db.read_connection() as conn:
            if manifest_hash and manifest_hash != "all":
                rows = conn.execute(
                    """
                    SELECT mc.card_id, c.card_key, mc.display_name, mc.mana_cost, mc.faction,
                           mc.card_type, mc.rarity, mc.attack, mc.health, mc.tags_json, mc.text, mc.extra_json,
                           mc.is_unique, mc.continual_upgrade, mc.upgrade_type,
                           mc.upgrade_requirement, mc.upgraded_text
                    FROM meta_card_catalog mc
                    JOIN meta_cards c ON c.id = mc.card_id
                    WHERE mc.project_id = ? AND mc.manifest_hash = ?
                    """,
                    (project_id, manifest_hash),
                ).fetchall()
            else:
                rows = conn.execute(
                    """
                    SELECT mc.card_id, c.card_key, mc.display_name, mc.mana_cost, mc.faction,
                           mc.card_type, mc.rarity, mc.attack, mc.health, mc.tags_json, mc.text, mc.extra_json,
                           mc.is_unique, mc.continual_upgrade, mc.upgrade_type,
                           mc.upgrade_requirement, mc.upgraded_text,
                           mm.updated_at
                    FROM meta_card_catalog mc
                    JOIN meta_cards c ON c.id = mc.card_id
                    LEFT JOIN meta_manifests mm
                        ON mm.project_id = mc.project_id AND mm.manifest_hash = mc.manifest_hash
                    WHERE mc.project_id = ?
                    ORDER BY COALESCE(mm.updated_at, 0) ASC
                    """,
                    (project_id,),
                ).fetchall()

        catalog: dict[int, dict[str, Any]] = {}
        for r in rows:
            cid = int(r["card_id"])
            catalog[cid] = {
                "card_id": cid,
                "card_key": str(r["card_key"]),
                "display_name": str(r["display_name"]),
                "mana_cost": r["mana_cost"],
                "faction": r["faction"],
                "card_type": r["card_type"],
                "rarity": r["rarity"],
                "attack": r["attack"],
                "health": r["health"],
                "tags": json.loads(r["tags_json"] or "[]"),
                "text": str(r["text"] or ""),
                "extra": json.loads(r["extra_json"] or "{}"),
                "is_unique": bool(r["is_unique"]),
                "continual_upgrade": bool(r["continual_upgrade"]),
                "upgrade_type": r["upgrade_type"],
                "upgrade_requirement": str(r["upgrade_requirement"] or ""),
                "upgraded_text": str(r["upgraded_text"] or ""),
            }
        return catalog

    def _card_matches_catalog_filter(
        self, cat: dict[str, Any] | None, flt: MetaFilter
    ) -> bool:
        has_cat_filter = any(
            v is not None and v != ""
            for v in (flt.faction, flt.card_type, flt.mana_cost_min, flt.mana_cost_max, flt.tag)
        )
        if not has_cat_filter:
            return True
        if cat is None:
            return False
        if flt.faction and str(cat.get("faction") or "").lower() != flt.faction.lower():
            return False
        if flt.card_type and str(cat.get("card_type") or "").lower() != flt.card_type.lower():
            return False
        mc = cat.get("mana_cost")
        if flt.mana_cost_min is not None and (mc is None or int(mc) < flt.mana_cost_min):
            return False
        if flt.mana_cost_max is not None and (mc is None or int(mc) > flt.mana_cost_max):
            return False
        if flt.tag:
            tags_lower = {str(t).lower() for t in (cat.get("tags") or [])}
            if flt.tag.lower() not in tags_lower:
                return False
        return True

    def _load_artifact_catalog_map(
        self, project_id: str, manifest_hash: str | None
    ) -> dict[int, dict[str, Any]]:
        with self.db.read_connection() as conn:
            if manifest_hash and manifest_hash != "all":
                rows = conn.execute(
                    """
                    SELECT ma.artifact_id, a.artifact_key, ma.display_name, ma.level, ma.domain,
                           ma.unlock_event, ma.unlock_amount, ma.unlock_scope,
                           ma.prerequisites_json, ma.unlock_text, ma.ability_value,
                           ma.ability_value_aux, ma.text, ma.numeric_id, ma.extra_json
                    FROM meta_artifact_catalog ma
                    JOIN meta_artifacts a ON a.id = ma.artifact_id
                    WHERE ma.project_id = ? AND ma.manifest_hash = ?
                    """,
                    (project_id, manifest_hash),
                ).fetchall()
            else:
                rows = conn.execute(
                    """
                    SELECT ma.artifact_id, a.artifact_key, ma.display_name, ma.level, ma.domain,
                           ma.unlock_event, ma.unlock_amount, ma.unlock_scope,
                           ma.prerequisites_json, ma.unlock_text, ma.ability_value,
                           ma.ability_value_aux, ma.text, ma.numeric_id, ma.extra_json,
                           mm.updated_at
                    FROM meta_artifact_catalog ma
                    JOIN meta_artifacts a ON a.id = ma.artifact_id
                    LEFT JOIN meta_manifests mm
                        ON mm.project_id = ma.project_id AND mm.manifest_hash = ma.manifest_hash
                    WHERE ma.project_id = ?
                    ORDER BY COALESCE(mm.updated_at, 0) ASC
                    """,
                    (project_id,),
                ).fetchall()

        catalog: dict[int, dict[str, Any]] = {}
        for r in rows:
            aid = int(r["artifact_id"])
            catalog[aid] = {
                "artifact_id": aid,
                "artifact_key": str(r["artifact_key"]),
                "display_name": str(r["display_name"]),
                "level": r["level"],
                "domain": r["domain"],
                "unlock_event": r["unlock_event"],
                "unlock_amount": r["unlock_amount"],
                "unlock_scope": r["unlock_scope"],
                "prerequisites": json.loads(r["prerequisites_json"] or "[]"),
                "unlock_text": str(r["unlock_text"] or ""),
                "ability_value": r["ability_value"],
                "ability_value_aux": r["ability_value_aux"],
                "text": str(r["text"] or ""),
                "numeric_id": r["numeric_id"],
                "extra": json.loads(r["extra_json"] or "{}"),
            }
        return catalog

    def _artifact_matches_catalog_filter(
        self, cat: dict[str, Any] | None, observed_level: int | None, flt: MetaFilter
    ) -> bool:
        if flt.artifact_level is not None:
            lvl = cat.get("level") if (cat and cat.get("level") is not None) else observed_level
            if lvl is None or int(lvl) != int(flt.artifact_level):
                return False
        if flt.domain:
            dom = str((cat or {}).get("domain") or "").lower()
            if dom != flt.domain.lower():
                return False
        return True

    def _load_filtered_dataset(
        self,
        flt: MetaFilter,
        project_id: str,
        *,
        include_plays: bool = True,
        include_artifacts: bool = True,
        include_artifact_triggers: bool = False,
        include_upgrades: bool = False,
        progress_started_at: float | None = None,
    ) -> dict[str, Any]:
        clauses = ["g.project_id = ?"]
        params: list[Any] = [project_id]

        if flt.source and flt.source != "all":
            clauses.append("g.source = ?")
            params.append(flt.source)
        if flt.manifest_hash and flt.manifest_hash != "all":
            clauses.append("g.manifest_hash = ?")
            params.append(flt.manifest_hash)
        if flt.mode and flt.mode != "all":
            clauses.append("g.mode = ?")
            params.append(flt.mode)
        if flt.since_ms is not None:
            clauses.append("g.played_at >= ?")
            params.append(int(flt.since_ms))
        if flt.until_ms is not None:
            clauses.append("g.played_at <= ?")
            params.append(int(flt.until_ms))

        where = " AND ".join(clauses)

        if progress_started_at is not None:
            self._set_progress(
                project_id,
                active=True,
                stage="loading_games",
                label="Querying matching games…",
                pct=2.0,
                started_at=progress_started_at,
            )

        with self.db.read_connection(use_row_factory=False) as conn:
            top_k_names: set[str] | None = None
            if flt.top_k_agents is not None and flt.top_k_agents > 0:
                tk_rows = conn.execute(
                    """
                    SELECT c.name
                    FROM agent_ratings ar
                    JOIN checkpoints c ON c.id = ar.agent_id
                    WHERE ar.project_id = ? AND c.is_bot = 0 AND ar.games_played > 0
                    ORDER BY ar.glicko_mu DESC
                    LIMIT ?
                    """,
                    (project_id, int(flt.top_k_agents)),
                ).fetchall()
                top_k_names = {str(r[0]) for r in tk_rows}

            card_rows = conn.execute(
                "SELECT id, card_key FROM meta_cards WHERE project_id = ?",
                (project_id,),
            ).fetchall()
            id_to_key = {int(r[0]): str(r[1]) for r in card_rows}
            key_to_id = {str(r[1]): int(r[0]) for r in card_rows}

            art_rows = conn.execute(
                "SELECT id, artifact_key FROM meta_artifacts WHERE project_id = ?",
                (project_id,),
            ).fetchall()
            art_id_to_key = {int(r[0]): str(r[1]) for r in art_rows}
            art_key_to_id = {str(r[1]): int(r[0]) for r in art_rows}

            has_any_plays = (
                include_plays
                and conn.execute("SELECT 1 FROM meta_card_plays LIMIT 1").fetchone() is not None
            )
            has_any_game_arts = (
                include_artifacts
                and bool(art_id_to_key)
                and conn.execute("SELECT 1 FROM meta_game_artifacts LIMIT 1").fetchone() is not None
            )
            has_any_art_triggers = (
                include_artifact_triggers
                and has_any_game_arts
                and conn.execute("SELECT 1 FROM meta_artifact_triggers LIMIT 1").fetchone() is not None
            )
            has_any_card_upgrades = (
                include_upgrades
                and conn.execute("SELECT 1 FROM meta_card_upgrades LIMIT 1").fetchone() is not None
            )

            game_rows = conn.execute(
                f"""
                SELECT g.id, g.num_lanes, g.rounds, g.critic_perspective, g.day_bucket
                FROM meta_games g
                WHERE {where}
                ORDER BY g.played_at ASC, g.id ASC
                """,
                tuple(params),
            ).fetchall()

            # Game tuple stored in games_by_id: [id, num_lanes, rounds, critic_perspective, day_bucket, players_list]
            games_by_id: dict[int, list[Any]] = {}
            for gid, num_lanes_v, rounds_v, persp_v, day_b in game_rows:
                games_by_id[int(gid)] = [
                    int(gid),
                    int(num_lanes_v or 4),
                    int(rounds_v or 0),
                    persp_v,
                    int(day_b),
                    [],
                ]

            if games_by_id:
                gids = list(games_by_id.keys())
                n_gids = len(gids)
                for i in range(0, n_gids, 900):
                    chunk = gids[i : i + 900]
                    gp_rows = conn.execute(
                        f"""
                        SELECT id, game_id, seat, player_key, actor_type, rating,
                               tier, deck_name, deck_hash, outcome_score
                        FROM meta_game_players
                        WHERE game_id IN ({','.join('?' for _ in chunk)})
                        ORDER BY game_id ASC, seat ASC
                        """,
                        tuple(chunk),
                    ).fetchall()
                    for gp_id, g_id, seat, pkey, atype, rating, tier, dname, dhash, oscore in gp_rows:
                        # Compact player tuple: (gp_id, seat, player_key, actor_type, rating, tier, deck_name, deck_hash, outcome_score)
                        games_by_id[int(g_id)][5].append(
                            (
                                int(gp_id),
                                int(seat),
                                str(pkey),
                                str(atype),
                                float(rating) if rating is not None else None,
                                tier,
                                dname,
                                dhash,
                                float(oscore),
                            )
                        )
                    if progress_started_at is not None and (i == 0 or (i // 900) % 4 == 0 or i + 900 >= n_gids):
                        done_g = min(n_gids, i + len(chunk))
                        self._set_progress(
                            project_id,
                            active=True,
                            stage="loading_games",
                            label=f"Loading games & players ({done_g:,} / {n_gids:,})…",
                            pct=4.0 + 14.0 * (done_g / max(1, n_gids)),
                            processed=done_g,
                            total=n_gids,
                            total_games=n_gids,
                            started_at=progress_started_at,
                        )

            # Filter whole games by participant constraints so opponent/regression pairings stay intact.
            filtered_games: list[tuple[int, int, int, str | None, int, list[tuple[Any, ...]]]] = []
            filtered_gp_ids: list[int] = []
            exclude_bots = flt.exclude_bots
            min_rating = flt.min_rating
            max_rating = flt.max_rating
            flt_tier = flt.tier

            for g in games_by_id.values():
                players = g[5]
                if len(players) < 2:
                    continue
                if exclude_bots and any(p[3] == "bot" for p in players):
                    continue
                if min_rating is not None:
                    if any(p[4] is None or p[4] < min_rating for p in players):
                        continue
                if max_rating is not None:
                    if any(p[4] is None or p[4] > max_rating for p in players):
                        continue
                if flt_tier:
                    if any(str(p[5] or "") != flt_tier for p in players):
                        continue
                if top_k_names is not None:
                    if any(p[2] not in top_k_names for p in players):
                        continue
                filtered_games.append((g[0], g[1], g[2], g[3], g[4], players))
                for p in players:
                    filtered_gp_ids.append(p[0])

            perspectives = sorted({str(g[3]) for g in filtered_games if g[3]})
            selected_perspective: str | None = None
            if flt.critic_perspective:
                selected_perspective = flt.critic_perspective
            else:
                for pref in ("reference_public", "opponent", "actor"):
                    if pref in perspectives:
                        selected_perspective = pref
                        break
                if selected_perspective is None and perspectives:
                    selected_perspective = perspectives[0]

            num_lanes = max([4] + [g[1] for g in filtered_games])

            # Compact card tuples per gp_id:
            # (card_id, copies_in_deck, in_opening_hand, mulligan_offered, mulligan_kept,
            #  drawn_count, played_count, first_turn_played, lane_mask,
            #  critic_play_wpa_sum, critic_play_wpa_count, critic_draw_wpa_sum, critic_draw_wpa_count)
            cards_by_gp: dict[int, list[tuple[Any, ...]]] = defaultdict(list)

            # Streamed per-card play aggregates (avoids materializing millions of play dicts in RAM):
            # cid -> {lanes, global_plays, lane_contexts, turns, all_plays_turn_sum, all_plays_count}
            play_agg: dict[int, dict[str, Any]] = {}

            # Compact artifact tuples per gp_id:
            # (artifact_id, slot, level, unlocked, unlock_round, unlock_turn,
            #  final_progress, unlock_target, trigger_count,
            #  unlock_win_prob_before, unlock_win_prob_after,
            #  critic_trigger_wpa_sum, critic_trigger_wpa_count)
            artifacts_by_gp: dict[int, list[tuple[Any, ...]]] = defaultdict(list)

            # Optional streamed per-artifact trigger aggregates:
            # aid -> {rounds: round -> [triggers, wins, wpa_sum, wpa_cnt]}
            art_trigger_agg: dict[int, dict[str, Any]] = {}

            # Optional streamed per-card upgrade event aggregates:
            # cid -> {sources, types, turns, to_levels, self_events, external_events}
            upgrade_agg: dict[int, dict[str, Any]] = {}

            if filtered_gp_ids:
                gp_play_ctx: dict[int, tuple[float, bool]] = {}
                if has_any_plays or has_any_art_triggers or has_any_card_upgrades:
                    for g in filtered_games:
                        persp = g[3]
                        use_critic = (
                            selected_perspective is None
                            or persp is None
                            or str(persp) == selected_perspective
                        )
                        for p in g[5]:
                            gp_play_ctx[p[0]] = (p[8], use_critic)

                n_gp = len(filtered_gp_ids)
                n_fg = len(filtered_games)
                for i in range(0, n_gp, 900):
                    chunk = filtered_gp_ids[i : i + 900]
                    ph = ",".join("?" for _ in chunk)
                    gc_cur = conn.execute(
                        f"""
                        SELECT game_player_id, card_id, copies_in_deck, in_opening_hand,
                               mulligan_offered, mulligan_kept, drawn_count, played_count,
                               first_turn_played, lane_mask,
                               critic_play_wpa_sum, critic_play_wpa_count,
                               critic_draw_wpa_sum, critic_draw_wpa_count,
                               upgrade_count, max_upgrade_level, first_upgrade_turn,
                               upgraded_played_count, first_upgraded_play_turn,
                               critic_upgrade_wpa_sum, critic_upgrade_wpa_count
                        FROM meta_game_cards
                        WHERE game_player_id IN ({ph})
                        """,
                        tuple(chunk),
                    )
                    for row in gc_cur:
                        cards_by_gp[row[0]].append(row[1:])

                    if has_any_card_upgrades:
                        cu_cur = conn.execute(
                            f"""
                            SELECT game_player_id, card_id, turn, from_level, to_level,
                                   upgrade_type, source, is_self_upgrade,
                                   win_prob_before, win_prob_after
                            FROM meta_card_upgrades
                            WHERE game_player_id IN ({ph})
                            """,
                            tuple(chunk),
                        )
                        for gp_id, cid, turn_v, _from_l, to_l, u_type, u_src, is_self, wp_b, wp_a in cu_cur:
                            sc, use_critic = gp_play_ctx[gp_id]
                            ua = upgrade_agg.get(cid)
                            if ua is None:
                                ua = {
                                    "sources": defaultdict(lambda: [0, 0.0, 0.0, 0]),
                                    "types": defaultdict(lambda: [0, 0.0, 0.0, 0]),
                                    "turns": defaultdict(lambda: [0, 0.0, 0.0, 0]),
                                    "to_levels": defaultdict(lambda: [0, 0.0, 0.0, 0]),
                                    "self_events": 0,
                                    "external_events": 0,
                                }
                                upgrade_agg[cid] = ua
                            wpa_val_u: float | None = None
                            if use_critic and wp_b is not None and wp_a is not None:
                                wpa_val_u = float(wp_a) - float(wp_b)
                            if is_self:
                                ua["self_events"] += 1
                            else:
                                ua["external_events"] += 1

                            src_label = str(u_src) if u_src else ("Self" if is_self else (str(u_type) if u_type else "Unknown"))
                            s_arr = ua["sources"][src_label]
                            s_arr[0] += 1
                            s_arr[1] += sc
                            if wpa_val_u is not None:
                                s_arr[2] += wpa_val_u
                                s_arr[3] += 1

                            if u_type:
                                ty_arr = ua["types"][str(u_type)]
                                ty_arr[0] += 1
                                ty_arr[1] += sc
                                if wpa_val_u is not None:
                                    ty_arr[2] += wpa_val_u
                                    ty_arr[3] += 1

                            t_num = int(turn_v or 0)
                            if t_num > 0:
                                tb = ua["turns"][min(13, max(1, t_num))]
                                tb[0] += 1
                                tb[1] += sc
                                if wpa_val_u is not None:
                                    tb[2] += wpa_val_u
                                    tb[3] += 1

                            lvl_b = min(4, max(1, int(to_l or 1)))
                            lb = ua["to_levels"][lvl_b]
                            lb[0] += 1
                            lb[1] += sc
                            if wpa_val_u is not None:
                                lb[2] += wpa_val_u
                                lb[3] += 1

                    if has_any_game_arts:
                        ga_cur = conn.execute(
                            f"""
                            SELECT game_player_id, artifact_id, slot, level, unlocked,
                                   unlock_round, unlock_turn, final_progress, unlock_target,
                                   trigger_count, unlock_win_prob_before, unlock_win_prob_after,
                                   critic_trigger_wpa_sum, critic_trigger_wpa_count
                            FROM meta_game_artifacts
                            WHERE game_player_id IN ({ph})
                            """,
                            tuple(chunk),
                        )
                        for row in ga_cur:
                            artifacts_by_gp[row[0]].append(row[1:])

                    if has_any_art_triggers:
                        at_cur = conn.execute(
                            f"""
                            SELECT game_player_id, artifact_id, round, turn,
                                   win_prob_before, win_prob_after
                            FROM meta_artifact_triggers
                            WHERE game_player_id IN ({ph})
                            """,
                            tuple(chunk),
                        )
                        for gp_id, aid, round_v, turn_v, wp_b, wp_a in at_cur:
                            sc, use_critic = gp_play_ctx[gp_id]
                            ta = art_trigger_agg.get(aid)
                            if ta is None:
                                ta = {
                                    "rounds": defaultdict(lambda: [0, 0.0, 0.0, 0]),
                                }
                                art_trigger_agg[aid] = ta
                            r_num = int(round_v or turn_v or 0)
                            r_bucket = min(13, max(1, r_num)) if r_num > 0 else 1
                            rb = ta["rounds"][r_bucket]
                            rb[0] += 1
                            rb[1] += sc
                            if use_critic and wp_b is not None and wp_a is not None:
                                rb[2] += float(wp_a) - float(wp_b)
                                rb[3] += 1

                    if has_any_plays:
                        cp_cur = conn.execute(
                            f"""
                            SELECT game_player_id, card_id, turn, lane, lane_context,
                                   win_prob_before, win_prob_after, upgrade_level
                            FROM meta_card_plays
                            WHERE game_player_id IN ({ph})
                            """,
                            tuple(chunk),
                        )
                        # Track distinct (gp_id, cid, tier) seen in this chunk (gp_ids are disjoint across chunks!)
                        seen_gp_cid_tier: set[tuple[int, int, int]] = set()
                        for gp_id, cid, turn_v, lane_v, lctx, wp_b, wp_a, upg_lvl_v in cp_cur:
                            sc, use_critic = gp_play_ctx[gp_id]
                            pa = play_agg.get(cid)
                            if pa is None:
                                pa = {
                                    "lanes": {li: [0, 0.0, 0.0, 0] for li in range(num_lanes)},
                                    "global_plays": [0, 0.0, 0.0, 0],
                                    "lane_contexts": defaultdict(lambda: [0, 0.0, 0.0, 0]),
                                    "turns": defaultdict(lambda: [0, 0.0, 0.0, 0]),
                                    # tier (0..4) -> [plays, wins_by_play, wpa_sum, wpa_cnt, turn_sum, games, wins_by_game]
                                    "upgrade_tiers": defaultdict(lambda: [0, 0.0, 0.0, 0, 0, 0, 0.0]),
                                    "all_plays_turn_sum": 0,
                                    "all_plays_count": 0,
                                }
                                play_agg[cid] = pa
                            turn = int(turn_v or 0)
                            t_bucket = min(13, max(1, turn)) if turn > 0 else 1
                            pa["all_plays_turn_sum"] += turn
                            pa["all_plays_count"] += 1

                            wpa_val: float | None = None
                            if use_critic and wp_b is not None and wp_a is not None:
                                wpa_val = float(wp_a) - float(wp_b)

                            tier_b = min(4, max(0, int(upg_lvl_v or 0)))
                            ut = pa["upgrade_tiers"][tier_b]
                            ut[0] += 1
                            ut[1] += sc
                            if wpa_val is not None:
                                ut[2] += wpa_val
                                ut[3] += 1
                            ut[4] += turn
                            gt_key = (gp_id, cid, tier_b)
                            if gt_key not in seen_gp_cid_tier:
                                seen_gp_cid_tier.add(gt_key)
                                ut[5] += 1
                                ut[6] += sc

                            tb = pa["turns"][t_bucket]
                            tb[0] += 1
                            tb[1] += sc
                            if wpa_val is not None:
                                tb[2] += wpa_val
                                tb[3] += 1

                            if lane_v is None:
                                gp_arr = pa["global_plays"]
                                gp_arr[0] += 1
                                gp_arr[1] += sc
                                if wpa_val is not None:
                                    gp_arr[2] += wpa_val
                                    gp_arr[3] += 1
                            elif 0 <= int(lane_v) < num_lanes:
                                ln_arr = pa["lanes"][int(lane_v)]
                                ln_arr[0] += 1
                                ln_arr[1] += sc
                                if wpa_val is not None:
                                    ln_arr[2] += wpa_val
                                    ln_arr[3] += 1

                            if lctx:
                                ctx_arr = pa["lane_contexts"][str(lctx)]
                                ctx_arr[0] += 1
                                ctx_arr[1] += sc
                                if wpa_val is not None:
                                    ctx_arr[2] += wpa_val
                                    ctx_arr[3] += 1

                    if progress_started_at is not None and (i == 0 or (i // 900) % 2 == 0 or i + 900 >= n_gp):
                        done_gp = min(n_gp, i + len(chunk))
                        self._set_progress(
                            project_id,
                            active=True,
                            stage="loading_cards",
                            label=f"Reading card & play rows ({done_gp:,} / {n_gp:,} player-games)…",
                            pct=18.0 + 44.0 * (done_gp / max(1, n_gp)),
                            processed=done_gp,
                            total=n_gp,
                            total_games=n_fg,
                            started_at=progress_started_at,
                        )

        catalog = self._load_catalog_map(project_id, flt.manifest_hash)
        artifact_catalog = (
            self._load_artifact_catalog_map(project_id, flt.manifest_hash)
            if include_artifacts
            else {}
        )
        return {
            "project_id": project_id,
            "id_to_key": id_to_key,
            "key_to_id": key_to_id,
            "catalog": catalog,
            "art_id_to_key": art_id_to_key,
            "art_key_to_id": art_key_to_id,
            "artifact_catalog": artifact_catalog,
            "games": filtered_games,
            "cards_by_gp": cards_by_gp,
            "play_agg": play_agg,
            "artifacts_by_gp": artifacts_by_gp,
            "art_trigger_agg": art_trigger_agg,
            "upgrade_agg": upgrade_agg,
            "perspectives": perspectives,
            "selected_perspective": selected_perspective,
            "num_lanes": num_lanes,
        }

    # ------------------------------------------------------------------
    # Ridge Regression & Synergy Core
    # ------------------------------------------------------------------

    @staticmethod
    def _compute_ridge_impact(
        games: list[tuple[Any, ...]],
        cards_by_gp: dict[int, list[tuple[Any, ...]]],
        card_ids: list[int],
    ) -> dict[int, float]:
        if len(games) < 5 or not card_ids:
            return {}
        cid_to_col = {cid: idx for idx, cid in enumerate(card_ids)}
        n_cards = len(card_ids)
        n_cols = 2 + n_cards

        batch_cap = 4096
        x_buf = np.zeros((batch_cap, n_cols), dtype=np.float64)
        y_buf = np.zeros(batch_cap, dtype=np.float64)
        xtx = np.zeros((n_cols, n_cols), dtype=np.float64)
        xty = np.zeros(n_cols, dtype=np.float64)
        row_idx = 0
        total_rows = 0

        def _flush() -> None:
            nonlocal row_idx, xtx, xty
            if row_idx == 0:
                return
            xc = x_buf[:row_idx]
            yc = y_buf[:row_idx]
            xtx += xc.T @ xc
            xty += xc.T @ yc
            xc.fill(0.0)
            row_idx = 0

        for g in games:
            players = g[5]
            k = len(players)
            if k == 2:
                p0, p1 = players[0], players[1]
                r = row_idx
                x_buf[r, 0] = 1.0
                if p0[4] is not None and p1[4] is not None:
                    x_buf[r, 1] = (p0[4] - p1[4]) / 400.0
                for gc in cards_by_gp.get(p0[0], ()):
                    if gc[5] > 0:
                        col = cid_to_col.get(gc[0])
                        if col is not None:
                            x_buf[r, 2 + col] += 1.0
                for gc in cards_by_gp.get(p1[0], ()):
                    if gc[5] > 0:
                        col = cid_to_col.get(gc[0])
                        if col is not None:
                            x_buf[r, 2 + col] -= 1.0
                y_buf[r] = p0[8] - 0.5
                row_idx += 1
                total_rows += 1
                if row_idx >= batch_cap:
                    _flush()
            elif k > 2:
                mean_score = sum(p[8] for p in players) / k
                rated = [p[4] for p in players if p[4] is not None]
                mean_rating = sum(rated) / len(rated) if rated else None

                mean_drawn: dict[int, float] = defaultdict(float)
                inv_k = 1.0 / k
                for p in players:
                    for gc in cards_by_gp.get(p[0], ()):
                        if gc[5] > 0:
                            mean_drawn[gc[0]] += inv_k

                for p in players:
                    r = row_idx
                    x_buf[r, 0] = 1.0 if p[1] == 0 else 0.0
                    if mean_rating is not None and p[4] is not None:
                        x_buf[r, 1] = (p[4] - mean_rating) / 400.0
                    p_drawn = {gc[0] for gc in cards_by_gp.get(p[0], ()) if gc[5] > 0}
                    for cid, avg_d in mean_drawn.items():
                        col = cid_to_col.get(cid)
                        if col is None:
                            continue
                        x_buf[r, 2 + col] = (1.0 if cid in p_drawn else 0.0) - avg_d
                    y_buf[r] = p[8] - mean_score
                    row_idx += 1
                    total_rows += 1
                    if row_idx >= batch_cap:
                        _flush()

        _flush()
        if total_rows < 5:
            return {}

        reg = np.zeros(n_cols, dtype=np.float64)
        reg[0] = 1e-4
        reg[1] = 1e-4
        reg[2:] = _RIDGE_LAMBDA
        xtx += np.diag(reg)

        try:
            beta = np.linalg.solve(xtx, xty)
        except np.linalg.LinAlgError:
            beta, *_ = np.linalg.lstsq(xtx, xty, rcond=None)

        out: dict[int, float] = {}
        for cid, col in cid_to_col.items():
            val = float(beta[2 + col])
            if math.isfinite(val):
                out[cid] = val
        return out

    @staticmethod
    def _compute_ridge_impact_joint(
        games: list[tuple[Any, ...]],
        cards_by_gp: dict[int, list[tuple[Any, ...]]],
        card_ids: list[int],
        artifacts_by_gp: dict[int, list[tuple[Any, ...]]],
        artifact_ids: list[int],
        unlockable_artifact_ids: list[int] | None = None,
    ) -> tuple[dict[int, float], dict[int, float], dict[int, float]]:
        """Joint Ridge regression over cards drawn + artifacts equipped (+ optional L2/L3 unlocked)."""
        if not artifact_ids:
            card_imp = MetaAnalyticsEngine._compute_ridge_impact(games, cards_by_gp, card_ids)
            return card_imp, {}, {}
        if len(games) < 5:
            return {}, {}, {}

        cid_to_col = {cid: idx for idx, cid in enumerate(card_ids)}
        aid_to_col = {aid: idx for idx, aid in enumerate(artifact_ids)}
        unlock_ids = list(unlockable_artifact_ids or [])
        uaid_to_col = {aid: idx for idx, aid in enumerate(unlock_ids)}

        n_cards = len(card_ids)
        n_arts = len(artifact_ids)
        n_unlock = len(unlock_ids)

        def _fit(include_unlocks: bool) -> np.ndarray | None:
            n_cols = 2 + n_cards + n_arts + (n_unlock if include_unlocks else 0)
            batch_cap = 4096
            x_buf = np.zeros((batch_cap, n_cols), dtype=np.float64)
            y_buf = np.zeros(batch_cap, dtype=np.float64)
            xtx = np.zeros((n_cols, n_cols), dtype=np.float64)
            xty = np.zeros(n_cols, dtype=np.float64)
            row_idx = 0
            total_rows = 0

            def _flush() -> None:
                nonlocal row_idx, xtx, xty
                if row_idx == 0:
                    return
                xc = x_buf[:row_idx]
                yc = y_buf[:row_idx]
                xtx += xc.T @ xc
                xty += xc.T @ yc
                xc.fill(0.0)
                row_idx = 0

            art_off = 2 + n_cards
            unl_off = art_off + n_arts

            for g in games:
                players = g[5]
                k = len(players)
                if k == 2:
                    p0, p1 = players[0], players[1]
                    r = row_idx
                    x_buf[r, 0] = 1.0
                    if p0[4] is not None and p1[4] is not None:
                        x_buf[r, 1] = (p0[4] - p1[4]) / 400.0
                    for gc in cards_by_gp.get(p0[0], ()):
                        if gc[5] > 0:
                            col = cid_to_col.get(gc[0])
                            if col is not None:
                                x_buf[r, 2 + col] += 1.0
                    for gc in cards_by_gp.get(p1[0], ()):
                        if gc[5] > 0:
                            col = cid_to_col.get(gc[0])
                            if col is not None:
                                x_buf[r, 2 + col] -= 1.0
                    for ga in artifacts_by_gp.get(p0[0], ()):
                        acol = aid_to_col.get(ga[0])
                        if acol is not None:
                            x_buf[r, art_off + acol] += 1.0
                        if include_unlocks and ga[3]:
                            ucol = uaid_to_col.get(ga[0])
                            if ucol is not None:
                                x_buf[r, unl_off + ucol] += 1.0
                    for ga in artifacts_by_gp.get(p1[0], ()):
                        acol = aid_to_col.get(ga[0])
                        if acol is not None:
                            x_buf[r, art_off + acol] -= 1.0
                        if include_unlocks and ga[3]:
                            ucol = uaid_to_col.get(ga[0])
                            if ucol is not None:
                                x_buf[r, unl_off + ucol] -= 1.0
                    y_buf[r] = p0[8] - 0.5
                    row_idx += 1
                    total_rows += 1
                    if row_idx >= batch_cap:
                        _flush()
                elif k > 2:
                    mean_score = sum(p[8] for p in players) / k
                    rated = [p[4] for p in players if p[4] is not None]
                    mean_rating = sum(rated) / len(rated) if rated else None
                    inv_k = 1.0 / k

                    mean_drawn: dict[int, float] = defaultdict(float)
                    mean_art_eq: dict[int, float] = defaultdict(float)
                    mean_art_un: dict[int, float] = defaultdict(float)
                    for p in players:
                        for gc in cards_by_gp.get(p[0], ()):
                            if gc[5] > 0:
                                mean_drawn[gc[0]] += inv_k
                        for ga in artifacts_by_gp.get(p[0], ()):
                            mean_art_eq[ga[0]] += inv_k
                            if include_unlocks and ga[3]:
                                mean_art_un[ga[0]] += inv_k

                    for p in players:
                        r = row_idx
                        x_buf[r, 0] = 1.0 if p[1] == 0 else 0.0
                        if mean_rating is not None and p[4] is not None:
                            x_buf[r, 1] = (p[4] - mean_rating) / 400.0
                        p_drawn = {gc[0] for gc in cards_by_gp.get(p[0], ()) if gc[5] > 0}
                        for cid, avg_d in mean_drawn.items():
                            col = cid_to_col.get(cid)
                            if col is not None:
                                x_buf[r, 2 + col] = (1.0 if cid in p_drawn else 0.0) - avg_d
                        p_arts = artifacts_by_gp.get(p[0], ())
                        p_eq = {ga[0] for ga in p_arts}
                        for aid, avg_a in mean_art_eq.items():
                            acol = aid_to_col.get(aid)
                            if acol is not None:
                                x_buf[r, art_off + acol] = (1.0 if aid in p_eq else 0.0) - avg_a
                        if include_unlocks:
                            p_un = {ga[0] for ga in p_arts if ga[3]}
                            for aid, avg_u in mean_art_un.items():
                                ucol = uaid_to_col.get(aid)
                                if ucol is not None:
                                    x_buf[r, unl_off + ucol] = (1.0 if aid in p_un else 0.0) - avg_u
                        y_buf[r] = p[8] - mean_score
                        row_idx += 1
                        total_rows += 1
                        if row_idx >= batch_cap:
                            _flush()

            _flush()
            if total_rows < 5:
                return None

            reg = np.zeros(n_cols, dtype=np.float64)
            reg[0] = 1e-4
            reg[1] = 1e-4
            reg[2:] = _RIDGE_LAMBDA
            xtx += np.diag(reg)

            try:
                return np.linalg.solve(xtx, xty)
            except np.linalg.LinAlgError:
                beta, *_ = np.linalg.lstsq(xtx, xty, rcond=None)
                return beta

        beta_eq = _fit(False)
        if beta_eq is None:
            return {}, {}, {}

        card_out: dict[int, float] = {}
        for cid, col in cid_to_col.items():
            val = float(beta_eq[2 + col])
            if math.isfinite(val):
                card_out[cid] = val

        art_eq_out: dict[int, float] = {}
        art_off = 2 + n_cards
        for aid, col in aid_to_col.items():
            val = float(beta_eq[art_off + col])
            if math.isfinite(val):
                art_eq_out[aid] = val

        art_un_out: dict[int, float] = {}
        if n_unlock > 0:
            beta_un = _fit(True)
            if beta_un is not None:
                unl_off = art_off + n_arts
                for aid, col in uaid_to_col.items():
                    val = float(beta_un[unl_off + col])
                    if math.isfinite(val):
                        art_un_out[aid] = val

        return card_out, art_eq_out, art_un_out

    @staticmethod
    def _compute_ridge_upgrade_impact(
        games: list[tuple[Any, ...]],
        cards_by_gp: dict[int, list[tuple[Any, ...]]],
        card_ids: list[int],
        artifacts_by_gp: dict[int, list[tuple[Any, ...]]],
        artifact_ids: list[int],
        upgradeable_card_ids: list[int],
    ) -> dict[int, float]:
        """Estimate marginal Ridge beta for upgrading each card, controlling for cards drawn, artifacts, rating, and seat."""
        if len(games) < 5 or not upgradeable_card_ids:
            return {}
        cid_to_col = {cid: idx for idx, cid in enumerate(card_ids)}
        aid_to_col = {aid: idx for idx, aid in enumerate(artifact_ids)}
        ucid_to_col = {cid: idx for idx, cid in enumerate(upgradeable_card_ids)}
        n_cards = len(card_ids)
        n_arts = len(artifact_ids)
        n_upgs = len(upgradeable_card_ids)
        art_off = 2 + n_cards
        upg_off = art_off + n_arts
        n_cols = upg_off + n_upgs

        batch_cap = 4096
        x_buf = np.zeros((batch_cap, n_cols), dtype=np.float64)
        y_buf = np.zeros(batch_cap, dtype=np.float64)
        xtx = np.zeros((n_cols, n_cols), dtype=np.float64)
        xty = np.zeros(n_cols, dtype=np.float64)
        row_idx = 0
        total_rows = 0

        def _flush() -> None:
            nonlocal row_idx, xtx, xty
            if row_idx == 0:
                return
            xc = x_buf[:row_idx]
            yc = y_buf[:row_idx]
            xtx += xc.T @ xc
            xty += xc.T @ yc
            xc.fill(0.0)
            row_idx = 0

        for g in games:
            players = g[5]
            k = len(players)
            if k == 2:
                p0, p1 = players[0], players[1]
                r = row_idx
                x_buf[r, 0] = 1.0
                if p0[4] is not None and p1[4] is not None:
                    x_buf[r, 1] = (p0[4] - p1[4]) / 400.0
                for gc in cards_by_gp.get(p0[0], ()):
                    if gc[5] > 0:
                        col = cid_to_col.get(gc[0])
                        if col is not None:
                            x_buf[r, 2 + col] += 1.0
                    if (len(gc) > 16 and (gc[14] > 0 or gc[16] > 0)):
                        ucol = ucid_to_col.get(gc[0])
                        if ucol is not None:
                            x_buf[r, upg_off + ucol] += 1.0
                for gc in cards_by_gp.get(p1[0], ()):
                    if gc[5] > 0:
                        col = cid_to_col.get(gc[0])
                        if col is not None:
                            x_buf[r, 2 + col] -= 1.0
                    if (len(gc) > 16 and (gc[14] > 0 or gc[16] > 0)):
                        ucol = ucid_to_col.get(gc[0])
                        if ucol is not None:
                            x_buf[r, upg_off + ucol] -= 1.0
                if n_arts > 0:
                    for ga in artifacts_by_gp.get(p0[0], ()):
                        acol = aid_to_col.get(ga[0])
                        if acol is not None:
                            x_buf[r, art_off + acol] += 1.0
                    for ga in artifacts_by_gp.get(p1[0], ()):
                        acol = aid_to_col.get(ga[0])
                        if acol is not None:
                            x_buf[r, art_off + acol] -= 1.0
                y_buf[r] = p0[8] - 0.5
                row_idx += 1
                total_rows += 1
                if row_idx >= batch_cap:
                    _flush()
            elif k > 2:
                mean_score = sum(p[8] for p in players) / k
                rated = [p[4] for p in players if p[4] is not None]
                mean_rating = sum(rated) / len(rated) if rated else None
                inv_k = 1.0 / k

                mean_drawn: dict[int, float] = defaultdict(float)
                mean_art: dict[int, float] = defaultdict(float)
                mean_upg: dict[int, float] = defaultdict(float)
                for p in players:
                    for gc in cards_by_gp.get(p[0], ()):
                        if gc[5] > 0:
                            mean_drawn[gc[0]] += inv_k
                        if len(gc) > 16 and (gc[14] > 0 or gc[16] > 0):
                            mean_upg[gc[0]] += inv_k
                    if n_arts > 0:
                        for ga in artifacts_by_gp.get(p[0], ()):
                            mean_art[ga[0]] += inv_k

                for p in players:
                    r = row_idx
                    x_buf[r, 0] = 1.0 if p[1] == 0 else 0.0
                    if mean_rating is not None and p[4] is not None:
                        x_buf[r, 1] = (p[4] - mean_rating) / 400.0
                    p_cards = cards_by_gp.get(p[0], ())
                    p_drawn = {gc[0] for gc in p_cards if gc[5] > 0}
                    p_upg = {gc[0] for gc in p_cards if len(gc) > 16 and (gc[14] > 0 or gc[16] > 0)}
                    for cid, avg_d in mean_drawn.items():
                        col = cid_to_col.get(cid)
                        if col is not None:
                            x_buf[r, 2 + col] = (1.0 if cid in p_drawn else 0.0) - avg_d
                    if n_arts > 0:
                        p_eq = {ga[0] for ga in artifacts_by_gp.get(p[0], ())}
                        for aid, avg_a in mean_art.items():
                            acol = aid_to_col.get(aid)
                            if acol is not None:
                                x_buf[r, art_off + acol] = (1.0 if aid in p_eq else 0.0) - avg_a
                    for cid, avg_u in mean_upg.items():
                        ucol = ucid_to_col.get(cid)
                        if ucol is not None:
                            x_buf[r, upg_off + ucol] = (1.0 if cid in p_upg else 0.0) - avg_u
                    y_buf[r] = p[8] - mean_score
                    row_idx += 1
                    total_rows += 1
                    if row_idx >= batch_cap:
                        _flush()

        _flush()
        if total_rows < 5:
            return {}

        reg = np.zeros(n_cols, dtype=np.float64)
        reg[0] = 1e-4
        reg[1] = 1e-4
        reg[2:] = _RIDGE_LAMBDA
        xtx += np.diag(reg)
        try:
            beta = np.linalg.solve(xtx, xty)
        except np.linalg.LinAlgError:
            beta, *_ = np.linalg.lstsq(xtx, xty, rcond=None)

        out: dict[int, float] = {}
        for cid, col in ucid_to_col.items():
            val = float(beta[upg_off + col])
            if math.isfinite(val):
                out[cid] = val
        return out

    @staticmethod
    def _compute_card_artifact_synergies(
        games: list[tuple[Any, ...]],
        cards_by_gp: dict[int, list[tuple[Any, ...]]],
        artifacts_by_gp: dict[int, list[tuple[Any, ...]]],
        card_base_wr: dict[int, float],
        art_base_wr: dict[int, float],
        art_unlock_rate: dict[int, float],
        art_avg_unlock_round: dict[int, float | None],
        base_wr: float,
        min_pair_games: int,
    ) -> dict[tuple[int, int], dict[str, Any]]:
        """Bidirectional Card (drawn) <-> Artifact (equipped) WR lift + unlock-enabler metrics."""
        # (cid, aid) -> [games, wins, unlocked_n, unlock_round_sum, unlock_round_cnt]
        acc: dict[tuple[int, int], list[float]] = {}
        card_freq: dict[int, int] = defaultdict(int)
        art_freq: dict[int, int] = defaultdict(int)
        total_art_pg = 0

        for g in games:
            for p in g[5]:
                gp_id = p[0]
                arts = artifacts_by_gp.get(gp_id)
                if not arts:
                    continue
                total_art_pg += 1
                sc = p[8]
                drawn_cids = [gc[0] for gc in cards_by_gp.get(gp_id, ()) if gc[5] > 0]
                for cid in drawn_cids:
                    card_freq[cid] += 1
                for ga in arts:
                    aid = ga[0]
                    art_freq[aid] += 1
                    is_un = 1.0 if ga[3] else 0.0
                    u_round = ga[4]
                    for cid in drawn_cids:
                        k = (cid, aid)
                        rec = acc.get(k)
                        if rec is None:
                            rec = [0.0, 0.0, 0.0, 0.0, 0.0]
                            acc[k] = rec
                        rec[0] += 1.0
                        rec[1] += sc
                        rec[2] += is_un
                        if ga[3] and u_round is not None and int(u_round) > 0:
                            rec[3] += float(u_round)
                            rec[4] += 1.0

        if total_art_pg == 0:
            return {}

        logit_base = _logit(base_wr)
        out: dict[tuple[int, int], dict[str, Any]] = {}
        for (cid, aid), (n_f, wins_f, un_f, ur_sum, ur_cnt) in acc.items():
            n = int(round(n_f))
            if n < min_pair_games:
                continue
            wr = wins_f / n
            pc = card_base_wr.get(cid, base_wr)
            pa = art_base_wr.get(aid, base_wr)
            p_exp = _sigmoid(_logit(pc) + _logit(pa) - logit_base)
            raw_lift = wr - p_exp
            shrunk_lift = (n / (n + _SYNERGY_SHRINK_K)) * raw_lift

            fc = max(1, card_freq.get(cid, 1)) / max(1, total_art_pg)
            fa = max(1, art_freq.get(aid, 1)) / max(1, total_art_pg)
            fca = max(1e-9, n / max(1, total_art_pg))
            pmi = math.log2(max(1e-9, fca / max(1e-9, fc * fa)))

            u_rate = un_f / n
            base_u = art_unlock_rate.get(aid)
            unlock_rate_lift_raw: float | None = None
            unlock_rate_lift: float | None = None
            if base_u is not None and base_u < 0.999:
                unlock_rate_lift_raw = u_rate - base_u
                unlock_rate_lift = (n / (n + _WPA_SHRINK_K)) * unlock_rate_lift_raw

            avg_ur = (ur_sum / ur_cnt) if ur_cnt > 0 else None
            base_ur = art_avg_unlock_round.get(aid)
            speed_delta = (
                (avg_ur - base_ur) if (avg_ur is not None and base_ur is not None) else None
            )

            out[(cid, aid)] = {
                "games": n,
                "wins": wins_f,
                "win_rate": wr,
                "expected_wr": p_exp,
                "lift_raw": raw_lift,
                "lift": shrunk_lift,
                "pmi": pmi,
                "unlock_rate": u_rate,
                "unlock_rate_lift_raw": unlock_rate_lift_raw,
                "unlock_rate_lift": unlock_rate_lift,
                "avg_unlock_round": avg_ur,
                "unlock_speed_delta": speed_delta,
            }
        return out

    @staticmethod
    def _compute_artifact_pair_metrics(
        games: list[tuple[Any, ...]],
        artifacts_by_gp: dict[int, list[tuple[Any, ...]]],
        art_base_wr: dict[int, float],
        base_wr: float,
        min_pair_games: int,
    ) -> dict[str, dict[tuple[int, int], dict[str, Any]]]:
        """Same-player Artifact<->Artifact pairings and 1v1 opponent Artifact counters."""
        pair_counts: dict[tuple[int, int], list[float]] = {}
        counter_counts: dict[tuple[int, int], list[float]] = {}
        art_freq: dict[int, int] = defaultdict(int)
        total_art_pg = 0

        def _acc(store: dict[tuple[int, int], list[float]], k: tuple[int, int], sc: float) -> None:
            rec = store.get(k)
            if rec is None:
                store[k] = [1.0, sc]
            else:
                rec[0] += 1.0
                rec[1] += sc

        for g in games:
            players = g[5]
            for p in players:
                arts = artifacts_by_gp.get(p[0])
                if not arts:
                    continue
                total_art_pg += 1
                sc = p[8]
                aids = sorted({ga[0] for ga in arts})
                for aid in aids:
                    art_freq[aid] += 1
                for i in range(len(aids)):
                    for j in range(i + 1, len(aids)):
                        _acc(pair_counts, (aids[i], aids[j]), sc)

            if len(players) == 2:
                p0, p1 = players[0], players[1]
                a0 = [ga[0] for ga in artifacts_by_gp.get(p0[0], ())]
                a1 = [ga[0] for ga in artifacts_by_gp.get(p1[0], ())]
                if a0 and a1:
                    s0, s1 = p0[8], p1[8]
                    for x in a0:
                        for y in a1:
                            if x == y:
                                continue
                            _acc(counter_counts, (x, y), s0)
                            _acc(counter_counts, (y, x), s1)

        if total_art_pg == 0:
            return {"pairs": {}, "counters": {}}

        logit_base = _logit(base_wr)

        def _finalize(
            store: dict[tuple[int, int], list[float]], *, is_counter: bool = False
        ) -> dict[tuple[int, int], dict[str, Any]]:
            out: dict[tuple[int, int], dict[str, Any]] = {}
            for (a, b), (n_f, wins_f) in store.items():
                n = int(round(n_f))
                if n < min_pair_games:
                    continue
                wr = wins_f / n
                pa = art_base_wr.get(a, base_wr)
                pb = art_base_wr.get(b, base_wr)
                if is_counter:
                    p_exp = _sigmoid(_logit(pa) + _logit(1.0 - pb) - _logit(0.5))
                else:
                    p_exp = _sigmoid(_logit(pa) + _logit(pb) - logit_base)
                raw_lift = wr - p_exp
                shrunk_lift = (n / (n + _SYNERGY_SHRINK_K)) * raw_lift
                fa = max(1, art_freq.get(a, 1)) / max(1, total_art_pg)
                fb = max(1, art_freq.get(b, 1)) / max(1, total_art_pg)
                fab = max(1e-9, n / max(1, total_art_pg))
                pmi = math.log2(max(1e-9, fab / max(1e-9, fa * fb)))
                out[(a, b)] = {
                    "games": n,
                    "wins": wins_f,
                    "win_rate": wr,
                    "expected_wr": p_exp,
                    "lift_raw": raw_lift,
                    "lift": shrunk_lift,
                    "pmi": pmi,
                }
            return out

        return {
            "pairs": _finalize(pair_counts, is_counter=False),
            "counters": _finalize(counter_counts, is_counter=True),
        }

    @staticmethod
    def _compute_pair_metrics(
        games: list[tuple[Any, ...]],
        cards_by_gp: dict[int, list[tuple[Any, ...]]],
        card_base_wr: dict[int, float],
        base_wr: float,
        min_pair_games: int,
        all_card_ids: list[int] | None = None,
    ) -> dict[str, dict[tuple[int, int], dict[str, Any]]]:
        """Compute multi-level synergy (played, same_lane, deck) and 1v1 opponent counters."""
        total_pg = sum(len(g[5]) for g in games)
        if total_pg == 0:
            return {"played": {}, "same_lane": {}, "deck": {}, "counters": {}}

        card_ids = sorted(all_card_ids) if all_card_ids is not None else sorted(card_base_wr.keys())
        n_cards = len(card_ids)
        lane_counts: dict[tuple[int, int], list[float]] = {}
        single_played_freq: dict[int, int] = defaultdict(int)
        single_deck_freq: dict[int, int] = defaultdict(int)
        single_drawn_freq: dict[int, int] = defaultdict(int)

        def _acc(store: dict[tuple[int, int], list[float]], k: tuple[int, int], sc: float) -> None:
            entry = store.get(k)
            if entry is None:
                store[k] = [1.0, sc]
            else:
                entry[0] += 1.0
                entry[1] += sc

        if 0 < n_cards <= 1500:
            cid_to_idx = {cid: idx for idx, cid in enumerate(card_ids)}
            batch_cap = 4096
            d_buf = np.zeros((batch_cap, n_cards), dtype=np.float64)
            p_buf = np.zeros((batch_cap, n_cards), dtype=np.float64)
            y_buf = np.zeros(batch_cap, dtype=np.float64)
            deck_n_mat = np.zeros((n_cards, n_cards), dtype=np.float64)
            deck_w_mat = np.zeros((n_cards, n_cards), dtype=np.float64)
            play_n_mat = np.zeros((n_cards, n_cards), dtype=np.float64)
            play_w_mat = np.zeros((n_cards, n_cards), dtype=np.float64)
            pg_row = 0

            r0_buf = np.zeros((batch_cap, n_cards), dtype=np.float64)
            r1_buf = np.zeros((batch_cap, n_cards), dtype=np.float64)
            s0_buf = np.zeros(batch_cap, dtype=np.float64)
            s1_buf = np.zeros(batch_cap, dtype=np.float64)
            ctr_n_mat = np.zeros((n_cards, n_cards), dtype=np.float64)
            ctr_w_mat = np.zeros((n_cards, n_cards), dtype=np.float64)
            g1v1_row = 0

            def _flush_pg() -> None:
                nonlocal pg_row, deck_n_mat, deck_w_mat, play_n_mat, play_w_mat
                if pg_row == 0:
                    return
                dc = d_buf[:pg_row]
                pc = p_buf[:pg_row]
                yc = y_buf[:pg_row, None]
                deck_n_mat += dc.T @ dc
                deck_w_mat += dc.T @ (dc * yc)
                play_n_mat += pc.T @ pc
                play_w_mat += pc.T @ (pc * yc)
                dc.fill(0.0)
                pc.fill(0.0)
                pg_row = 0

            def _flush_1v1() -> None:
                nonlocal g1v1_row, ctr_n_mat, ctr_w_mat
                if g1v1_row == 0:
                    return
                r0c = r0_buf[:g1v1_row]
                r1c = r1_buf[:g1v1_row]
                s0c = s0_buf[:g1v1_row, None]
                s1c = s1_buf[:g1v1_row, None]
                cross = r0c.T @ r1c
                ctr_n_mat += cross
                ctr_n_mat += cross.T
                ctr_w_mat += r0c.T @ (r1c * s0c)
                ctr_w_mat += r1c.T @ (r0c * s1c)
                r0c.fill(0.0)
                r1c.fill(0.0)
                g1v1_row = 0

            for g in games:
                players = g[5]
                for p in players:
                    gp_id = p[0]
                    sc = p[8]
                    clist = cards_by_gp.get(gp_id, ())
                    r = pg_row
                    y_buf[r] = sc
                    laned: list[tuple[int, int]] = []
                    for gc in clist:
                        cid = gc[0]
                        idx = cid_to_idx.get(cid)
                        if idx is None:
                            continue
                        d_buf[r, idx] = 1.0
                        single_deck_freq[cid] += 1
                        if gc[5] > 0:
                            single_drawn_freq[cid] += 1
                        if gc[6] > 0:
                            p_buf[r, idx] = 1.0
                            single_played_freq[cid] += 1
                            lm = int(gc[8] or 0)
                            if lm != 0:
                                laned.append((cid, lm))
                    n_laned = len(laned)
                    if n_laned >= 2:
                        for i in range(n_laned):
                            a, la = laned[i]
                            for j in range(i + 1, n_laned):
                                b, lb = laned[j]
                                if (la & lb) != 0:
                                    _acc(lane_counts, (a, b) if a < b else (b, a), sc)
                    pg_row += 1
                    if pg_row >= batch_cap:
                        _flush_pg()

                if len(players) == 2:
                    p0, p1 = players[0], players[1]
                    gr = g1v1_row
                    s0_buf[gr] = p0[8]
                    s1_buf[gr] = p1[8]
                    for gc in cards_by_gp.get(p0[0], ()):
                        if gc[5] > 0:
                            idx = cid_to_idx.get(gc[0])
                            if idx is not None:
                                r0_buf[gr, idx] = 1.0
                    for gc in cards_by_gp.get(p1[0], ()):
                        if gc[5] > 0:
                            idx = cid_to_idx.get(gc[0])
                            if idx is not None:
                                r1_buf[gr, idx] = 1.0
                    g1v1_row += 1
                    if g1v1_row >= batch_cap:
                        _flush_1v1()

            _flush_pg()
            _flush_1v1()
            np.fill_diagonal(ctr_n_mat, 0.0)

            def _extract_upper(n_mat: np.ndarray, w_mat: np.ndarray) -> dict[tuple[int, int], list[float]]:
                out_d: dict[tuple[int, int], list[float]] = {}
                iu, ju = np.nonzero(np.triu(n_mat >= min_pair_games, k=1))
                for i_idx, j_idx in zip(iu.tolist(), ju.tolist()):
                    out_d[(card_ids[i_idx], card_ids[j_idx])] = [
                        float(n_mat[i_idx, j_idx]),
                        float(w_mat[i_idx, j_idx]),
                    ]
                return out_d

            deck_counts = _extract_upper(deck_n_mat, deck_w_mat)
            played_counts = _extract_upper(play_n_mat, play_w_mat)
            counter_counts: dict[tuple[int, int], list[float]] = {}
            ic, jc = np.nonzero(ctr_n_mat >= min_pair_games)
            for i_idx, j_idx in zip(ic.tolist(), jc.tolist()):
                if i_idx != j_idx:
                    counter_counts[(card_ids[i_idx], card_ids[j_idx])] = [
                        float(ctr_n_mat[i_idx, j_idx]),
                        float(ctr_w_mat[i_idx, j_idx]),
                    ]
        else:
            played_counts = {}
            deck_counts = {}
            counter_counts = {}
            for g in games:
                players = g[5]
                for p in players:
                    gp_id = p[0]
                    sc = p[8]
                    clist = sorted(cards_by_gp.get(gp_id, ()), key=lambda x: x[0])
                    for gc in clist:
                        cid = gc[0]
                        single_deck_freq[cid] += 1
                        if gc[5] > 0:
                            single_drawn_freq[cid] += 1
                        if gc[6] > 0:
                            single_played_freq[cid] += 1
                    for i in range(len(clist)):
                        gca = clist[i]
                        a = gca[0]
                        pa = gca[6] > 0
                        la = int(gca[8] or 0)
                        for j in range(i + 1, len(clist)):
                            gcb = clist[j]
                            b = gcb[0]
                            _acc(deck_counts, (a, b), sc)
                            if pa and gcb[6] > 0:
                                _acc(played_counts, (a, b), sc)
                                if (la & int(gcb[8] or 0)) != 0:
                                    _acc(lane_counts, (a, b), sc)

                if len(players) == 2:
                    p0, p1 = players[0], players[1]
                    s0 = p0[8]
                    s1 = p1[8]
                    d0 = [gc[0] for gc in cards_by_gp.get(p0[0], ()) if gc[5] > 0]
                    d1 = [gc[0] for gc in cards_by_gp.get(p1[0], ()) if gc[5] > 0]
                    for a in d0:
                        for b in d1:
                            if a == b:
                                continue
                            _acc(counter_counts, (a, b), s0)
                            _acc(counter_counts, (b, a), s1)

        logit_base = _logit(base_wr)

        def _finalize(
            store: dict[tuple[int, int], list[float]],
            freq_map: dict[int, int],
            *,
            is_counter: bool = False,
        ) -> dict[tuple[int, int], dict[str, Any]]:
            out: dict[tuple[int, int], dict[str, Any]] = {}
            for (a, b), (n_f, wins_f) in store.items():
                n = int(round(n_f))
                if n < min_pair_games:
                    continue
                wr = wins_f / n
                pa = card_base_wr.get(a, base_wr)
                pb = card_base_wr.get(b, base_wr)
                if is_counter:
                    p_exp = _sigmoid(_logit(pa) + _logit(1.0 - pb) - _logit(0.5))
                else:
                    p_exp = _sigmoid(_logit(pa) + _logit(pb) - logit_base)
                raw_lift = wr - p_exp
                shrunk_lift = (n / (n + _SYNERGY_SHRINK_K)) * raw_lift
                fa = max(1, freq_map.get(a, 1)) / max(1, total_pg)
                fb = max(1, freq_map.get(b, 1)) / max(1, total_pg)
                fab = max(1e-9, n / max(1, total_pg))
                pmi = math.log2(max(1e-9, fab / max(1e-9, fa * fb)))
                out[(a, b)] = {
                    "games": n,
                    "wins": wins_f,
                    "win_rate": wr,
                    "expected_wr": p_exp,
                    "lift_raw": raw_lift,
                    "lift": shrunk_lift,
                    "pmi": pmi,
                }
            return out

        return {
            "played": _finalize(played_counts, single_played_freq),
            "same_lane": _finalize(lane_counts, single_played_freq),
            "deck": _finalize(deck_counts, single_deck_freq),
            "counters": _finalize(counter_counts, single_drawn_freq, is_counter=True),
        }

    # ------------------------------------------------------------------
    # Core Overview & Card Aggregation
    # ------------------------------------------------------------------

    def _compute_full_state(self, flt: MetaFilter) -> dict[str, Any]:
        project_id = self.db.resolve_project_id(flt.project)
        self._remember_project(flt.project, project_id)
        if not project_id:
            return {
                "project": flt.project,
                "project_id": None,
                "kpis": {
                    "games": 0,
                    "player_games": 0,
                    "cards": 0,
                    "avg_rounds": 0.0,
                    "p1_win_rate": None,
                    "critic_coverage_pct": 0.0,
                    "critic_perspective": flt.critic_perspective,
                },
                "cards": [],
                "upgrades": [],
                "upgrades_kpis": {
                    "games": 0,
                    "upgrade_games": 0,
                    "cards_with_upgrades": 0,
                    "avg_upgrades_per_game": 0.0,
                    "avg_wasted_rate": None,
                    "critic_upgrade_coverage_pct": 0.0,
                },
                "synergies": {"played": [], "same_lane": [], "deck": [], "counters": []},
                "_internal": None,
            }

        with self._compute_sem:
            started_at = self._set_progress(
                project_id,
                active=True,
                stage="loading_games",
                label="Starting card meta analysis…",
                pct=1.0,
            )
            self._progress_tls.started_at = started_at
            try:
                return self._compute_full_state_impl(flt, project_id)
            finally:
                self._progress_tls.started_at = None
                self._set_progress(project_id, active=False)

    def _compute_full_state_impl(self, flt: MetaFilter, project_id: str) -> dict[str, Any]:
        started_at: float | None = getattr(self._progress_tls, "started_at", None)
        ds = self._get_cached_dataset(
            flt,
            project_id,
            include_plays=True,
            include_artifacts=True,
            include_artifact_triggers=True,
            include_upgrades=True,
            progress_started_at=started_at,
        )
        games = ds["games"]
        cards_by_gp = ds["cards_by_gp"]
        play_agg = ds["play_agg"]
        upgrade_agg = ds.get("upgrade_agg") or {}
        id_to_key = ds["id_to_key"]
        catalog = ds["catalog"]
        selected_persp = ds["selected_perspective"]
        num_lanes = ds["num_lanes"]

        total_games = len(games)
        total_pg = sum(len(g[5]) for g in games)
        if started_at is not None and total_games > 0:
            self._set_progress(
                project_id,
                active=True,
                stage="aggregating_cards",
                label=f"Aggregating card funnel & WPA across {total_games:,} games…",
                pct=64.0,
                processed=total_games,
                total=total_games,
                total_games=total_games,
                started_at=started_at,
            )
        if total_games == 0 or total_pg == 0:
            return {
                "project": flt.project,
                "project_id": project_id,
                "kpis": {
                    "games": 0,
                    "player_games": 0,
                    "cards": 0,
                    "avg_rounds": 0.0,
                    "p1_win_rate": None,
                    "critic_coverage_pct": 0.0,
                    "critic_perspective": selected_persp,
                },
                "cards": [],
                "upgrades": [],
                "upgrades_kpis": {
                    "games": 0,
                    "upgrade_games": 0,
                    "cards_with_upgrades": 0,
                    "avg_upgrades_per_game": 0.0,
                    "avg_wasted_rate": None,
                    "critic_upgrade_coverage_pct": 0.0,
                },
                "synergies": {"played": [], "same_lane": [], "deck": [], "counters": []},
                "_internal": None,
            }

        p1_scores = [
            g[5][0][8]
            for g in games
            if g[5] and g[5][0][1] == 0
        ]
        p1_wr = _safe_div(sum(p1_scores), len(p1_scores))
        avg_rounds = sum(g[2] for g in games) / total_games
        base_wr = sum(p[8] for g in games for p in g[5]) / total_pg

        # Per-card accumulators
        stats: dict[int, dict[str, Any]] = {}

        def _card_acc(cid: int) -> dict[str, Any]:
            st = stats.get(cid)
            if st is None:
                st = {
                    "games_in_deck": 0,
                    "copies_total": 0,
                    "deck_wins": 0.0,
                    "oh_games": 0,
                    "oh_wins": 0.0,
                    "mull_offered": 0,
                    "mull_kept": 0,
                    "mull_kept_wins": 0.0,
                    "mull_tossed_wins": 0.0,
                    "drawn_games": 0,
                    "drawn_wins": 0.0,
                    "gns_games": 0,
                    "gns_wins": 0.0,
                    "played_games": 0,
                    "played_wins": 0.0,
                    "not_played_in_deck_games": 0,
                    "not_played_in_deck_wins": 0.0,
                    "drawn_not_played_games": 0,
                    "drawn_not_played_wins": 0.0,
                    "total_drawn_copies": 0,
                    "total_played_copies": 0,
                    "first_turn_sum": 0,
                    "first_turn_count": 0,
                    "rounds_when_played_sum": 0,
                    # Mirror-filtered raw accumulators (identical to full when exclude_mirrors=False)
                    "nm_oh_games": 0,
                    "nm_oh_wins": 0.0,
                    "nm_drawn_games": 0,
                    "nm_drawn_wins": 0.0,
                    "nm_gns_games": 0,
                    "nm_gns_wins": 0.0,
                    "nm_played_games": 0,
                    "nm_played_wins": 0.0,
                    "nm_not_played_games": 0,
                    "nm_not_played_wins": 0.0,
                    "nm_dnp_games": 0,
                    "nm_dnp_wins": 0.0,
                    # Critic WPA
                    "critic_play_sum": 0.0,
                    "critic_play_cnt": 0,
                    "critic_draw_sum": 0.0,
                    "critic_draw_cnt": 0,
                    # Seat split (GIH)
                    "p1_games": 0,
                    "p1_wins": 0.0,
                    "p2_games": 0,
                    "p2_wins": 0.0,
                    # Decks
                    "decks": defaultdict(lambda: [0, 0.0]),
                    # Lane stats: lane_idx -> [plays, wins, wpa_sum, wpa_cnt]
                    "lanes": {i: [0, 0.0, 0.0, 0] for i in range(num_lanes)},
                    "global_plays": [0, 0.0, 0.0, 0],
                    "lane_contexts": defaultdict(lambda: [0, 0.0, 0.0, 0]),
                    # Turn curve: bucket (1..13) -> [plays, wins, wpa_sum, wpa_cnt]
                    "turns": defaultdict(lambda: [0, 0.0, 0.0, 0]),
                    "upgrade_tiers": defaultdict(lambda: [0, 0.0, 0.0, 0, 0, 0, 0.0]),
                    "all_plays_turn_sum": 0,
                    "all_plays_count": 0,
                    # Upgrade accumulators
                    "games_upgraded": 0,
                    "games_upgraded_wins": 0.0,
                    "games_played_upgraded": 0,
                    "games_played_upgraded_wins": 0.0,
                    "games_played_base_only": 0,
                    "games_played_base_only_wins": 0.0,
                    "games_upgraded_not_played": 0,
                    "games_upgraded_not_played_wins": 0.0,
                    "nm_upg_played_games": 0,
                    "nm_upg_played_wins": 0.0,
                    "nm_base_played_games": 0,
                    "nm_base_played_wins": 0.0,
                    "total_upgrade_events": 0,
                    "total_upgraded_plays": 0,
                    "max_upgrade_level_sum": 0,
                    "max_upgrade_level_seen": 0,
                    "upgrade_turns": [],
                    "upgrade_lag_sum": 0,
                    "upgrade_lag_cnt": 0,
                    "survival_upg_obs": [],
                    "critic_upgrade_sum": 0.0,
                    "critic_upgrade_cnt": 0,
                }
                stats[cid] = st
            return st

        critic_games_count = 0
        upgrade_games_count = 0
        critic_upgrade_games_count = 0
        total_upgrade_events_global = 0
        exclude_mirrors = flt.exclude_mirrors
        empty_set: set[int] = set()

        for g in games:
            rounds_v = g[2]
            persp = g[3]
            use_critic = (
                selected_persp is None
                or persp is None
                or str(persp) == selected_persp
            )
            game_has_critic = False
            game_has_upgrade = False
            game_has_critic_upgrade = False
            players = g[5]

            # Precompute 1v1 mirror sets for this game
            if exclude_mirrors and len(players) == 2:
                c0_list = cards_by_gp.get(players[0][0], ())
                c1_list = cards_by_gp.get(players[1][0], ())
                c0_map = {gc[0]: gc for gc in c0_list}
                both_in_deck: set[int] = set()
                both_drawn: set[int] = set()
                both_played: set[int] = set()
                both_oh: set[int] = set()
                both_upgraded_played: set[int] = set()
                for gc1 in c1_list:
                    cid = gc1[0]
                    gc0 = c0_map.get(cid)
                    if gc0 is not None:
                        both_in_deck.add(cid)
                        if gc0[5] > 0 and gc1[5] > 0:
                            both_drawn.add(cid)
                        if gc0[6] > 0 and gc1[6] > 0:
                            both_played.add(cid)
                        if gc0[2] > 0 and gc1[2] > 0:
                            both_oh.add(cid)
                        if len(gc0) > 16 and len(gc1) > 16 and gc0[16] > 0 and gc1[16] > 0:
                            both_upgraded_played.add(cid)
            else:
                both_in_deck = empty_set
                both_drawn = empty_set
                both_played = empty_set
                both_oh = empty_set
                both_upgraded_played = empty_set

            for p in players:
                gp_id = p[0]
                seat = p[1]
                deck_label = str(p[6] or p[7] or "Unnamed")
                sc = p[8]

                for (
                    cid,
                    copies_in_deck,
                    in_opening_hand,
                    mull_off,
                    mull_kept,
                    drawn_c,
                    played_c,
                    first_turn,
                    _lane_mask,
                    cp_sum,
                    cp_cnt,
                    cd_sum,
                    cd_cnt,
                    upg_cnt,
                    max_upg_lvl,
                    first_upg_turn,
                    upg_played_c,
                    first_upg_play_turn,
                    cu_sum,
                    cu_cnt,
                ) in cards_by_gp.get(gp_id, ()):
                    st = _card_acc(cid)
                    st["games_in_deck"] += 1
                    st["copies_total"] += int(copies_in_deck or 1)
                    st["deck_wins"] += sc
                    d_acc = st["decks"][deck_label]
                    d_acc[0] += 1
                    d_acc[1] += sc

                    in_oh = int(in_opening_hand or 0) > 0
                    drawn_i = int(drawn_c or 0)
                    played_i = int(played_c or 0)
                    drawn = drawn_i > 0
                    played = played_i > 0

                    st["total_drawn_copies"] += drawn_i
                    st["total_played_copies"] += played_i

                    if in_oh:
                        st["oh_games"] += 1
                        st["oh_wins"] += sc
                        if not exclude_mirrors or cid not in both_oh:
                            st["nm_oh_games"] += 1
                            st["nm_oh_wins"] += sc

                    if int(mull_off or 0) > 0:
                        st["mull_offered"] += 1
                        if int(mull_kept or 0) > 0:
                            st["mull_kept"] += 1
                            st["mull_kept_wins"] += sc
                        else:
                            st["mull_tossed_wins"] += sc

                    if drawn:
                        st["drawn_games"] += 1
                        st["drawn_wins"] += sc
                        if seat == 0:
                            st["p1_games"] += 1
                            st["p1_wins"] += sc
                        elif seat == 1:
                            st["p2_games"] += 1
                            st["p2_wins"] += sc
                        if not exclude_mirrors or cid not in both_drawn:
                            st["nm_drawn_games"] += 1
                            st["nm_drawn_wins"] += sc
                    else:
                        st["gns_games"] += 1
                        st["gns_wins"] += sc
                        if not exclude_mirrors or cid not in both_in_deck:
                            st["nm_gns_games"] += 1
                            st["nm_gns_wins"] += sc

                    if played:
                        st["played_games"] += 1
                        st["played_wins"] += sc
                        if first_turn is not None:
                            st["first_turn_sum"] += int(first_turn)
                            st["first_turn_count"] += 1
                        st["rounds_when_played_sum"] += rounds_v
                        if not exclude_mirrors or cid not in both_played:
                            st["nm_played_games"] += 1
                            st["nm_played_wins"] += sc
                    else:
                        st["not_played_in_deck_games"] += 1
                        st["not_played_in_deck_wins"] += sc
                        if not exclude_mirrors or cid not in both_in_deck:
                            st["nm_not_played_games"] += 1
                            st["nm_not_played_wins"] += sc
                        if drawn:
                            st["drawn_not_played_games"] += 1
                            st["drawn_not_played_wins"] += sc
                            if not exclude_mirrors or cid not in both_drawn:
                                st["nm_dnp_games"] += 1
                                st["nm_dnp_wins"] += sc

                    if use_critic:
                        cp_c_i = int(cp_cnt or 0)
                        if cp_c_i > 0 and cp_sum is not None:
                            st["critic_play_sum"] += float(cp_sum)
                            st["critic_play_cnt"] += cp_c_i
                            game_has_critic = True
                        cd_c_i = int(cd_cnt or 0)
                        if cd_c_i > 0 and cd_sum is not None:
                            st["critic_draw_sum"] += float(cd_sum)
                            st["critic_draw_cnt"] += cd_c_i
                            game_has_critic = True
                        cu_c_i = int(cu_cnt or 0)
                        if cu_c_i > 0 and cu_sum is not None:
                            st["critic_upgrade_sum"] += float(cu_sum)
                            st["critic_upgrade_cnt"] += cu_c_i
                            game_has_critic = True
                            game_has_critic_upgrade = True

                    # Per-card upgrade accumulation
                    upg_cnt_i = int(upg_cnt or 0)
                    max_upg_i = int(max_upg_lvl or 0)
                    upg_played_i = int(upg_played_c or 0)
                    was_upgraded = upg_cnt_i > 0 or max_upg_i > 0 or upg_played_i > 0
                    if was_upgraded:
                        game_has_upgrade = True
                        st["games_upgraded"] += 1
                        st["games_upgraded_wins"] += sc
                        eff_ev_cnt = max(upg_cnt_i, 1)
                        st["total_upgrade_events"] += eff_ev_cnt
                        total_upgrade_events_global += eff_ev_cnt
                        st["total_upgraded_plays"] += upg_played_i
                        eff_max_lvl = max(max_upg_i, 1)
                        st["max_upgrade_level_sum"] += eff_max_lvl
                        if eff_max_lvl > st["max_upgrade_level_seen"]:
                            st["max_upgrade_level_seen"] = eff_max_lvl
                        if first_upg_turn is not None and int(first_upg_turn) > 0:
                            st["upgrade_turns"].append(int(first_upg_turn))
                            if (
                                first_upg_play_turn is not None
                                and int(first_upg_play_turn) >= int(first_upg_turn)
                            ):
                                st["upgrade_lag_sum"] += int(first_upg_play_turn) - int(first_upg_turn)
                                st["upgrade_lag_cnt"] += 1
                        if upg_played_i == 0:
                            st["games_upgraded_not_played"] += 1
                            st["games_upgraded_not_played_wins"] += sc

                    if played:
                        nm_upg_ok = (not exclude_mirrors) or (cid not in both_upgraded_played)
                        nm_base_ok = (not exclude_mirrors) or (cid not in both_played)
                        if upg_played_i > 0:
                            st["games_played_upgraded"] += 1
                            st["games_played_upgraded_wins"] += sc
                            if nm_upg_ok:
                                st["nm_upg_played_games"] += 1
                                st["nm_upg_played_wins"] += sc
                            st["survival_upg_obs"].append((rounds_v, True, sc, nm_upg_ok))
                        else:
                            st["games_played_base_only"] += 1
                            st["games_played_base_only_wins"] += sc
                            if nm_base_ok:
                                st["nm_base_played_games"] += 1
                                st["nm_base_played_wins"] += sc
                            st["survival_upg_obs"].append((rounds_v, False, sc, nm_base_ok))

            if game_has_critic:
                critic_games_count += 1
            if game_has_upgrade:
                upgrade_games_count += 1
            if game_has_critic_upgrade:
                critic_upgrade_games_count += 1

        # Merge streamed play aggregates into per-card stats
        for cid, pa in play_agg.items():
            st = _card_acc(cid)
            st["lanes"] = pa["lanes"]
            st["global_plays"] = pa["global_plays"]
            st["lane_contexts"] = pa["lane_contexts"]
            st["turns"] = pa["turns"]
            st["upgrade_tiers"] = pa["upgrade_tiers"]
            st["all_plays_turn_sum"] = pa["all_plays_turn_sum"]
            st["all_plays_count"] = pa["all_plays_count"]

        all_card_ids = sorted(stats.keys())
        artifacts_by_gp = ds.get("artifacts_by_gp") or {}
        art_id_to_key = ds.get("art_id_to_key") or {}
        art_catalog = ds.get("artifact_catalog") or {}
        all_art_ids = sorted({ga[0] for alist in artifacts_by_gp.values() for ga in alist})

        if started_at is not None:
            self._set_progress(
                project_id,
                active=True,
                stage="computing_ridge",
                label=f"Solving Ridge impact regression ({len(all_card_ids)} cards)…",
                pct=72.0,
                processed=total_games,
                total=total_games,
                total_games=total_games,
                started_at=started_at,
            )
        impact_map, _, _ = self._compute_ridge_impact_joint(
            games, cards_by_gp, all_card_ids, artifacts_by_gp, all_art_ids
        )
        upgradeable_card_ids = [
            cid
            for cid in all_card_ids
            if stats[cid]["games_upgraded"] > 0
            and stats[cid]["games_upgraded"] < stats[cid]["games_in_deck"]
        ]
        upgrade_impact_map = (
            self._compute_ridge_upgrade_impact(
                games, cards_by_gp, all_card_ids, artifacts_by_gp, all_art_ids, upgradeable_card_ids
            )
            if upgradeable_card_ids
            else {}
        )

        card_base_wr = {
            cid: (_safe_div(st["drawn_wins"], st["drawn_games"]) or base_wr)
            for cid, st in stats.items()
        }
        eff_min_pair = (
            flt.min_pair_games
            if flt.min_pair_games is not None
            else max(3, min(15, total_pg // 50))
        )
        if started_at is not None:
            self._set_progress(
                project_id,
                active=True,
                stage="computing_synergies",
                label=f"Computing synergy & counter matrices ({total_games:,} games)…",
                pct=80.0,
                processed=total_games,
                total=total_games,
                total_games=total_games,
                started_at=started_at,
            )
        pair_metrics = self._compute_pair_metrics(
            games, cards_by_gp, card_base_wr, base_wr, eff_min_pair, all_card_ids
        )

        # Compute Card <-> Artifact synergies when artifacts are present
        card_art_syns_map: dict[tuple[int, int], dict[str, Any]] = {}
        if all_art_ids:
            art_wr_acc: dict[int, list[float]] = {}
            art_ur_acc: dict[int, list[float]] = {}
            for g in games:
                for p in g[5]:
                    sc = p[8]
                    for ga in artifacts_by_gp.get(p[0], ()):
                        aid = ga[0]
                        rec = art_wr_acc.get(aid)
                        if rec is None:
                            art_wr_acc[aid] = [1.0, sc, 1.0 if ga[3] else 0.0]
                        else:
                            rec[0] += 1.0
                            rec[1] += sc
                            rec[2] += 1.0 if ga[3] else 0.0
                        if ga[3] and ga[4] is not None and int(ga[4]) > 0:
                            ur = art_ur_acc.get(aid)
                            if ur is None:
                                art_ur_acc[aid] = [float(ga[4]), 1.0]
                            else:
                                ur[0] += float(ga[4])
                                ur[1] += 1.0
            art_base_wr_map = {
                aid: (rec[1] / rec[0]) if rec[0] > 0 else base_wr
                for aid, rec in art_wr_acc.items()
            }
            art_unlock_rate_map = {
                aid: (rec[2] / rec[0]) if rec[0] > 0 else 0.0
                for aid, rec in art_wr_acc.items()
            }
            art_avg_ur_map = {
                aid: (ur[0] / ur[1]) if ur[1] > 0 else None
                for aid, ur in art_ur_acc.items()
            }
            card_art_syns_map = self._compute_card_artifact_synergies(
                games,
                cards_by_gp,
                artifacts_by_gp,
                card_base_wr,
                art_base_wr_map,
                art_unlock_rate_map,
                art_avg_ur_map,
                base_wr,
                eff_min_pair,
            )

        # Build per-card synergy lookup
        card_synergies: dict[int, dict[str, list[dict[str, Any]]]] = {
            cid: {"played": [], "same_lane": [], "deck": [], "counters": [], "artifacts": []}
            for cid in all_card_ids
        }
        for level in ("played", "same_lane", "deck"):
            for (a, b), m in pair_metrics[level].items():
                key_a = id_to_key.get(a, str(a))
                key_b = id_to_key.get(b, str(b))
                card_synergies[a][level].append({"partner": key_b, "partner_id": b, **m})
                card_synergies[b][level].append({"partner": key_a, "partner_id": a, **m})

        for (a, b), m in pair_metrics["counters"].items():
            if a in card_synergies:
                card_synergies[a]["counters"].append(
                    {"opponent": id_to_key.get(b, str(b)), "opponent_id": b, **m}
                )

        for (cid, aid), m in card_art_syns_map.items():
            if cid in card_synergies:
                akey = art_id_to_key.get(aid, str(aid))
                acat = art_catalog.get(aid)
                card_synergies[cid]["artifacts"].append(
                    {
                        "artifact_key": akey,
                        "display_name": acat["display_name"] if acat else akey,
                        "level": acat.get("level") if acat else None,
                        "domain": acat.get("domain") if acat else None,
                        "artifact_id": aid,
                        **m,
                    }
                )

        cards_out: list[dict[str, Any]] = []
        for cid in all_card_ids:
            st = stats[cid]
            ckey = id_to_key.get(cid, str(cid))
            cat = catalog.get(cid)
            if not self._card_matches_catalog_filter(cat, flt):
                continue

            g_deck = st["games_in_deck"]
            if g_deck < flt.min_games and st["drawn_games"] < flt.min_games:
                # Still include if min_games == 0, else skip
                if flt.min_games > 0:
                    continue

            use_nm = bool(flt.exclude_mirrors)
            oh_n = st["nm_oh_games"] if use_nm else st["oh_games"]
            oh_w = st["nm_oh_wins"] if use_nm else st["oh_wins"]
            dr_n = st["nm_drawn_games"] if use_nm else st["drawn_games"]
            dr_w = st["nm_drawn_wins"] if use_nm else st["drawn_wins"]
            gns_n = st["nm_gns_games"] if use_nm else st["gns_games"]
            gns_w = st["nm_gns_wins"] if use_nm else st["gns_wins"]
            pl_n = st["nm_played_games"] if use_nm else st["played_games"]
            pl_w = st["nm_played_wins"] if use_nm else st["played_wins"]
            np_n = st["nm_not_played_games"] if use_nm else st["not_played_in_deck_games"]
            np_w = st["nm_not_played_wins"] if use_nm else st["not_played_in_deck_wins"]
            dnp_n = st["nm_dnp_games"] if use_nm else st["drawn_not_played_games"]
            dnp_w = st["nm_dnp_wins"] if use_nm else st["drawn_not_played_wins"]

            gih_wr = _safe_div(dr_w, dr_n)
            gns_wr = _safe_div(gns_w, gns_n)
            oh_wr = _safe_div(oh_w, oh_n)
            played_wr = _safe_div(pl_w, pl_n)
            not_played_wr = _safe_div(np_w, np_n)
            dnp_wr = _safe_div(dnp_w, dnp_n)

            ci_low, ci_high = _wilson_ci(dr_w, dr_n)
            pl_ci_low, pl_ci_high = _wilson_ci(pl_w, pl_n)

            drawn_wpa_raw = (
                (gih_wr - gns_wr) if (gih_wr is not None and gns_wr is not None) else None
            )
            n_eff_drawn = min(dr_n, gns_n)
            drawn_wpa = (
                (n_eff_drawn / (n_eff_drawn + _WPA_SHRINK_K)) * drawn_wpa_raw
                if drawn_wpa_raw is not None
                else None
            )

            played_lift_raw = (
                (played_wr - not_played_wr)
                if (played_wr is not None and not_played_wr is not None)
                else None
            )
            n_eff_played = min(pl_n, np_n)
            played_lift = (
                (n_eff_played / (n_eff_played + _WPA_SHRINK_K)) * played_lift_raw
                if played_lift_raw is not None
                else None
            )

            play_vs_hold = (
                (played_wr - dnp_wr) if (played_wr is not None and dnp_wr is not None) else None
            )

            critic_play_wpa = _safe_div(st["critic_play_sum"], st["critic_play_cnt"])
            critic_draw_wpa = _safe_div(st["critic_draw_sum"], st["critic_draw_cnt"])

            iso_impact = impact_map.get(cid)
            drawn_presence = st["drawn_games"] / total_pg
            meta_war = (
                iso_impact * drawn_presence * 100.0 if iso_impact is not None else None
            )

            # Synergy summaries
            syn_played = sorted(
                card_synergies[cid]["played"], key=lambda x: x["lift"], reverse=True
            )
            syn_lane = sorted(
                card_synergies[cid]["same_lane"], key=lambda x: x["lift"], reverse=True
            )
            syn_deck = sorted(
                card_synergies[cid]["deck"], key=lambda x: x["lift"], reverse=True
            )
            syn_primary = syn_played if syn_played else syn_deck
            pos_lifts = [s["lift"] for s in syn_primary if s["lift"] > 0]
            top_syn = (
                {
                    "partner": syn_primary[0]["partner"],
                    "lift": syn_primary[0]["lift"],
                    "games": syn_primary[0]["games"],
                }
                if syn_primary and syn_primary[0]["lift"] > 0
                else None
            )
            top_lane_syn = (
                {
                    "partner": syn_lane[0]["partner"],
                    "lift": syn_lane[0]["lift"],
                    "games": syn_lane[0]["games"],
                }
                if syn_lane and syn_lane[0]["lift"] > 0
                else None
            )
            neg_syn_sorted = sorted(syn_primary, key=lambda x: x["lift"])
            worst_anti = (
                {
                    "partner": neg_syn_sorted[0]["partner"],
                    "lift": neg_syn_sorted[0]["lift"],
                    "games": neg_syn_sorted[0]["games"],
                }
                if neg_syn_sorted and neg_syn_sorted[0]["lift"] < 0
                else None
            )
            synergy_reliance = (
                sum(pos_lifts[:3]) / len(pos_lifts[:3]) if pos_lifts else 0.0
            )

            # 4-Lane preference & misplay gap
            lane_total_plays = sum(v[0] for v in st["lanes"].values())
            global_plays_n = st["global_plays"][0]
            lanes_list: list[dict[str, Any]] = []
            entropy = 0.0
            card_pl_wr = _safe_div(st["played_wins"], st["played_games"])
            min_lane_plays = max(3, lane_total_plays // 20)

            for l_idx in range(num_lanes):
                lp, lw, l_wpa_s, l_wpa_c = st["lanes"][l_idx]
                share = (lp / lane_total_plays) if lane_total_plays > 0 else 0.0
                if share > 0:
                    entropy -= share * math.log(share)
                l_wr = _safe_div(lw, lp)
                wr_delta = (
                    (lp / (lp + _LANE_SHRINK_K)) * (l_wr - card_pl_wr)
                    if (l_wr is not None and card_pl_wr is not None)
                    else None
                )
                lanes_list.append(
                    {
                        "lane": l_idx,
                        "label": f"L{l_idx}",
                        "plays": lp,
                        "share": share,
                        "win_rate": l_wr,
                        "critic_wpa": _safe_div(l_wpa_s, l_wpa_c),
                        "wr_delta": wr_delta,
                    }
                )

            concentration = (
                max(0.0, min(1.0, 1.0 - (entropy / math.log(num_lanes))))
                if (lane_total_plays > 0 and num_lanes > 1)
                else 0.0
            )
            favored_lane = (
                max(lanes_list, key=lambda x: x["plays"])["lane"]
                if lane_total_plays > 0
                else None
            )
            eligible_best = [
                x for x in lanes_list if x["plays"] >= min_lane_plays and x["wr_delta"] is not None
            ]
            best_lane_obj = (
                max(eligible_best, key=lambda x: float(x["wr_delta"]))
                if eligible_best
                else None
            )
            fav_lane_obj = (
                next((x for x in lanes_list if x["lane"] == favored_lane), None)
                if favored_lane is not None
                else None
            )
            misplay_gap = (
                float(best_lane_obj["wr_delta"]) - float(fav_lane_obj["wr_delta"])
                if (
                    best_lane_obj is not None
                    and fav_lane_obj is not None
                    and fav_lane_obj["wr_delta"] is not None
                )
                else 0.0
            )
            has_misplay_gap = (
                best_lane_obj is not None
                and favored_lane is not None
                and best_lane_obj["lane"] != favored_lane
                and misplay_gap >= 0.02
            )

            p1_wr_c = _safe_div(st["p1_wins"], st["p1_games"])
            p2_wr_c = _safe_div(st["p2_wins"], st["p2_games"])
            seat_delta = (
                (p1_wr_c - p2_wr_c) if (p1_wr_c is not None and p2_wr_c is not None) else None
            )

            inclusion_rate = g_deck / total_pg
            avg_copies = st["copies_total"] / g_deck if g_deck > 0 else 0.0
            draw_to_play = (
                st["played_games"] / st["drawn_games"] if st["drawn_games"] > 0 else None
            )
            avg_first_turn = _safe_div(st["first_turn_sum"], st["first_turn_count"])
            avg_turn_played = _safe_div(st["all_plays_turn_sum"], st["all_plays_count"])

            cards_out.append(
                {
                    "card_id": cid,
                    "card_key": ckey,
                    "display_name": cat["display_name"] if cat else ckey,
                    "catalog": cat,
                    "games_in_deck": g_deck,
                    "games_drawn": st["drawn_games"],
                    "games_played": st["played_games"],
                    "total_played_copies": st["total_played_copies"],
                    "inclusion_rate": inclusion_rate,
                    "avg_copies": avg_copies,
                    "draw_to_play_rate": draw_to_play,
                    "oh_wr": oh_wr,
                    "gih_wr": gih_wr,
                    "gih_ci_low": ci_low,
                    "gih_ci_high": ci_high,
                    "gns_wr": gns_wr,
                    "played_wr": played_wr,
                    "played_ci_low": pl_ci_low,
                    "played_ci_high": pl_ci_high,
                    "play_vs_hold_delta": play_vs_hold,
                    "drawn_wpa": drawn_wpa,
                    "drawn_wpa_raw": drawn_wpa_raw,
                    "played_lift": played_lift,
                    "played_lift_raw": played_lift_raw,
                    "critic_play_wpa": critic_play_wpa,
                    "critic_play_samples": st["critic_play_cnt"],
                    "critic_draw_wpa": critic_draw_wpa,
                    "critic_draw_samples": st["critic_draw_cnt"],
                    "isolated_impact": iso_impact,
                    "meta_war": meta_war,
                    "synergy_reliance": synergy_reliance,
                    "top_synergy": top_syn,
                    "top_same_lane_synergy": top_lane_syn,
                    "worst_anti_synergy": worst_anti,
                    "lane_preference": {
                        "num_lanes": num_lanes,
                        "lane_plays": lane_total_plays,
                        "global_plays": global_plays_n,
                        "favored_lane": favored_lane,
                        "best_lane": best_lane_obj["lane"] if best_lane_obj else None,
                        "concentration": concentration,
                        "misplay_gap": misplay_gap,
                        "has_misplay_gap": has_misplay_gap,
                        "lanes": lanes_list,
                    },
                    "avg_first_turn": avg_first_turn,
                    "avg_turn_played": avg_turn_played,
                    "p1_wr": p1_wr_c,
                    "p2_wr": p2_wr_c,
                    "seat_delta": seat_delta,
                }
            )

        cards_out.sort(
            key=lambda c: (
                -(c["meta_war"] if c["meta_war"] is not None else -1e9),
                -c["inclusion_rate"],
                c["card_key"],
            )
        )

        # Build global synergy lists
        def _top_pairs(level: str, *, reverse: bool = True, limit: int = 40) -> list[dict[str, Any]]:
            items = []
            for (a, b), m in pair_metrics[level].items():
                items.append(
                    {
                        "card_a": id_to_key.get(a, str(a)),
                        "card_b": id_to_key.get(b, str(b)),
                        **m,
                    }
                )
            items.sort(key=lambda x: x["lift"], reverse=reverse)
            return items[:limit]

        ca_items = [
            {
                "card_key": id_to_key.get(cid, str(cid)),
                "card_a": id_to_key.get(cid, str(cid)),
                "artifact_key": art_id_to_key.get(aid, str(aid)),
                "card_b": art_id_to_key.get(aid, str(aid)),
                "artifact_display_name": (
                    art_catalog[aid]["display_name"]
                    if aid in art_catalog
                    else art_id_to_key.get(aid, str(aid))
                ),
                **m,
            }
            for (cid, aid), m in card_art_syns_map.items()
        ]
        global_synergies = {
            "played": _top_pairs("played", reverse=True),
            "played_anti": _top_pairs("played", reverse=False),
            "same_lane": _top_pairs("same_lane", reverse=True),
            "deck": _top_pairs("deck", reverse=True),
            "card_artifact": sorted(ca_items, key=lambda x: x["lift"], reverse=True)[:40],
            "card_artifact_anti": sorted(ca_items, key=lambda x: x["lift"])[:40],
            "counters": sorted(
                [
                    {
                        "card": id_to_key.get(a, str(a)),
                        "opponent": id_to_key.get(b, str(b)),
                        **m,
                    }
                    for (a, b), m in pair_metrics["counters"].items()
                ],
                key=lambda x: x["lift"],
            )[:40],
        }

        # Build per-card Upgrade Value records (Dual Upgrade WPA, Survival-Adjusted WPA, Tier Scaling, Normal vs Unique Payoff)
        upgrades_out: list[dict[str, Any]] = []
        upgrades_by_id: dict[int, dict[str, Any]] = {}
        total_wasted_num = 0
        total_upgraded_den = 0

        for cid in all_card_ids:
            st = stats[cid]
            cat = catalog.get(cid)
            if not self._card_matches_catalog_filter(cat, flt):
                continue
            g_upg = st["games_upgraded"]
            if g_upg <= 0 and not (cat and (cat.get("upgrade_type") or cat.get("upgraded_text") or cat.get("continual_upgrade"))):
                continue

            ckey = id_to_key.get(cid, str(cid))
            g_deck = st["games_in_deck"]
            g_drawn = st["drawn_games"]
            g_played = st["played_games"]
            g_pl_upg = st["games_played_upgraded"]
            g_pl_base = st["games_played_base_only"]
            g_wasted = st["games_upgraded_not_played"]

            if g_upg > 0:
                total_wasted_num += g_wasted
                total_upgraded_den += g_upg

            use_nm = bool(flt.exclude_mirrors)
            up_n = st["nm_upg_played_games"] if use_nm else g_pl_upg
            up_w = st["nm_upg_played_wins"] if use_nm else st["games_played_upgraded_wins"]
            bp_n = st["nm_base_played_games"] if use_nm else g_pl_base
            bp_w = st["nm_base_played_wins"] if use_nm else st["games_played_base_only_wins"]

            upgraded_played_wr = _safe_div(up_w, up_n)
            base_only_played_wr = _safe_div(bp_w, bp_n)
            upgraded_any_wr = _safe_div(st["games_upgraded_wins"], g_upg)
            wasted_upgrade_wr = _safe_div(st["games_upgraded_not_played_wins"], g_wasted)
            up_ci_low, up_ci_high = _wilson_ci(up_w, up_n)
            bp_ci_low, bp_ci_high = _wilson_ci(bp_w, bp_n)

            upgrade_wpa_raw = (
                (upgraded_played_wr - base_only_played_wr)
                if (upgraded_played_wr is not None and base_only_played_wr is not None)
                else None
            )
            n_eff_upg = min(up_n, bp_n)
            upgrade_wpa = (
                (n_eff_upg / (n_eff_upg + _WPA_SHRINK_K)) * upgrade_wpa_raw
                if upgrade_wpa_raw is not None
                else None
            )

            # Upgrade turn timing & survival-adjusted Upgrade WPA
            ut_sorted = sorted(st["upgrade_turns"])
            avg_upg_turn = (sum(ut_sorted) / len(ut_sorted)) if ut_sorted else None
            median_upg_turn: float | None = None
            if ut_sorted:
                mid = len(ut_sorted) // 2
                median_upg_turn = (
                    float(ut_sorted[mid])
                    if len(ut_sorted) % 2 == 1
                    else 0.5 * (ut_sorted[mid - 1] + ut_sorted[mid])
                )

            surv_up_n = 0
            surv_up_w = 0.0
            surv_bp_n = 0
            surv_bp_w = 0.0
            if median_upg_turn is not None and median_upg_turn > 0 and bp_n > 0 and up_n > 0:
                cutoff = int(math.floor(median_upg_turn))
                for g_rounds, is_up_pl, sc_obs, nm_ok in st["survival_upg_obs"]:
                    if g_rounds < cutoff:
                        continue
                    if use_nm and not nm_ok:
                        continue
                    if is_up_pl:
                        surv_up_n += 1
                        surv_up_w += sc_obs
                    else:
                        surv_bp_n += 1
                        surv_bp_w += sc_obs
            surv_up_wr = _safe_div(surv_up_w, surv_up_n)
            surv_bp_wr = _safe_div(surv_bp_w, surv_bp_n)
            surv_wpa_raw = (
                (surv_up_wr - surv_bp_wr)
                if (surv_up_wr is not None and surv_bp_wr is not None)
                else None
            )
            n_eff_su = min(surv_up_n, surv_bp_n)
            survival_upgrade_wpa = (
                (n_eff_su / (n_eff_su + _WPA_SHRINK_K)) * surv_wpa_raw
                if surv_wpa_raw is not None
                else None
            )

            # Tier-by-tier scaling (0=Base, 1=+1, 2=+2, 3=+3, 4=+4+)
            ut_map = st["upgrade_tiers"]
            tot_tier_plays = sum(v[0] for v in ut_map.values())
            tier_labels = {0: "Base", 1: "+1", 2: "+2", 3: "+3", 4: "+4+"}
            base_tier_arr = ut_map.get(0)
            base_tier_wr = (
                _safe_div(base_tier_arr[6], base_tier_arr[5])
                if (base_tier_arr and base_tier_arr[5] > 0)
                else base_only_played_wr
            )
            base_tier_games = base_tier_arr[5] if base_tier_arr else bp_n
            critic_base_play_wpa = (
                _safe_div(base_tier_arr[2], base_tier_arr[3])
                if (base_tier_arr and base_tier_arr[3] > 0)
                else None
            )

            upg_play_wpa_sum = sum(v[2] for t_k, v in ut_map.items() if t_k >= 1)
            upg_play_wpa_cnt = sum(v[3] for t_k, v in ut_map.items() if t_k >= 1)
            critic_upgraded_play_wpa = _safe_div(upg_play_wpa_sum, upg_play_wpa_cnt)
            critic_play_wpa_delta = (
                (critic_upgraded_play_wpa - critic_base_play_wpa)
                if (critic_upgraded_play_wpa is not None and critic_base_play_wpa is not None)
                else None
            )
            critic_upgrade_event_wpa = _safe_div(st["critic_upgrade_sum"], st["critic_upgrade_cnt"])

            tiers_list: list[dict[str, Any]] = []
            prev_wr: float | None = None
            prev_games = 0
            for t_idx in sorted(ut_map.keys()):
                t_plays, _t_pl_w, t_wpa_s, t_wpa_c, t_turn_s, t_games, t_g_w = ut_map[t_idx]
                if t_plays <= 0 and t_games <= 0:
                    continue
                t_wr = _safe_div(t_g_w, t_games)
                t_ci_l, t_ci_h = _wilson_ci(t_g_w, t_games)
                t_critic = _safe_div(t_wpa_s, t_wpa_c)
                wr_vs_base: float | None = None
                if t_idx > 0 and t_wr is not None and base_tier_wr is not None:
                    ne = min(t_games, base_tier_games)
                    wr_vs_base = (ne / (ne + _WPA_SHRINK_K)) * (t_wr - base_tier_wr)
                marg_wr: float | None = None
                if prev_wr is not None and t_wr is not None:
                    ne_m = min(t_games, prev_games)
                    marg_wr = (ne_m / (ne_m + _WPA_SHRINK_K)) * (t_wr - prev_wr)
                critic_vs_base = (
                    (t_critic - critic_base_play_wpa)
                    if (t_idx > 0 and t_critic is not None and critic_base_play_wpa is not None)
                    else None
                )
                tiers_list.append(
                    {
                        "tier": t_idx,
                        "label": tier_labels.get(t_idx, f"+{t_idx}"),
                        "games": t_games,
                        "plays": t_plays,
                        "play_share": (t_plays / tot_tier_plays) if tot_tier_plays > 0 else 0.0,
                        "win_rate": t_wr,
                        "ci_low": t_ci_l,
                        "ci_high": t_ci_h,
                        "wr_vs_base": wr_vs_base,
                        "marginal_wr_delta": marg_wr,
                        "critic_play_wpa": t_critic,
                        "critic_wpa_vs_base": critic_vs_base,
                        "avg_turn": _safe_div(t_turn_s, t_plays),
                    }
                )
                prev_wr = t_wr
                prev_games = t_games

            # Upgrade sources & timing curve from meta_card_upgrades
            ua = upgrade_agg.get(cid)
            sources_list: list[dict[str, Any]] = []
            upgrade_turn_curve: list[dict[str, Any]] = []
            dominant_type: str | None = cat.get("upgrade_type") if cat else None
            self_share = 0.0
            if ua:
                tot_src = sum(v[0] for v in ua["sources"].values())
                for s_name, (se, sw, sws, swc) in sorted(
                    ua["sources"].items(), key=lambda kv: -kv[1][0]
                ):
                    sources_list.append(
                        {
                            "source": s_name,
                            "events": se,
                            "share": (se / tot_src) if tot_src > 0 else 0.0,
                            "win_rate": _safe_div(sw, se),
                            "critic_upgrade_wpa": _safe_div(sws, swc),
                        }
                    )
                if not dominant_type and ua["types"]:
                    dominant_type = max(ua["types"].items(), key=lambda kv: kv[1][0])[0]
                tot_se = ua["self_events"] + ua["external_events"]
                if tot_se > 0:
                    self_share = ua["self_events"] / tot_se
                tot_ut = sum(v[0] for v in ua["turns"].values())
                for t_num in sorted(ua["turns"].keys()):
                    ue, uw, uws, uwc = ua["turns"][t_num]
                    upgrade_turn_curve.append(
                        {
                            "turn": t_num,
                            "label": "T13+" if t_num >= 13 else f"T{t_num}",
                            "upgrades": ue,
                            "share": (ue / tot_ut) if tot_ut > 0 else 0.0,
                            "win_rate": _safe_div(uw, ue),
                            "critic_upgrade_wpa": _safe_div(uws, uwc),
                        }
                    )

            is_unique = bool(cat.get("is_unique")) if cat else False
            continual = bool(
                (cat and cat.get("continual_upgrade"))
                or st["max_upgrade_level_seen"] >= 2
            )
            is_self_upgrading = bool(
                self_share >= 0.5
                or (dominant_type and dominant_type.lower() == "self")
            )

            upg_impact = upgrade_impact_map.get(cid)
            upg_presence = g_upg / total_pg if total_pg > 0 else 0.0
            upg_war = upg_impact * upg_presence * 100.0 if upg_impact is not None else None

            copies_cashed_in = _safe_div(st["total_upgraded_plays"], g_upg)
            wasted_rate = _safe_div(g_wasted, g_upg)
            upg_to_play_lag = _safe_div(st["upgrade_lag_sum"], st["upgrade_lag_cnt"])

            rec = {
                "card_id": cid,
                "card_key": ckey,
                "display_name": cat["display_name"] if cat else ckey,
                "catalog": cat,
                "is_unique": is_unique,
                "continual_upgrade": continual,
                "upgrade_type": dominant_type,
                "upgrade_requirement": cat.get("upgrade_requirement") if cat else "",
                "upgraded_text": cat.get("upgraded_text") if cat else "",
                "is_self_upgrading": is_self_upgrading,
                "self_upgrade_share": self_share,
                "max_upgrade_level_seen": st["max_upgrade_level_seen"],
                "games_in_deck": g_deck,
                "games_drawn": g_drawn,
                "games_played": g_played,
                "games_upgraded": g_upg,
                "games_played_upgraded": g_pl_upg,
                "games_played_base_only": g_pl_base,
                "games_upgraded_not_played": g_wasted,
                "upgrade_rate": _safe_div(g_upg, g_deck) or 0.0,
                "upgrade_rate_when_drawn": _safe_div(g_upg, g_drawn),
                "upgraded_play_share": _safe_div(st["total_upgraded_plays"], st["total_played_copies"]),
                "avg_upgrades_per_game": _safe_div(st["total_upgrade_events"], g_upg),
                "avg_max_tier": _safe_div(st["max_upgrade_level_sum"], g_upg),
                "copies_cashed_in": copies_cashed_in,
                "wasted_upgrade_rate": wasted_rate,
                "avg_upgrade_turn": avg_upg_turn,
                "median_upgrade_turn": median_upg_turn,
                "upgrade_to_play_lag": upg_to_play_lag,
                "upgraded_played_wr": upgraded_played_wr,
                "upgraded_ci_low": up_ci_low,
                "upgraded_ci_high": up_ci_high,
                "base_only_played_wr": base_only_played_wr,
                "base_ci_low": bp_ci_low,
                "base_ci_high": bp_ci_high,
                "upgraded_any_wr": upgraded_any_wr,
                "wasted_upgrade_wr": wasted_upgrade_wr,
                "upgrade_wpa": upgrade_wpa,
                "upgrade_wpa_raw": upgrade_wpa_raw,
                "survival_upgrade_wpa": survival_upgrade_wpa,
                "survival_upgrade_wpa_raw": surv_wpa_raw,
                "survival_eligible_games": surv_up_n + surv_bp_n,
                "survival_upgraded_games": surv_up_n,
                "survival_base_games": surv_bp_n,
                "critic_base_play_wpa": critic_base_play_wpa,
                "critic_upgraded_play_wpa": critic_upgraded_play_wpa,
                "critic_play_wpa_delta": critic_play_wpa_delta,
                "critic_upgrade_event_wpa": critic_upgrade_event_wpa,
                "critic_upgrade_samples": st["critic_upgrade_cnt"],
                "upgrade_impact": upg_impact,
                "upgrade_war": upg_war,
                "top_source": sources_list[0]["source"] if sources_list else None,
                "tiers": tiers_list,
                "sources": sources_list,
                "upgrade_turn_curve": upgrade_turn_curve,
            }
            upgrades_by_id[cid] = rec
            if g_upg > 0:
                upgrades_out.append(rec)

        upgrades_out.sort(
            key=lambda u: (
                -(u["upgrade_wpa"] if u["upgrade_wpa"] is not None else -1e9),
                -(u["upgrade_impact"] if u["upgrade_impact"] is not None else -1e9),
                -u["games_upgraded"],
                u["card_key"],
            )
        )
        upgrades_kpis = {
            "games": total_games,
            "upgrade_games": upgrade_games_count,
            "cards_with_upgrades": len(upgrades_out),
            "avg_upgrades_per_game": total_upgrade_events_global / total_pg if total_pg > 0 else 0.0,
            "avg_wasted_rate": _safe_div(total_wasted_num, total_upgraded_den),
            "critic_upgrade_coverage_pct": (critic_upgrade_games_count / total_games) * 100.0 if total_games > 0 else 0.0,
            "critic_perspective": selected_persp,
        }

        return {
            "project": flt.project,
            "project_id": project_id,
            "kpis": {
                "games": total_games,
                "player_games": total_pg,
                "cards": len(cards_out),
                "avg_rounds": avg_rounds,
                "p1_win_rate": p1_wr,
                "base_win_rate": base_wr,
                "critic_coverage_pct": (critic_games_count / total_games) * 100.0,
                "critic_perspective": selected_persp,
                "available_perspectives": ds["perspectives"],
            },
            "cards": cards_out,
            "upgrades": upgrades_out,
            "upgrades_kpis": upgrades_kpis,
            "synergies": global_synergies,
            "_internal": {
                "stats": stats,
                "ds": ds,
                "card_synergies": card_synergies,
                "cards_by_id": {c["card_id"]: c for c in cards_out},
                "upgrades_by_id": upgrades_by_id,
            },
        }

    def _build_card_details_map(
        self, full: dict[str, Any], project_id: str | None
    ) -> tuple[dict[str, dict[str, Any]], dict[str, list[dict[str, Any]]]]:
        """Pre-build all card dossiers and daily trends in a single pass from full state."""
        internal = full.get("_internal")
        if not internal:
            return {}, {}
        ds = internal["ds"]
        stats_map = internal["stats"]
        cards_by_id = internal["cards_by_id"]
        upgrades_by_id = internal.get("upgrades_by_id") or {}
        card_synergies_map = internal["card_synergies"]
        id_to_key = ds["id_to_key"]
        all_cids = [cid for cid in stats_map.keys() if cid in cards_by_id]

        # Single pass over all games for ALL cards' daily trends (instead of 1 pass per card click)
        trends_daily = self._compute_trends_from_ds(ds, all_cids, bucket="day")

        details: dict[str, dict[str, Any]] = {}
        for cid in all_cids:
            card_key = id_to_key.get(cid, str(cid))
            card_summary = cards_by_id[cid]
            st = stats_map[cid]
            syns = card_synergies_map[cid]

            mulligan = None
            if st["mull_offered"] > 0:
                tossed = st["mull_offered"] - st["mull_kept"]
                mulligan = {
                    "offered": st["mull_offered"],
                    "kept": st["mull_kept"],
                    "keep_rate": st["mull_kept"] / st["mull_offered"],
                    "kept_wr": _safe_div(st["mull_kept_wins"], st["mull_kept"]),
                    "tossed_wr": _safe_div(st["mull_tossed_wins"], tossed),
                }

            total_ctx_plays = sum(v[0] for v in st["lane_contexts"].values())
            lane_contexts = [
                {
                    "context": ctx_name,
                    "plays": cp,
                    "share": (cp / total_ctx_plays) if total_ctx_plays > 0 else 0.0,
                    "win_rate": _safe_div(cw, cp),
                    "critic_wpa": _safe_div(cws, cwc),
                }
                for ctx_name, (cp, cw, cws, cwc) in sorted(
                    st["lane_contexts"].items(), key=lambda kv: -kv[1][0]
                )
            ]

            total_turn_plays = sum(v[0] for v in st["turns"].values())
            turn_curve = []
            for t_num in sorted(st["turns"].keys()):
                tp, tw, tws, twc = st["turns"][t_num]
                turn_curve.append(
                    {
                        "turn": t_num,
                        "label": "T13+" if t_num >= 13 else f"T{t_num}",
                        "plays": tp,
                        "share": (tp / total_turn_plays) if total_turn_plays > 0 else 0.0,
                        "win_rate": _safe_div(tw, tp),
                        "critic_wpa": _safe_div(tws, twc),
                    }
                )

            top_decks = [
                {
                    "deck_name": dname,
                    "games": dg,
                    "share": (dg / st["games_in_deck"]) if st["games_in_deck"] > 0 else 0.0,
                    "win_rate": _safe_div(dw, dg),
                }
                for dname, (dg, dw) in sorted(st["decks"].items(), key=lambda kv: -kv[1][0])[:10]
            ]

            played_sorted = sorted(syns["played"], key=lambda x: x["lift"], reverse=True)
            lane_sorted = sorted(syns["same_lane"], key=lambda x: x["lift"], reverse=True)
            deck_sorted = sorted(syns["deck"], key=lambda x: x["lift"], reverse=True)
            counters_sorted = sorted(syns["counters"], key=lambda x: x["lift"])

            details[card_key] = {
                "project_id": project_id,
                "kpis": full["kpis"],
                "card": card_summary,
                "funnel": {
                    "in_deck": st["games_in_deck"],
                    "opening_hand": st["oh_games"],
                    "drawn": st["drawn_games"],
                    "played": st["played_games"],
                    "not_seen": st["gns_games"],
                    "drawn_not_played": st["drawn_not_played_games"],
                    "in_deck_wr": _safe_div(st["deck_wins"], st["games_in_deck"]),
                    "oh_wr": card_summary["oh_wr"],
                    "gih_wr": card_summary["gih_wr"],
                    "played_wr": card_summary["played_wr"],
                    "gns_wr": card_summary["gns_wr"],
                    "mulligan": mulligan,
                },
                "seat_split": {
                    "p1_games": st["p1_games"],
                    "p1_wr": card_summary["p1_wr"],
                    "p2_games": st["p2_games"],
                    "p2_wr": card_summary["p2_wr"],
                    "seat_delta": card_summary["seat_delta"],
                },
                "lane_contexts": lane_contexts,
                "turn_curve": turn_curve,
                "avg_rounds_when_played": _safe_div(
                    st["rounds_when_played_sum"], st["played_games"]
                ),
                "synergies": {
                    "played": [s for s in played_sorted if s["lift"] > 0][:10],
                    "same_lane": [s for s in lane_sorted if s["lift"] > 0][:10],
                    "deck": [s for s in deck_sorted if s["lift"] > 0][:10],
                    "anti": [
                        s
                        for s in sorted(syns["played"] or syns["deck"], key=lambda x: x["lift"])
                        if s["lift"] < 0
                    ][:8],
                },
                "counters": {
                    "worst_against": [c for c in counters_sorted if c["lift"] < 0][:8],
                    "best_against": [c for c in reversed(counters_sorted) if c["lift"] > 0][:8],
                },
                "artifact_synergies": sorted(
                    syns.get("artifacts", []),
                    key=lambda x: x["lift"],
                    reverse=True,
                )[:12],
                "upgrades": upgrades_by_id.get(cid),
                "top_decks": top_decks,
                "trend": trends_daily.get(card_key, []),
            }
        return details, trends_daily

    def _get_cards_bundle(
        self, flt: MetaFilter, project_id: str | None, wm: int
    ) -> dict[str, Any]:
        """Compute once and cache all card overview, upgrades, synergy, trend, and dossier payloads for a slice."""
        base_flt = flt.slice_filter()
        ck = base_flt.canonical_key("cards_bundle_v2", project_id)

        def _compute() -> dict[str, Any]:
            full = self._compute_full_state(base_flt)
            details, trends_daily = self._build_card_details_map(full, full["project_id"])
            return {
                "project": full["project"],
                "project_id": full["project_id"],
                "kpis": full["kpis"],
                "cards": full["cards"],
                "upgrades": full.get("upgrades") or [],
                "upgrades_kpis": full.get("upgrades_kpis") or {},
                "synergies": full["synergies"],
                "card_details": details,
                "trends_daily": trends_daily,
            }

        res = self._cached_or_compute(ck, project_id, wm, _compute)
        assert res is not None
        return res

    def get_upgrades_overview(self, flt: MetaFilter) -> dict[str, Any]:
        project_id = self.db.resolve_project_id(flt.project)
        self._remember_project(flt.project, project_id)
        wm = self.db.get_meta_watermark(project_id)
        bundle = self._get_cards_bundle(flt, project_id, wm)

        items = bundle.get("upgrades") or []
        scope = (flt.upgrade_scope or "").strip().lower()
        utype = (flt.upgrade_type or "").strip().lower()
        filtered: list[dict[str, Any]] = []
        for u in items:
            if not self._card_matches_catalog_filter(u.get("catalog"), flt):
                continue
            if flt.min_games > 0 and u["games_upgraded"] < flt.min_games:
                continue
            if utype and str(u.get("upgrade_type") or "").lower() != utype:
                continue
            if scope == "normal" and u.get("is_unique"):
                continue
            if scope == "unique" and not u.get("is_unique"):
                continue
            if scope == "continual" and not u.get("continual_upgrade"):
                continue
            if scope == "self" and not u.get("is_self_upgrading"):
                continue
            filtered.append(u)

        base_kpis = bundle.get("upgrades_kpis") or {}
        kpis = {
            **base_kpis,
            "cards_with_upgrades": len(filtered),
        }
        return {
            "project": flt.project or bundle["project"],
            "project_id": bundle["project_id"],
            "kpis": kpis,
            "upgrades": filtered,
        }

    def get_overview(self, flt: MetaFilter) -> dict[str, Any]:
        project_id = self.db.resolve_project_id(flt.project)
        self._remember_project(flt.project, project_id)
        wm = self.db.get_meta_watermark(project_id)
        bundle = self._get_cards_bundle(flt, project_id, wm)

        cards = bundle["cards"]
        has_post = (
            flt.min_games > 0
            or any(
                v is not None and v != ""
                for v in (flt.faction, flt.card_type, flt.mana_cost_min, flt.mana_cost_max, flt.tag)
            )
        )
        if has_post:
            filtered: list[dict[str, Any]] = []
            for c in cards:
                if not self._card_matches_catalog_filter(c.get("catalog"), flt):
                    continue
                if flt.min_games > 0 and c["games_in_deck"] < flt.min_games and c["games_drawn"] < flt.min_games:
                    continue
                filtered.append(c)
            cards = filtered

        kpis = {**bundle["kpis"], "cards": len(cards)}
        return {
            "project": flt.project or bundle["project"],
            "project_id": bundle["project_id"],
            "kpis": kpis,
            "cards": cards,
        }

    def get_synergies(
        self, flt: MetaFilter, level: str = "played", limit: int = 40
    ) -> dict[str, Any]:
        project_id = self.db.resolve_project_id(flt.project)
        self._remember_project(flt.project, project_id)
        wm = self.db.get_meta_watermark(project_id)
        bundle = self._get_cards_bundle(flt, project_id, wm)
        syn = bundle["synergies"]
        if level == "counters":
            positive = sorted(syn.get("counters", []), key=lambda x: x["lift"], reverse=True)[:limit]
            negative = sorted(syn.get("counters", []), key=lambda x: x["lift"])[:limit]
        elif level == "card_artifact":
            positive = syn.get("card_artifact", [])[:limit]
            negative = syn.get("card_artifact_anti", [])[:limit]
        elif level == "same_lane":
            positive = syn.get("same_lane", [])[:limit]
            negative = sorted(syn.get("same_lane", []), key=lambda x: x["lift"])[:limit]
        elif level == "deck":
            positive = syn.get("deck", [])[:limit]
            negative = sorted(syn.get("deck", []), key=lambda x: x["lift"])[:limit]
        else:
            positive = syn.get("played", [])[:limit]
            negative = syn.get("played_anti", [])[:limit]

        return {
            "project_id": bundle["project_id"],
            "level": level,
            "games": bundle["kpis"]["games"],
            "positive": positive,
            "negative": negative,
        }

    def get_card_detail(self, card_key: str, flt: MetaFilter) -> dict[str, Any] | None:
        project_id = self.db.resolve_project_id(flt.project)
        self._remember_project(flt.project, project_id)
        if not project_id:
            return None
        wm = self.db.get_meta_watermark(project_id)
        bundle = self._get_cards_bundle(flt, project_id, wm)
        return bundle["card_details"].get(card_key)

    def _compute_trends_from_ds(
        self, ds: dict[str, Any], card_ids: list[int], bucket: str = "day"
    ) -> dict[str, list[dict[str, Any]]]:
        games = ds["games"]
        cards_by_gp = ds["cards_by_gp"]
        id_to_key = ds["id_to_key"]
        target_set = set(card_ids)
        if not target_set or not games:
            return {}

        bucket_pg: dict[int, int] = defaultdict(int)
        # (bucket_id, cid) -> [deck_n, drawn_n, drawn_w, gns_n, gns_w, played_n, played_w]
        agg: dict[tuple[int, int], list[float]] = {}

        for g in games:
            db = g[4]
            b_key = (db // 7) * 7 if bucket == "week" else db
            players = g[5]
            bucket_pg[b_key] += len(players)
            for p in players:
                sc = p[8]
                for gc in cards_by_gp.get(p[0], ()):
                    cid = gc[0]
                    if cid not in target_set:
                        continue
                    rec = agg.get((b_key, cid))
                    if rec is None:
                        rec = [0.0] * 7
                        agg[(b_key, cid)] = rec
                    rec[0] += 1.0
                    if gc[5] > 0:
                        rec[1] += 1.0
                        rec[2] += sc
                    else:
                        rec[3] += 1.0
                        rec[4] += sc
                    if gc[6] > 0:
                        rec[5] += 1.0
                        rec[6] += sc

        out: dict[str, list[dict[str, Any]]] = {
            id_to_key[cid]: [] for cid in card_ids if cid in id_to_key
        }
        sorted_buckets = sorted(bucket_pg.keys())
        for b_key in sorted_buckets:
            tot_pg = bucket_pg[b_key]
            ts_ms = b_key * 86_400_000
            for cid in card_ids:
                ckey = id_to_key.get(cid)
                if not ckey:
                    continue
                rec = agg.get((b_key, cid))
                if not rec:
                    continue
                dk_n, dr_n, dr_w, gns_n, gns_w, pl_n, pl_w = rec
                gih_wr = _safe_div(dr_w, int(dr_n))
                gns_wr = _safe_div(gns_w, int(gns_n))
                pl_wr = _safe_div(pl_w, int(pl_n))
                raw_wpa = (gih_wr - gns_wr) if (gih_wr is not None and gns_wr is not None) else None
                n_eff = min(int(dr_n), int(gns_n))
                wpa = (
                    (n_eff / (n_eff + _WPA_SHRINK_K)) * raw_wpa
                    if raw_wpa is not None
                    else None
                )
                out[ckey].append(
                    {
                        "day_bucket": b_key,
                        "ts_ms": ts_ms,
                        "games": int(dk_n),
                        "inclusion_rate": dk_n / tot_pg if tot_pg > 0 else 0.0,
                        "gih_wr": gih_wr,
                        "drawn_wpa": wpa,
                        "played_wr": pl_wr,
                    }
                )
        return out

    def get_trends(
        self,
        flt: MetaFilter,
        *,
        cards: list[str] | None = None,
        limit_cards: int = 8,
        bucket: str = "day",
    ) -> dict[str, Any]:
        project_id = self.db.resolve_project_id(flt.project)
        self._remember_project(flt.project, project_id)
        if not project_id:
            return {"project_id": None, "bucket": bucket, "trends": {}}
        wm = self.db.get_meta_watermark(project_id)

        # Fast path: serve daily trends directly from the shared Cards Bundle with zero DB reads!
        if bucket == "day":
            bundle = self._get_cards_bundle(flt, project_id, wm)
            trends_all = bundle.get("trends_daily") or {}
            requested = [c for c in (cards or []) if c in trends_all]
            if not requested:
                requested = [c["card_key"] for c in bundle["cards"][:limit_cards]]
            return {
                "project_id": project_id,
                "bucket": bucket,
                "trends": {k: trends_all.get(k, []) for k in requested if k in trends_all},
            }

        card_sig = ",".join(cards or [])
        ck = flt.canonical_key("trends", project_id, f"{card_sig}:{limit_cards}:{bucket}")

        def _compute() -> dict[str, Any]:
            requested = [c for c in (cards or []) if c]
            fallback_keys: list[str] | None = None
            if not requested:
                overview = self.get_overview(flt)
                fallback_keys = [c["card_key"] for c in overview["cards"][:limit_cards]]

            with self._compute_sem:
                ds = self._get_cached_dataset(
                    flt,
                    project_id,
                    include_plays=False,
                    include_artifacts=False,
                    include_artifact_triggers=False,
                )
                selected_keys = [c for c in requested if c in ds["key_to_id"]]
                if not selected_keys:
                    if fallback_keys is None:
                        fallback_keys = []
                    selected_keys = [k for k in fallback_keys if k in ds["key_to_id"]]
                if selected_keys:
                    cids = [ds["key_to_id"][k] for k in selected_keys if k in ds["key_to_id"]]
                    trends = self._compute_trends_from_ds(ds, cids, bucket=bucket)
                    return {"project_id": project_id, "bucket": bucket, "trends": trends}

            overview = self.get_overview(flt)
            selected_keys = [c["card_key"] for c in overview["cards"][:limit_cards]]
            cids = [ds["key_to_id"][k] for k in selected_keys if k in ds["key_to_id"]]
            trends = self._compute_trends_from_ds(ds, cids, bucket=bucket)
            return {"project_id": project_id, "bucket": bucket, "trends": trends}

        res = self._cached_or_compute(ck, project_id, wm, _compute)
        assert res is not None
        return res

    def get_patch_diff(
        self,
        base_flt: MetaFilter,
        manifest_a: str,
        manifest_b: str,
    ) -> dict[str, Any]:
        project_id = self.db.resolve_project_id(base_flt.project)
        if not project_id:
            return {"project_id": None, "manifest_a": manifest_a, "manifest_b": manifest_b, "diffs": []}
        wm = self.db.get_meta_watermark(project_id)
        ck = base_flt.canonical_key("patch_diff", project_id, f"{manifest_a}->{manifest_b}")

        def _compute() -> dict[str, Any]:
            flt_a = MetaFilter(**{**asdict(base_flt), "manifest_hash": manifest_a, "min_games": 0})
            flt_b = MetaFilter(**{**asdict(base_flt), "manifest_hash": manifest_b, "min_games": 0})
            ov_a = self.get_overview(flt_a)
            ov_b = self.get_overview(flt_b)

            map_a = {c["card_key"]: c for c in ov_a["cards"]}
            map_b = {c["card_key"]: c for c in ov_b["cards"]}
            cat_a = {v["card_key"]: v for v in self._load_catalog_map(project_id, manifest_a).values()}
            cat_b = {v["card_key"]: v for v in self._load_catalog_map(project_id, manifest_b).values()}

            all_keys = sorted(set(map_a.keys()) | set(map_b.keys()) | set(cat_a.keys()) | set(cat_b.keys()))
            diffs: list[dict[str, Any]] = []

            def _delta(vb: float | None, va: float | None) -> float | None:
                if vb is None or va is None:
                    return None
                return vb - va

            for k in all_keys:
                ca = map_a.get(k)
                cb = map_b.get(k)
                meta_a = cat_a.get(k)
                meta_b = cat_b.get(k)

                catalog_changes: list[dict[str, Any]] = []
                if meta_a and meta_b:
                    for field in (
                        "mana_cost",
                        "attack",
                        "health",
                        "faction",
                        "card_type",
                        "rarity",
                        "text",
                        "is_unique",
                        "continual_upgrade",
                        "upgrade_type",
                        "upgrade_requirement",
                        "upgraded_text",
                    ):
                        if meta_a.get(field) != meta_b.get(field):
                            catalog_changes.append(
                                {"field": field, "old": meta_a.get(field), "new": meta_b.get(field)}
                            )

                inc_a = ca["inclusion_rate"] if ca else 0.0
                inc_b = cb["inclusion_rate"] if cb else 0.0
                diffs.append(
                    {
                        "card_key": k,
                        "display_name": (cb or ca or {}).get("display_name")
                        or (meta_b or meta_a or {}).get("display_name")
                        or k,
                        "catalog_changes": catalog_changes,
                        "games_a": ca["games_in_deck"] if ca else 0,
                        "games_b": cb["games_in_deck"] if cb else 0,
                        "inclusion_a": inc_a,
                        "inclusion_b": inc_b,
                        "delta_inclusion": inc_b - inc_a,
                        "gih_wr_a": ca["gih_wr"] if ca else None,
                        "gih_wr_b": cb["gih_wr"] if cb else None,
                        "delta_gih_wr": _delta(cb["gih_wr"] if cb else None, ca["gih_wr"] if ca else None),
                        "drawn_wpa_a": ca["drawn_wpa"] if ca else None,
                        "drawn_wpa_b": cb["drawn_wpa"] if cb else None,
                        "delta_drawn_wpa": _delta(cb["drawn_wpa"] if cb else None, ca["drawn_wpa"] if ca else None),
                        "impact_a": ca["isolated_impact"] if ca else None,
                        "impact_b": cb["isolated_impact"] if cb else None,
                        "delta_impact": _delta(cb["isolated_impact"] if cb else None, ca["isolated_impact"] if ca else None),
                        "meta_war_a": ca["meta_war"] if ca else None,
                        "meta_war_b": cb["meta_war"] if cb else None,
                        "delta_meta_war": _delta(cb["meta_war"] if cb else None, ca["meta_war"] if ca else None),
                    }
                )

            diffs.sort(
                key=lambda d: (
                    -(abs(d["delta_drawn_wpa"]) if d["delta_drawn_wpa"] is not None else 0.0),
                    -abs(d["delta_inclusion"]),
                )
            )
            return {
                "project_id": project_id,
                "manifest_a": manifest_a,
                "manifest_b": manifest_b,
                "games_a": ov_a["kpis"]["games"],
                "games_b": ov_b["kpis"]["games"],
                "diffs": diffs,
            }

        res = self._cached_or_compute(ck, project_id, wm, _compute)
        assert res is not None
        return res

    # ------------------------------------------------------------------
    # Artifact & Loadout Meta Analytics
    # ------------------------------------------------------------------

    def _compute_artifacts_full_state(
        self, flt: MetaFilter, *, include_triggers: bool = False
    ) -> dict[str, Any]:
        project_id = self.db.resolve_project_id(flt.project)
        empty = {
            "project": flt.project,
            "project_id": project_id,
            "kpis": {
                "games": 0,
                "player_games": 0,
                "artifacts": 0,
                "loadouts": 0,
                "avg_rounds": 0.0,
                "avg_unlocked_per_game": 0.0,
                "l2_unlock_rate": None,
                "l3_unlock_rate": None,
                "p1_win_rate": None,
                "base_win_rate": 0.5,
                "critic_coverage_pct": 0.0,
                "critic_perspective": flt.critic_perspective,
                "available_perspectives": [],
            },
            "artifacts": [],
            "loadouts": [],
            "loadout_matchups": [],
            "synergies": {
                "card_artifact": [],
                "card_artifact_anti": [],
                "artifact_pair": [],
                "artifact_pair_anti": [],
                "artifact_counters": [],
            },
            "_internal": None,
        }
        if not project_id:
            return empty
        self._remember_project(flt.project, project_id)
        with self._compute_sem:
            started_at = self._set_progress(
                project_id,
                active=True,
                stage="loading_games",
                label="Starting artifact meta analysis…",
                pct=1.0,
            )
            self._progress_tls.started_at = started_at
            try:
                return self._compute_artifacts_full_state_impl(
                    flt, project_id, include_triggers=include_triggers
                )
            finally:
                self._progress_tls.started_at = None
                self._set_progress(project_id, active=False)

    def _compute_artifacts_full_state_impl(
        self, flt: MetaFilter, project_id: str, *, include_triggers: bool = False
    ) -> dict[str, Any]:
        started_at: float | None = getattr(self._progress_tls, "started_at", None)
        ds = self._get_cached_dataset(
            flt,
            project_id,
            include_plays=True,
            include_artifacts=True,
            include_artifact_triggers=True,
            progress_started_at=started_at,
        )
        games = ds["games"]
        cards_by_gp = ds["cards_by_gp"]
        artifacts_by_gp = ds["artifacts_by_gp"]
        art_trigger_agg = ds["art_trigger_agg"]
        id_to_key = ds["id_to_key"]
        card_catalog = ds["catalog"]
        art_id_to_key = ds["art_id_to_key"]
        art_catalog = ds["artifact_catalog"]
        selected_persp = ds["selected_perspective"]

        art_games = [
            g for g in games if any(artifacts_by_gp.get(p[0]) for p in g[5])
        ]
        total_games = len(art_games)
        art_pg_list = [
            p for g in art_games for p in g[5] if artifacts_by_gp.get(p[0])
        ]
        total_pg = len(art_pg_list)
        if started_at is not None and total_games > 0:
            self._set_progress(
                project_id,
                active=True,
                stage="aggregating_artifacts",
                label=f"Aggregating artifacts & loadouts across {total_games:,} games…",
                pct=68.0,
                processed=total_games,
                total=total_games,
                total_games=total_games,
                started_at=started_at,
            )

        if total_games == 0 or total_pg == 0:
            return {
                "project": flt.project,
                "project_id": project_id,
                "kpis": {
                    "games": 0,
                    "player_games": 0,
                    "artifacts": 0,
                    "loadouts": 0,
                    "avg_rounds": 0.0,
                    "avg_unlocked_per_game": 0.0,
                    "l2_unlock_rate": None,
                    "l3_unlock_rate": None,
                    "p1_win_rate": None,
                    "base_win_rate": 0.5,
                    "critic_coverage_pct": 0.0,
                    "critic_perspective": selected_persp,
                    "available_perspectives": ds["perspectives"],
                },
                "artifacts": [],
                "loadouts": [],
                "loadout_matchups": [],
                "synergies": {
                    "card_artifact": [],
                    "card_artifact_anti": [],
                    "artifact_pair": [],
                    "artifact_pair_anti": [],
                    "artifact_counters": [],
                },
                "_internal": None,
            }

        p1_scores = [
            g[5][0][8]
            for g in art_games
            if g[5] and g[5][0][1] == 0 and artifacts_by_gp.get(g[5][0][0])
        ]
        p1_wr = _safe_div(sum(p1_scores), len(p1_scores))
        avg_rounds = sum(g[2] for g in art_games) / total_games
        base_wr = sum(p[8] for p in art_pg_list) / total_pg

        # Per-artifact accumulators
        stats: dict[int, dict[str, Any]] = {}

        def _art_acc(aid: int, level_obs: int) -> dict[str, Any]:
            st = stats.get(aid)
            if st is None:
                st = {
                    "level_obs": level_obs,
                    "equipped_games": 0,
                    "equipped_wins": 0.0,
                    "unlocked_games": 0,
                    "unlocked_wins": 0.0,
                    "locked_games": 0,
                    "locked_wins": 0.0,
                    # Mirror-excluded accumulators
                    "nm_eq_games": 0,
                    "nm_eq_wins": 0.0,
                    "nm_un_games": 0,
                    "nm_un_wins": 0.0,
                    "nm_lk_games": 0,
                    "nm_lk_wins": 0.0,
                    # Unlock timing & survival samples: (game_rounds, unlocked_bool, score, nm_ok)
                    "unlock_rounds": [],
                    "survival_obs": [],
                    # Unlock round curve: round_bucket -> [unlocks, wins, wpa_sum, wpa_cnt]
                    "unlock_curve": defaultdict(lambda: [0, 0.0, 0.0, 0]),
                    # Failed unlock progress diagnostics
                    "locked_progress_sum": 0,
                    "locked_progress_cnt": 0,
                    "locked_progress_pct_sum": 0.0,
                    "locked_progress_pct_cnt": 0,
                    "near_miss_games": 0,
                    # Prerequisite bottleneck (e.g. L3 requiring L2)
                    "prereq_met_games": 0,
                    "prereq_met_unlocked": 0,
                    "prereq_blocked_games": 0,
                    "rounds_after_prereq_sum": 0,
                    "rounds_after_prereq_cnt": 0,
                    # Triggers
                    "triggers_all_sum": 0,
                    "triggers_unlocked_sum": 0,
                    "triggered_games": 0,
                    "triggered_wins": 0.0,
                    "untriggered_games": 0,
                    "untriggered_wins": 0.0,
                    # Critic WPA
                    "critic_unlock_sum": 0.0,
                    "critic_unlock_cnt": 0,
                    "critic_trig_sum": 0.0,
                    "critic_trig_cnt": 0,
                    "critic_trig_games": 0,
                    # Seat split
                    "p1_games": 0,
                    "p1_wins": 0.0,
                    "p1_unlocked": 0,
                    "p2_games": 0,
                    "p2_wins": 0.0,
                    "p2_unlocked": 0,
                    # Decks
                    "decks": defaultdict(lambda: [0, 0.0, 0]),
                }
                stats[aid] = st
            return st

        # Loadout accumulators
        loadout_stats: dict[str, dict[str, Any]] = {}
        loadout_matchup_acc: dict[tuple[str, str], list[float]] = {}

        critic_games_count = 0
        total_unlocked_sum = 0
        global_l2_eq = 0
        global_l2_un = 0
        global_l3_eq = 0
        global_l3_un = 0

        exclude_mirrors = flt.exclude_mirrors
        empty_set: set[int] = set()

        for g in art_games:
            rounds_v = g[2]
            persp = g[3]
            use_critic = (
                selected_persp is None
                or persp is None
                or str(persp) == selected_persp
            )
            game_has_critic = False
            players = g[5]

            if exclude_mirrors and len(players) == 2:
                a0_map = {ga[0]: ga for ga in artifacts_by_gp.get(players[0][0], ())}
                a1_list = artifacts_by_gp.get(players[1][0], ())
                both_eq: set[int] = set()
                both_un: set[int] = set()
                for ga1 in a1_list:
                    aid = ga1[0]
                    ga0 = a0_map.get(aid)
                    if ga0 is not None:
                        both_eq.add(aid)
                        if ga0[3] and ga1[3]:
                            both_un.add(aid)
            else:
                both_eq = empty_set
                both_un = empty_set

            player_loadout_keys: list[tuple[str, float]] = []

            for p in players:
                gp_id = p[0]
                seat = p[1]
                deck_label = str(p[6] or p[7] or "Unnamed")
                sc = p[8]
                alist = artifacts_by_gp.get(gp_id)
                if not alist:
                    continue

                # Determine unlocked levels & unlock rounds within this player-game for prerequisite tracking
                unlocked_levels: set[int] = set()
                level_unlock_round: dict[int, int] = {}
                sorted_arts = sorted(
                    alist,
                    key=lambda ga: (
                        int(art_catalog.get(ga[0], {}).get("level") or ga[2] or 1),
                        int(ga[1]),
                        art_id_to_key.get(ga[0], str(ga[0])),
                    ),
                )
                for ga in sorted_arts:
                    aid = ga[0]
                    cat = art_catalog.get(aid)
                    eff_lvl = int(cat["level"]) if (cat and cat.get("level") is not None) else int(ga[2] or 1)
                    if ga[3]:
                        unlocked_levels.add(eff_lvl)
                        if ga[4] is not None and int(ga[4]) > 0:
                            level_unlock_round[eff_lvl] = int(ga[4])

                pg_unlocked_cnt = 0
                pg_l2_eq = 0
                pg_l2_un = 0
                pg_l3_eq = 0
                pg_l3_un = 0
                pg_l2_ur: int | None = None
                pg_l3_ur: int | None = None

                for ga in sorted_arts:
                    (
                        aid,
                        _slot,
                        lvl_raw,
                        un_flag,
                        u_round,
                        u_turn,
                        final_prog,
                        u_target,
                        trig_cnt,
                        u_wp_b,
                        u_wp_a,
                        trig_wpa_s,
                        trig_wpa_c,
                    ) = ga
                    cat = art_catalog.get(aid)
                    eff_lvl = int(cat["level"]) if (cat and cat.get("level") is not None) else int(lvl_raw or 1)
                    st = _art_acc(aid, eff_lvl)

                    is_un = bool(un_flag)
                    st["equipped_games"] += 1
                    st["equipped_wins"] += sc
                    if not exclude_mirrors or aid not in both_eq:
                        st["nm_eq_games"] += 1
                        st["nm_eq_wins"] += sc

                    d_rec = st["decks"][deck_label]
                    d_rec[0] += 1
                    d_rec[1] += sc
                    if is_un:
                        d_rec[2] += 1

                    if seat == 0:
                        st["p1_games"] += 1
                        st["p1_wins"] += sc
                        if is_un:
                            st["p1_unlocked"] += 1
                    elif seat == 1:
                        st["p2_games"] += 1
                        st["p2_wins"] += sc
                        if is_un:
                            st["p2_unlocked"] += 1

                    if eff_lvl == 2:
                        global_l2_eq += 1
                        pg_l2_eq += 1
                        if is_un:
                            global_l2_un += 1
                            pg_l2_un += 1
                            if u_round is not None and int(u_round) > 0:
                                pg_l2_ur = int(u_round)
                    elif eff_lvl == 3:
                        global_l3_eq += 1
                        pg_l3_eq += 1
                        if is_un:
                            global_l3_un += 1
                            pg_l3_un += 1
                            if u_round is not None and int(u_round) > 0:
                                pg_l3_ur = int(u_round)

                    u_wpa_val: float | None = None
                    if use_critic and u_wp_b is not None and u_wp_a is not None:
                        u_wpa_val = float(u_wp_a) - float(u_wp_b)
                        st["critic_unlock_sum"] += u_wpa_val
                        st["critic_unlock_cnt"] += 1
                        game_has_critic = True

                    nm_un_ok = (not exclude_mirrors) or (aid not in both_un)
                    nm_eq_ok = (not exclude_mirrors) or (aid not in both_eq)
                    st["survival_obs"].append(
                        (rounds_v, is_un, sc, nm_un_ok if is_un else nm_eq_ok)
                    )

                    # Prerequisite tracking for L2/L3
                    prereqs = (
                        cat.get("prerequisites")
                        if (cat and cat.get("prerequisites"))
                        else ([1, 2] if eff_lvl == 3 else ([1] if eff_lvl == 2 else []))
                    )
                    non_trivial_prereqs = [pl for pl in prereqs if pl > 1]
                    if non_trivial_prereqs:
                        prereq_ok = all(pl in unlocked_levels for pl in non_trivial_prereqs)
                        if prereq_ok:
                            st["prereq_met_games"] += 1
                            if is_un:
                                st["prereq_met_unlocked"] += 1
                                req_lvl = max(non_trivial_prereqs)
                                req_ur = level_unlock_round.get(req_lvl)
                                if (
                                    req_ur is not None
                                    and u_round is not None
                                    and int(u_round) >= req_ur
                                ):
                                    st["rounds_after_prereq_sum"] += int(u_round) - req_ur
                                    st["rounds_after_prereq_cnt"] += 1
                        elif not is_un:
                            st["prereq_blocked_games"] += 1

                    if is_un:
                        pg_unlocked_cnt += 1
                        st["unlocked_games"] += 1
                        st["unlocked_wins"] += sc
                        if nm_un_ok:
                            st["nm_un_games"] += 1
                            st["nm_un_wins"] += sc
                        eff_ur = u_round if (u_round is not None and int(u_round) > 0) else (
                            u_turn if (u_turn is not None and int(u_turn) > 0) else None
                        )
                        if eff_ur is not None:
                            st["unlock_rounds"].append(int(eff_ur))
                            rb_k = min(13, max(1, int(eff_ur)))
                            rb = st["unlock_curve"][rb_k]
                            rb[0] += 1
                            rb[1] += sc
                            if u_wpa_val is not None:
                                rb[2] += u_wpa_val
                                rb[3] += 1
                    else:
                        st["locked_games"] += 1
                        st["locked_wins"] += sc
                        if nm_eq_ok:
                            st["nm_lk_games"] += 1
                            st["nm_lk_wins"] += sc
                        eff_target = int(u_target or 0)
                        if eff_target <= 0 and cat and cat.get("unlock_amount"):
                            eff_target = int(cat["unlock_amount"])
                        prog_i = max(0, int(final_prog or 0))
                        st["locked_progress_sum"] += prog_i
                        st["locked_progress_cnt"] += 1
                        if eff_target > 0:
                            ratio = min(1.0, prog_i / eff_target)
                            st["locked_progress_pct_sum"] += ratio
                            st["locked_progress_pct_cnt"] += 1
                            if ratio >= 0.5:
                                st["near_miss_games"] += 1

                    tc_i = max(0, int(trig_cnt or 0))
                    st["triggers_all_sum"] += tc_i
                    if is_un:
                        st["triggers_unlocked_sum"] += tc_i
                    if tc_i > 0:
                        st["triggered_games"] += 1
                        st["triggered_wins"] += sc
                    else:
                        st["untriggered_games"] += 1
                        st["untriggered_wins"] += sc

                    if use_critic and trig_wpa_c and int(trig_wpa_c) > 0 and trig_wpa_s is not None:
                        st["critic_trig_sum"] += float(trig_wpa_s)
                        st["critic_trig_cnt"] += int(trig_wpa_c)
                        st["critic_trig_games"] += 1
                        game_has_critic = True

                total_unlocked_sum += pg_unlocked_cnt

                # Loadout signature
                l_keys = [art_id_to_key.get(ga[0], str(ga[0])) for ga in sorted_arts]
                l_key = "|".join(l_keys)
                l_st = loadout_stats.get(l_key)
                if l_st is None:
                    l_items = []
                    for ga in sorted_arts:
                        aid = ga[0]
                        ak = art_id_to_key.get(aid, str(aid))
                        cat = art_catalog.get(aid)
                        l_items.append(
                            {
                                "artifact_key": ak,
                                "display_name": cat["display_name"] if cat else ak,
                                "level": int(cat["level"]) if (cat and cat.get("level") is not None) else int(ga[2] or 1),
                                "domain": cat.get("domain") if cat else None,
                            }
                        )
                    l_st = {
                        "loadout_key": l_key,
                        "artifacts": l_items,
                        "games": 0,
                        "wins": 0.0,
                        "unlocked_sum": 0,
                        "l2_eq": 0,
                        "l2_un": 0,
                        "l3_eq": 0,
                        "l3_un": 0,
                        "l3_given_l2_eq": 0,
                        "l3_given_l2_un": 0,
                        "l2_ur_sum": 0,
                        "l2_ur_cnt": 0,
                        "l3_ur_sum": 0,
                        "l3_ur_cnt": 0,
                        "p1_games": 0,
                        "p1_wins": 0.0,
                        "p2_games": 0,
                        "p2_wins": 0.0,
                        "decks": defaultdict(lambda: [0, 0.0]),
                    }
                    loadout_stats[l_key] = l_st
                l_st["games"] += 1
                l_st["wins"] += sc
                l_st["unlocked_sum"] += pg_unlocked_cnt
                l_st["l2_eq"] += pg_l2_eq
                l_st["l2_un"] += pg_l2_un
                l_st["l3_eq"] += pg_l3_eq
                l_st["l3_un"] += pg_l3_un
                if pg_l2_un > 0 and pg_l3_eq > 0:
                    l_st["l3_given_l2_eq"] += pg_l3_eq
                    l_st["l3_given_l2_un"] += pg_l3_un
                if pg_l2_ur is not None:
                    l_st["l2_ur_sum"] += pg_l2_ur
                    l_st["l2_ur_cnt"] += 1
                if pg_l3_ur is not None:
                    l_st["l3_ur_sum"] += pg_l3_ur
                    l_st["l3_ur_cnt"] += 1
                if seat == 0:
                    l_st["p1_games"] += 1
                    l_st["p1_wins"] += sc
                elif seat == 1:
                    l_st["p2_games"] += 1
                    l_st["p2_wins"] += sc
                ld_rec = l_st["decks"][deck_label]
                ld_rec[0] += 1
                ld_rec[1] += sc
                player_loadout_keys.append((l_key, sc))

            if len(players) == 2 and len(player_loadout_keys) == 2:
                la, sa = player_loadout_keys[0]
                lb, sb = player_loadout_keys[1]
                for pair_k, score_v in (((la, lb), sa), ((lb, la), sb)):
                    m_rec = loadout_matchup_acc.get(pair_k)
                    if m_rec is None:
                        loadout_matchup_acc[pair_k] = [1.0, score_v]
                    else:
                        m_rec[0] += 1.0
                        m_rec[1] += score_v

            if game_has_critic:
                critic_games_count += 1

        all_art_ids = sorted(stats.keys())
        unlockable_art_ids = [
            aid
            for aid in all_art_ids
            if stats[aid]["unlocked_games"] > 0 and stats[aid]["locked_games"] > 0
        ]
        all_card_ids = sorted(
            {
                gc[0]
                for g in art_games
                for p in g[5]
                for gc in cards_by_gp.get(p[0], ())
                if gc[5] > 0
            }
        )

        _, art_equip_impact, art_unlock_impact = self._compute_ridge_impact_joint(
            art_games,
            cards_by_gp,
            all_card_ids,
            artifacts_by_gp,
            all_art_ids,
            unlockable_art_ids,
        )

        # Base WRs for synergy calculations
        card_wr_acc: dict[int, list[float]] = {}
        for g in art_games:
            for p in g[5]:
                sc = p[8]
                for gc in cards_by_gp.get(p[0], ()):
                    if gc[5] > 0:
                        rec = card_wr_acc.get(gc[0])
                        if rec is None:
                            card_wr_acc[gc[0]] = [1.0, sc]
                        else:
                            rec[0] += 1.0
                            rec[1] += sc
        card_base_wr = {
            cid: (rec[1] / rec[0]) if rec[0] > 0 else base_wr
            for cid, rec in card_wr_acc.items()
        }
        art_base_wr = {
            aid: (_safe_div(st["equipped_wins"], st["equipped_games"]) or base_wr)
            for aid, st in stats.items()
        }
        art_unlock_rate_map = {
            aid: (_safe_div(st["unlocked_games"], st["equipped_games"]) or 0.0)
            for aid, st in stats.items()
        }
        art_avg_ur_map = {
            aid: (
                sum(st["unlock_rounds"]) / len(st["unlock_rounds"])
                if st["unlock_rounds"]
                else None
            )
            for aid, st in stats.items()
        }

        eff_min_pair = (
            flt.min_pair_games
            if flt.min_pair_games is not None
            else max(3, min(15, total_pg // 50))
        )

        card_art_syns = self._compute_card_artifact_synergies(
            art_games,
            cards_by_gp,
            artifacts_by_gp,
            card_base_wr,
            art_base_wr,
            art_unlock_rate_map,
            art_avg_ur_map,
            base_wr,
            eff_min_pair,
        )
        art_pair_metrics = self._compute_artifact_pair_metrics(
            art_games, artifacts_by_gp, art_base_wr, base_wr, eff_min_pair
        )

        # Per-artifact synergy lookup
        art_synergies: dict[int, dict[str, list[dict[str, Any]]]] = {
            aid: {"cards": [], "artifacts": [], "counters": []}
            for aid in all_art_ids
        }
        for (cid, aid), m in card_art_syns.items():
            if aid in art_synergies:
                ckey = id_to_key.get(cid, str(cid))
                ccat = card_catalog.get(cid)
                art_synergies[aid]["cards"].append(
                    {
                        "card_key": ckey,
                        "display_name": ccat["display_name"] if ccat else ckey,
                        "card_id": cid,
                        **m,
                    }
                )
        for (a, b), m in art_pair_metrics["pairs"].items():
            ka = art_id_to_key.get(a, str(a))
            kb = art_id_to_key.get(b, str(b))
            ca = art_catalog.get(a)
            cb = art_catalog.get(b)
            if a in art_synergies:
                art_synergies[a]["artifacts"].append(
                    {
                        "partner": kb,
                        "display_name": cb["display_name"] if cb else kb,
                        "partner_id": b,
                        **m,
                    }
                )
            if b in art_synergies:
                art_synergies[b]["artifacts"].append(
                    {
                        "partner": ka,
                        "display_name": ca["display_name"] if ca else ka,
                        "partner_id": a,
                        **m,
                    }
                )
        for (a, b), m in art_pair_metrics["counters"].items():
            if a in art_synergies:
                kb = art_id_to_key.get(b, str(b))
                cb = art_catalog.get(b)
                art_synergies[a]["counters"].append(
                    {
                        "opponent": kb,
                        "display_name": cb["display_name"] if cb else kb,
                        "opponent_id": b,
                        **m,
                    }
                )

        artifacts_out: list[dict[str, Any]] = []
        for aid in all_art_ids:
            st = stats[aid]
            akey = art_id_to_key.get(aid, str(aid))
            cat = art_catalog.get(aid)
            eff_lvl = int(cat["level"]) if (cat and cat.get("level") is not None) else int(st["level_obs"])
            if not self._artifact_matches_catalog_filter(cat, eff_lvl, flt):
                continue

            g_eq = st["equipped_games"]
            if g_eq < flt.min_games and flt.min_games > 0:
                continue

            use_nm = bool(flt.exclude_mirrors)
            eq_n = st["nm_eq_games"] if use_nm else st["equipped_games"]
            eq_w = st["nm_eq_wins"] if use_nm else st["equipped_wins"]
            un_n = st["nm_un_games"] if use_nm else st["unlocked_games"]
            un_w = st["nm_un_wins"] if use_nm else st["unlocked_wins"]
            lk_n = st["nm_lk_games"] if use_nm else st["locked_games"]
            lk_w = st["nm_lk_wins"] if use_nm else st["locked_wins"]

            equipped_wr = _safe_div(eq_w, eq_n)
            unlocked_wr = _safe_div(un_w, un_n)
            locked_wr = _safe_div(lk_w, lk_n)
            eq_ci_low, eq_ci_high = _wilson_ci(eq_w, eq_n)
            un_ci_low, un_ci_high = _wilson_ci(un_w, un_n)

            unlock_rate = _safe_div(st["unlocked_games"], g_eq) or 0.0

            # Empirical Unlock WPA (L2/L3)
            unlock_wpa_raw = (
                (unlocked_wr - locked_wr)
                if (unlocked_wr is not None and locked_wr is not None)
                else None
            )
            n_eff_un = min(un_n, lk_n)
            unlock_wpa = (
                (n_eff_un / (n_eff_un + _WPA_SHRINK_K)) * unlock_wpa_raw
                if unlock_wpa_raw is not None
                else None
            )

            # Unlock round stats
            ur_sorted = sorted(st["unlock_rounds"])
            avg_unlock_round = (sum(ur_sorted) / len(ur_sorted)) if ur_sorted else None
            median_unlock_round: float | None = None
            if ur_sorted:
                mid = len(ur_sorted) // 2
                median_unlock_round = (
                    float(ur_sorted[mid])
                    if len(ur_sorted) % 2 == 1
                    else 0.5 * (ur_sorted[mid - 1] + ur_sorted[mid])
                )

            # Survival-Adjusted Unlock WPA: compare only games reaching >= median_unlock_round
            surv_un_n = 0
            surv_un_w = 0.0
            surv_lk_n = 0
            surv_lk_w = 0.0
            if median_unlock_round is not None and median_unlock_round > 0 and lk_n > 0:
                cutoff = int(math.floor(median_unlock_round))
                for g_rounds, is_un_obs, sc_obs, nm_ok in st["survival_obs"]:
                    if g_rounds < cutoff:
                        continue
                    if use_nm and not nm_ok:
                        continue
                    if is_un_obs:
                        surv_un_n += 1
                        surv_un_w += sc_obs
                    else:
                        surv_lk_n += 1
                        surv_lk_w += sc_obs
            surv_un_wr = _safe_div(surv_un_w, surv_un_n)
            surv_lk_wr = _safe_div(surv_lk_w, surv_lk_n)
            surv_wpa_raw = (
                (surv_un_wr - surv_lk_wr)
                if (surv_un_wr is not None and surv_lk_wr is not None)
                else None
            )
            n_eff_surv = min(surv_un_n, surv_lk_n)
            survival_unlock_wpa = (
                (n_eff_surv / (n_eff_surv + _WPA_SHRINK_K)) * surv_wpa_raw
                if surv_wpa_raw is not None
                else None
            )

            # Critic WPA
            critic_unlock_wpa = _safe_div(st["critic_unlock_sum"], st["critic_unlock_cnt"])
            critic_trigger_wpa = _safe_div(st["critic_trig_sum"], st["critic_trig_cnt"])
            critic_trigger_wpa_per_game = _safe_div(st["critic_trig_sum"], st["critic_trig_games"])

            # Ridge Impacts & Meta WAR
            pick_rate = g_eq / total_pg
            iso_impact = art_equip_impact.get(aid)
            un_impact = art_unlock_impact.get(aid)
            meta_war = iso_impact * pick_rate * 100.0 if iso_impact is not None else None

            # Trigger metrics
            avg_triggers_all = st["triggers_all_sum"] / g_eq if g_eq > 0 else 0.0
            avg_triggers_unlocked = _safe_div(st["triggers_unlocked_sum"], st["unlocked_games"])
            trigger_rate = st["triggered_games"] / g_eq if g_eq > 0 else 0.0
            triggered_wr = _safe_div(st["triggered_wins"], st["triggered_games"])
            untriggered_wr = _safe_div(st["untriggered_wins"], st["untriggered_games"])
            trig_lift_raw = (
                (triggered_wr - untriggered_wr)
                if (triggered_wr is not None and untriggered_wr is not None)
                else None
            )
            n_eff_tr = min(st["triggered_games"], st["untriggered_games"])
            trigger_lift = (
                (n_eff_tr / (n_eff_tr + _WPA_SHRINK_K)) * trig_lift_raw
                if trig_lift_raw is not None
                else None
            )

            # Failed unlock progress & prerequisite bottleneck
            avg_prog_locked = _safe_div(st["locked_progress_sum"], st["locked_progress_cnt"])
            avg_prog_pct_locked = _safe_div(
                st["locked_progress_pct_sum"], st["locked_progress_pct_cnt"]
            )
            near_miss_rate = _safe_div(st["near_miss_games"], st["locked_progress_pct_cnt"])
            prereq_blocked_rate = _safe_div(st["prereq_blocked_games"], st["locked_games"])
            unlock_rate_given_prereq = _safe_div(
                st["prereq_met_unlocked"], st["prereq_met_games"]
            )
            avg_rounds_after_prereq = _safe_div(
                st["rounds_after_prereq_sum"], st["rounds_after_prereq_cnt"]
            )

            # Top synergies summary
            c_syns = sorted(art_synergies[aid]["cards"], key=lambda x: x["lift"], reverse=True)
            a_syns = sorted(art_synergies[aid]["artifacts"], key=lambda x: x["lift"], reverse=True)
            top_card_syn = (
                {
                    "card_key": c_syns[0]["card_key"],
                    "display_name": c_syns[0]["display_name"],
                    "lift": c_syns[0]["lift"],
                    "games": c_syns[0]["games"],
                }
                if c_syns and c_syns[0]["lift"] > 0
                else None
            )
            top_art_syn = (
                {
                    "partner": a_syns[0]["partner"],
                    "display_name": a_syns[0]["display_name"],
                    "lift": a_syns[0]["lift"],
                    "games": a_syns[0]["games"],
                }
                if a_syns and a_syns[0]["lift"] > 0
                else None
            )
            enablers = sorted(
                [c for c in art_synergies[aid]["cards"] if c.get("unlock_rate_lift") is not None],
                key=lambda x: float(x["unlock_rate_lift"]),
                reverse=True,
            )
            top_enabler = (
                {
                    "card_key": enablers[0]["card_key"],
                    "display_name": enablers[0]["display_name"],
                    "unlock_rate_lift": enablers[0]["unlock_rate_lift"],
                    "games": enablers[0]["games"],
                }
                if enablers and float(enablers[0]["unlock_rate_lift"]) > 0
                else None
            )

            p1_wr_a = _safe_div(st["p1_wins"], st["p1_games"])
            p2_wr_a = _safe_div(st["p2_wins"], st["p2_games"])
            seat_delta = (
                (p1_wr_a - p2_wr_a) if (p1_wr_a is not None and p2_wr_a is not None) else None
            )

            artifacts_out.append(
                {
                    "artifact_id": aid,
                    "artifact_key": akey,
                    "display_name": cat["display_name"] if cat else akey,
                    "level": eff_lvl,
                    "domain": cat.get("domain") if cat else None,
                    "catalog": cat,
                    "games_equipped": g_eq,
                    "games_unlocked": st["unlocked_games"],
                    "games_locked": st["locked_games"],
                    "pick_rate": pick_rate,
                    "unlock_rate": unlock_rate,
                    "equipped_wr": equipped_wr,
                    "equipped_ci_low": eq_ci_low,
                    "equipped_ci_high": eq_ci_high,
                    "unlocked_wr": unlocked_wr,
                    "unlocked_ci_low": un_ci_low,
                    "unlocked_ci_high": un_ci_high,
                    "locked_wr": locked_wr,
                    "unlock_wpa": unlock_wpa,
                    "unlock_wpa_raw": unlock_wpa_raw,
                    "survival_unlock_wpa": survival_unlock_wpa,
                    "survival_unlock_wpa_raw": surv_wpa_raw,
                    "survival_eligible_games": surv_un_n + surv_lk_n,
                    "survival_unlocked_games": surv_un_n,
                    "survival_locked_games": surv_lk_n,
                    "critic_unlock_wpa": critic_unlock_wpa,
                    "critic_unlock_samples": st["critic_unlock_cnt"],
                    "critic_trigger_wpa": critic_trigger_wpa,
                    "critic_trigger_wpa_per_game": critic_trigger_wpa_per_game,
                    "critic_trigger_samples": st["critic_trig_cnt"],
                    "isolated_impact": iso_impact,
                    "unlock_impact": un_impact,
                    "meta_war": meta_war,
                    "avg_unlock_round": avg_unlock_round,
                    "median_unlock_round": median_unlock_round,
                    "avg_triggers": avg_triggers_all,
                    "avg_triggers_when_unlocked": avg_triggers_unlocked,
                    "trigger_rate": trigger_rate,
                    "triggered_wr": triggered_wr,
                    "untriggered_wr": untriggered_wr,
                    "trigger_lift": trigger_lift,
                    "avg_progress_when_locked": avg_prog_locked,
                    "avg_progress_pct_when_locked": avg_prog_pct_locked,
                    "near_miss_rate": near_miss_rate,
                    "prereq_blocked_games": st["prereq_blocked_games"],
                    "prereq_blocked_rate": prereq_blocked_rate,
                    "prereq_met_games": st["prereq_met_games"],
                    "unlock_rate_given_prereq": unlock_rate_given_prereq,
                    "avg_rounds_after_prereq": avg_rounds_after_prereq,
                    "top_card_synergy": top_card_syn,
                    "top_artifact_synergy": top_art_syn,
                    "top_unlock_enabler": top_enabler,
                    "p1_wr": p1_wr_a,
                    "p2_wr": p2_wr_a,
                    "p1_unlock_rate": _safe_div(st["p1_unlocked"], st["p1_games"]),
                    "p2_unlock_rate": _safe_div(st["p2_unlocked"], st["p2_games"]),
                    "seat_delta": seat_delta,
                }
            )

        artifacts_out.sort(
            key=lambda a: (
                -(a["meta_war"] if a["meta_war"] is not None else -1e9),
                -a["pick_rate"],
                a["level"],
                a["artifact_key"],
            )
        )

        # Build Loadouts list
        loadouts_out: list[dict[str, Any]] = []
        for l_key, lst in loadout_stats.items():
            lg = lst["games"]
            if lg < flt.min_games and flt.min_games > 0:
                continue
            wr = _safe_div(lst["wins"], lg)
            ci_l, ci_h = _wilson_ci(lst["wins"], lg)
            p1_w = _safe_div(lst["p1_wins"], lst["p1_games"])
            p2_w = _safe_div(lst["p2_wins"], lst["p2_games"])
            top_d = [
                {
                    "deck_name": dn,
                    "games": dg,
                    "share": dg / lg if lg > 0 else 0.0,
                    "win_rate": _safe_div(dw, dg),
                }
                for dn, (dg, dw) in sorted(lst["decks"].items(), key=lambda kv: -kv[1][0])[:5]
            ]
            loadouts_out.append(
                {
                    "loadout_key": l_key,
                    "artifacts": lst["artifacts"],
                    "games": lg,
                    "pick_rate": lg / total_pg,
                    "win_rate": wr,
                    "ci_low": ci_l,
                    "ci_high": ci_h,
                    "avg_unlocked": lst["unlocked_sum"] / lg if lg > 0 else 0.0,
                    "l2_unlock_rate": _safe_div(lst["l2_un"], lst["l2_eq"]),
                    "l3_unlock_rate": _safe_div(lst["l3_un"], lst["l3_eq"]),
                    "l3_given_l2_rate": _safe_div(lst["l3_given_l2_un"], lst["l3_given_l2_eq"]),
                    "avg_l2_unlock_round": _safe_div(lst["l2_ur_sum"], lst["l2_ur_cnt"]),
                    "avg_l3_unlock_round": _safe_div(lst["l3_ur_sum"], lst["l3_ur_cnt"]),
                    "p1_wr": p1_w,
                    "p2_wr": p2_w,
                    "seat_delta": (p1_w - p2_w) if (p1_w is not None and p2_w is not None) else None,
                    "top_decks": top_d,
                }
            )
        loadouts_out.sort(key=lambda x: (-x["games"], -(x["win_rate"] or 0.0)))

        valid_loadout_keys = {lo["loadout_key"] for lo in loadouts_out}
        loadout_matchups = [
            {
                "loadout_a": la,
                "loadout_b": lb,
                "games": int(round(n_f)),
                "wins": w_f,
                "win_rate": w_f / n_f if n_f > 0 else None,
            }
            for (la, lb), (n_f, w_f) in loadout_matchup_acc.items()
            if la in valid_loadout_keys and lb in valid_loadout_keys and n_f >= 1
        ]
        loadout_matchups.sort(key=lambda x: (-x["games"], x["loadout_a"], x["loadout_b"]))

        # Global artifact synergies
        ca_global = [
            {
                "card_key": id_to_key.get(cid, str(cid)),
                "card_display_name": (
                    card_catalog[cid]["display_name"]
                    if cid in card_catalog
                    else id_to_key.get(cid, str(cid))
                ),
                "artifact_key": art_id_to_key.get(aid, str(aid)),
                "artifact_display_name": (
                    art_catalog[aid]["display_name"]
                    if aid in art_catalog
                    else art_id_to_key.get(aid, str(aid))
                ),
                **m,
            }
            for (cid, aid), m in card_art_syns.items()
        ]
        ap_global = [
            {
                "artifact_a": art_id_to_key.get(a, str(a)),
                "artifact_a_name": (
                    art_catalog[a]["display_name"]
                    if a in art_catalog
                    else art_id_to_key.get(a, str(a))
                ),
                "artifact_b": art_id_to_key.get(b, str(b)),
                "artifact_b_name": (
                    art_catalog[b]["display_name"]
                    if b in art_catalog
                    else art_id_to_key.get(b, str(b))
                ),
                **m,
            }
            for (a, b), m in art_pair_metrics["pairs"].items()
        ]
        ac_global = [
            {
                "artifact": art_id_to_key.get(a, str(a)),
                "artifact_name": (
                    art_catalog[a]["display_name"]
                    if a in art_catalog
                    else art_id_to_key.get(a, str(a))
                ),
                "opponent": art_id_to_key.get(b, str(b)),
                "opponent_name": (
                    art_catalog[b]["display_name"]
                    if b in art_catalog
                    else art_id_to_key.get(b, str(b))
                ),
                **m,
            }
            for (a, b), m in art_pair_metrics["counters"].items()
        ]

        global_syns = {
            "card_artifact": sorted(ca_global, key=lambda x: x["lift"], reverse=True)[:50],
            "card_artifact_anti": sorted(ca_global, key=lambda x: x["lift"])[:50],
            "artifact_pair": sorted(ap_global, key=lambda x: x["lift"], reverse=True)[:50],
            "artifact_pair_anti": sorted(ap_global, key=lambda x: x["lift"])[:50],
            "artifact_counters": sorted(ac_global, key=lambda x: x["lift"])[:50],
            "artifact_counters_best": sorted(ac_global, key=lambda x: x["lift"], reverse=True)[:50],
        }

        return {
            "project": flt.project,
            "project_id": project_id,
            "kpis": {
                "games": total_games,
                "player_games": total_pg,
                "artifacts": len(artifacts_out),
                "loadouts": len(loadouts_out),
                "avg_rounds": avg_rounds,
                "avg_unlocked_per_game": total_unlocked_sum / total_pg,
                "l2_unlock_rate": _safe_div(global_l2_un, global_l2_eq),
                "l3_unlock_rate": _safe_div(global_l3_un, global_l3_eq),
                "p1_win_rate": p1_wr,
                "base_win_rate": base_wr,
                "critic_coverage_pct": (critic_games_count / total_games) * 100.0,
                "critic_perspective": selected_persp,
                "available_perspectives": ds["perspectives"],
            },
            "artifacts": artifacts_out,
            "loadouts": loadouts_out,
            "loadout_matchups": loadout_matchups,
            "synergies": global_syns,
            "_internal": {
                "stats": stats,
                "ds": ds,
                "art_synergies": art_synergies,
                "art_trigger_agg": art_trigger_agg,
                "artifacts_by_id": {a["artifact_id"]: a for a in artifacts_out},
            },
        }

    def _build_artifact_details_map(
        self, full: dict[str, Any], project_id: str | None
    ) -> tuple[dict[str, dict[str, Any]], dict[str, list[dict[str, Any]]]]:
        """Pre-build all artifact dossiers and daily trends in a single pass from full state."""
        internal = full.get("_internal")
        if not internal:
            return {}, {}
        ds = internal["ds"]
        stats_map = internal["stats"]
        artifacts_by_id = internal["artifacts_by_id"]
        art_synergies_map = internal["art_synergies"]
        art_trigger_agg = internal["art_trigger_agg"]
        art_id_to_key = ds["art_id_to_key"]
        all_aids = [aid for aid in stats_map.keys() if aid in artifacts_by_id]

        trends_daily = self._compute_artifact_trends_from_ds(ds, all_aids, bucket="day")

        loadouts_by_art: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for lo in full["loadouts"]:
            for a in lo["artifacts"]:
                akey = a["artifact_key"]
                if len(loadouts_by_art[akey]) < 8:
                    loadouts_by_art[akey].append(lo)

        details: dict[str, dict[str, Any]] = {}
        for aid in all_aids:
            artifact_key = art_id_to_key.get(aid, str(aid))
            art_summary = artifacts_by_id[aid]
            st = stats_map[aid]
            syns = art_synergies_map[aid]

            tot_uc = sum(v[0] for v in st["unlock_curve"].values())
            unlock_round_curve = []
            for r_num in sorted(st["unlock_curve"].keys()):
                cnt, wins, wpa_s, wpa_c = st["unlock_curve"][r_num]
                unlock_round_curve.append(
                    {
                        "round": r_num,
                        "label": "R13+" if r_num >= 13 else f"R{r_num}",
                        "unlocks": cnt,
                        "share": (cnt / tot_uc) if tot_uc > 0 else 0.0,
                        "win_rate": _safe_div(wins, cnt),
                        "critic_unlock_wpa": _safe_div(wpa_s, wpa_c),
                    }
                )

            trig_agg = art_trigger_agg.get(aid)
            trigger_round_curve = []
            if trig_agg:
                tot_tc = sum(v[0] for v in trig_agg["rounds"].values())
                for r_num in sorted(trig_agg["rounds"].keys()):
                    cnt, wins, wpa_s, wpa_c = trig_agg["rounds"][r_num]
                    trigger_round_curve.append(
                        {
                            "round": r_num,
                            "label": "R13+" if r_num >= 13 else f"R{r_num}",
                            "triggers": cnt,
                            "share": (cnt / tot_tc) if tot_tc > 0 else 0.0,
                            "win_rate": _safe_div(wins, cnt),
                            "critic_trigger_wpa": _safe_div(wpa_s, wpa_c),
                        }
                    )

            top_decks = [
                {
                    "deck_name": dname,
                    "games": dg,
                    "share": (dg / st["equipped_games"]) if st["equipped_games"] > 0 else 0.0,
                    "win_rate": _safe_div(dw, dg),
                    "unlock_rate": _safe_div(du, dg),
                }
                for dname, (dg, dw, du) in sorted(st["decks"].items(), key=lambda kv: -kv[1][0])[:10]
            ]

            cards_sorted = sorted(syns["cards"], key=lambda x: x["lift"], reverse=True)
            enablers_sorted = sorted(
                [c for c in syns["cards"] if c.get("unlock_rate_lift") is not None],
                key=lambda x: float(x["unlock_rate_lift"]),
                reverse=True,
            )
            art_pairs_sorted = sorted(syns["artifacts"], key=lambda x: x["lift"], reverse=True)
            counters_sorted = sorted(syns["counters"], key=lambda x: x["lift"])

            details[artifact_key] = {
                "project_id": project_id,
                "kpis": full["kpis"],
                "artifact": art_summary,
                "funnel": {
                    "equipped": st["equipped_games"],
                    "prereq_met": st["prereq_met_games"],
                    "unlocked": st["unlocked_games"],
                    "triggered": st["triggered_games"],
                    "locked": st["locked_games"],
                    "prereq_blocked": st["prereq_blocked_games"],
                    "equipped_wr": art_summary["equipped_wr"],
                    "unlocked_wr": art_summary["unlocked_wr"],
                    "triggered_wr": art_summary["triggered_wr"],
                    "locked_wr": art_summary["locked_wr"],
                },
                "seat_split": {
                    "p1_games": st["p1_games"],
                    "p1_wr": art_summary["p1_wr"],
                    "p1_unlock_rate": art_summary["p1_unlock_rate"],
                    "p2_games": st["p2_games"],
                    "p2_wr": art_summary["p2_wr"],
                    "p2_unlock_rate": art_summary["p2_unlock_rate"],
                    "seat_delta": art_summary["seat_delta"],
                },
                "unlock_round_curve": unlock_round_curve,
                "trigger_round_curve": trigger_round_curve,
                "card_synergies": {
                    "positive": [c for c in cards_sorted if c["lift"] > 0][:12],
                    "negative": [c for c in reversed(cards_sorted) if c["lift"] < 0][:8],
                },
                "unlock_enablers": enablers_sorted[:12],
                "artifact_synergies": {
                    "positive": [a for a in art_pairs_sorted if a["lift"] > 0][:10],
                    "negative": [a for a in reversed(art_pairs_sorted) if a["lift"] < 0][:6],
                },
                "counters": {
                    "worst_against": [c for c in counters_sorted if c["lift"] < 0][:8],
                    "best_against": [c for c in reversed(counters_sorted) if c["lift"] > 0][:8],
                },
                "featured_loadouts": loadouts_by_art.get(artifact_key, []),
                "top_decks": top_decks,
                "trend": trends_daily.get(artifact_key, []),
            }
        return details, trends_daily

    def _get_artifacts_bundle(
        self, flt: MetaFilter, project_id: str | None, wm: int
    ) -> dict[str, Any]:
        """Compute once and cache all artifact overview, loadout, synergy, trend, and dossier payloads."""
        base_flt = flt.slice_filter()
        ck = base_flt.canonical_key("artifacts_bundle_v1", project_id)

        def _compute() -> dict[str, Any]:
            full = self._compute_artifacts_full_state(base_flt, include_triggers=True)
            details, trends_daily = self._build_artifact_details_map(full, full["project_id"])
            return {
                "project": full["project"],
                "project_id": full["project_id"],
                "kpis": full["kpis"],
                "artifacts": full["artifacts"],
                "loadouts": full["loadouts"],
                "loadout_matchups": full["loadout_matchups"],
                "synergies": full["synergies"],
                "artifact_details": details,
                "trends_daily": trends_daily,
            }

        res = self._cached_or_compute(ck, project_id, wm, _compute)
        assert res is not None
        return res

    def get_artifacts_overview(self, flt: MetaFilter) -> dict[str, Any]:
        project_id = self.db.resolve_project_id(flt.project)
        self._remember_project(flt.project, project_id)
        wm = self.db.get_meta_watermark(project_id)
        bundle = self._get_artifacts_bundle(flt, project_id, wm)

        artifacts = bundle["artifacts"]
        has_post = (
            flt.min_games > 0
            or flt.artifact_level is not None
            or (flt.domain is not None and flt.domain != "")
        )
        if has_post:
            filtered: list[dict[str, Any]] = []
            for a in artifacts:
                if not self._artifact_matches_catalog_filter(
                    a.get("catalog"), int(a.get("level") or 0), flt
                ):
                    continue
                if flt.min_games > 0 and a["games_equipped"] < flt.min_games:
                    continue
                filtered.append(a)
            artifacts = filtered

        kpis = {**bundle["kpis"], "artifacts": len(artifacts)}
        return {
            "project": flt.project or bundle["project"],
            "project_id": bundle["project_id"],
            "kpis": kpis,
            "artifacts": artifacts,
        }

    def get_artifact_loadouts(self, flt: MetaFilter) -> dict[str, Any]:
        project_id = self.db.resolve_project_id(flt.project)
        self._remember_project(flt.project, project_id)
        wm = self.db.get_meta_watermark(project_id)
        bundle = self._get_artifacts_bundle(flt, project_id, wm)
        return {
            "project": flt.project or bundle["project"],
            "project_id": bundle["project_id"],
            "kpis": bundle["kpis"],
            "loadouts": bundle["loadouts"],
            "matchups": bundle["loadout_matchups"],
        }

    def get_artifact_synergies(
        self, flt: MetaFilter, level: str = "card_artifact", limit: int = 40
    ) -> dict[str, Any]:
        project_id = self.db.resolve_project_id(flt.project)
        self._remember_project(flt.project, project_id)
        wm = self.db.get_meta_watermark(project_id)
        bundle = self._get_artifacts_bundle(flt, project_id, wm)
        syn = bundle["synergies"]
        if level == "artifact_pair":
            positive = syn.get("artifact_pair", [])[:limit]
            negative = syn.get("artifact_pair_anti", [])[:limit]
        elif level == "artifact_counters":
            positive = syn.get("artifact_counters_best", [])[:limit]
            negative = syn.get("artifact_counters", [])[:limit]
        else:
            positive = syn.get("card_artifact", [])[:limit]
            negative = syn.get("card_artifact_anti", [])[:limit]
        return {
            "project_id": bundle["project_id"],
            "level": level,
            "games": bundle["kpis"]["games"],
            "positive": positive,
            "negative": negative,
        }

    def get_artifact_detail(self, artifact_key: str, flt: MetaFilter) -> dict[str, Any] | None:
        project_id = self.db.resolve_project_id(flt.project)
        self._remember_project(flt.project, project_id)
        if not project_id:
            return None
        wm = self.db.get_meta_watermark(project_id)
        bundle = self._get_artifacts_bundle(flt, project_id, wm)
        return bundle["artifact_details"].get(artifact_key)

    def _compute_artifact_trends_from_ds(
        self, ds: dict[str, Any], artifact_ids: list[int], bucket: str = "day"
    ) -> dict[str, list[dict[str, Any]]]:
        games = ds["games"]
        artifacts_by_gp = ds.get("artifacts_by_gp") or {}
        art_id_to_key = ds.get("art_id_to_key") or {}
        target_set = set(artifact_ids)
        if not target_set or not games:
            return {}

        bucket_pg: dict[int, int] = defaultdict(int)
        # (bucket_id, aid) -> [eq_n, eq_w, un_n, un_w, lk_n, lk_w]
        agg: dict[tuple[int, int], list[float]] = {}

        for g in games:
            db = g[4]
            b_key = (db // 7) * 7 if bucket == "week" else db
            for p in g[5]:
                alist = artifacts_by_gp.get(p[0])
                if not alist:
                    continue
                bucket_pg[b_key] += 1
                sc = p[8]
                for ga in alist:
                    aid = ga[0]
                    if aid not in target_set:
                        continue
                    rec = agg.get((b_key, aid))
                    if rec is None:
                        rec = [0.0] * 6
                        agg[(b_key, aid)] = rec
                    rec[0] += 1.0
                    rec[1] += sc
                    if ga[3]:
                        rec[2] += 1.0
                        rec[3] += sc
                    else:
                        rec[4] += 1.0
                        rec[5] += sc

        out: dict[str, list[dict[str, Any]]] = {
            art_id_to_key[aid]: [] for aid in artifact_ids if aid in art_id_to_key
        }
        for b_key in sorted(bucket_pg.keys()):
            tot_pg = bucket_pg[b_key]
            ts_ms = b_key * 86_400_000
            for aid in artifact_ids:
                akey = art_id_to_key.get(aid)
                if not akey:
                    continue
                rec = agg.get((b_key, aid))
                if not rec:
                    continue
                eq_n, eq_w, un_n, un_w, lk_n, lk_w = rec
                eq_wr = _safe_div(eq_w, int(eq_n))
                un_wr = _safe_div(un_w, int(un_n))
                lk_wr = _safe_div(lk_w, int(lk_n))
                raw_wpa = (un_wr - lk_wr) if (un_wr is not None and lk_wr is not None) else None
                n_eff = min(int(un_n), int(lk_n))
                wpa = (
                    (n_eff / (n_eff + _WPA_SHRINK_K)) * raw_wpa
                    if raw_wpa is not None
                    else None
                )
                out[akey].append(
                    {
                        "day_bucket": b_key,
                        "ts_ms": ts_ms,
                        "games": int(eq_n),
                        "pick_rate": eq_n / tot_pg if tot_pg > 0 else 0.0,
                        "unlock_rate": un_n / eq_n if eq_n > 0 else 0.0,
                        "equipped_wr": eq_wr,
                        "unlocked_wr": un_wr,
                        "unlock_wpa": wpa,
                    }
                )
        return out

    def get_artifact_trends(
        self,
        flt: MetaFilter,
        *,
        artifacts: list[str] | None = None,
        limit_artifacts: int = 8,
        bucket: str = "day",
    ) -> dict[str, Any]:
        project_id = self.db.resolve_project_id(flt.project)
        self._remember_project(flt.project, project_id)
        if not project_id:
            return {"project_id": None, "bucket": bucket, "trends": {}}
        wm = self.db.get_meta_watermark(project_id)

        if bucket == "day":
            bundle = self._get_artifacts_bundle(flt, project_id, wm)
            trends_all = bundle.get("trends_daily") or {}
            requested = [a for a in (artifacts or []) if a in trends_all]
            if not requested:
                requested = [a["artifact_key"] for a in bundle["artifacts"][:limit_artifacts]]
            return {
                "project_id": project_id,
                "bucket": bucket,
                "trends": {k: trends_all.get(k, []) for k in requested if k in trends_all},
            }

        art_sig = ",".join(artifacts or [])
        ck = flt.canonical_key("artifact_trends", project_id, f"{art_sig}:{limit_artifacts}:{bucket}")

        def _compute() -> dict[str, Any]:
            requested = [a for a in (artifacts or []) if a]
            fallback_keys: list[str] | None = None
            if not requested:
                overview = self.get_artifacts_overview(flt)
                fallback_keys = [a["artifact_key"] for a in overview["artifacts"][:limit_artifacts]]

            with self._compute_sem:
                ds = self._get_cached_dataset(
                    flt,
                    project_id,
                    include_plays=False,
                    include_artifacts=True,
                    include_artifact_triggers=False,
                )
                selected_keys = [a for a in requested if a in ds["art_key_to_id"]]
                if not selected_keys:
                    if fallback_keys is None:
                        fallback_keys = []
                    selected_keys = [k for k in fallback_keys if k in ds["art_key_to_id"]]
                if selected_keys:
                    aids = [ds["art_key_to_id"][k] for k in selected_keys if k in ds["art_key_to_id"]]
                    trends = self._compute_artifact_trends_from_ds(ds, aids, bucket=bucket)
                    return {"project_id": project_id, "bucket": bucket, "trends": trends}

            overview = self.get_artifacts_overview(flt)
            selected_keys = [a["artifact_key"] for a in overview["artifacts"][:limit_artifacts]]
            aids = [ds["art_key_to_id"][k] for k in selected_keys if k in ds["art_key_to_id"]]
            trends = self._compute_artifact_trends_from_ds(ds, aids, bucket=bucket)
            return {"project_id": project_id, "bucket": bucket, "trends": trends}

        res = self._cached_or_compute(ck, project_id, wm, _compute)
        assert res is not None
        return res

    def prewarm_default(self, project: str | None = None) -> None:
        """Warm the default filter slice (cards bundle + artifacts bundle if present)."""
        flt_meta = self.get_filters(project=project)
        project_id = flt_meta.get("project_id")
        if not project_id or int(flt_meta.get("total_games") or 0) <= 0:
            return
        defaults = flt_meta.get("defaults") or {}
        base_flt = MetaFilter(
            project=flt_meta.get("project"),
            source=defaults.get("source"),
            manifest_hash=defaults.get("manifest_hash"),
            mode="1v1",
            exclude_bots=True,
            min_games=0,
        )
        wm = self.db.get_meta_watermark(project_id)
        self._get_cards_bundle(base_flt, project_id, wm)
        if int(flt_meta.get("total_artifact_games") or 0) > 0:
            self._get_artifacts_bundle(base_flt, project_id, wm)

    def get_artifact_patch_diff(
        self,
        base_flt: MetaFilter,
        manifest_a: str,
        manifest_b: str,
    ) -> dict[str, Any]:
        project_id = self.db.resolve_project_id(base_flt.project)
        if not project_id:
            return {
                "project_id": None,
                "manifest_a": manifest_a,
                "manifest_b": manifest_b,
                "diffs": [],
            }
        wm = self.db.get_meta_watermark(project_id)
        ck = base_flt.canonical_key("artifact_patch_diff", project_id, f"{manifest_a}->{manifest_b}")

        def _compute() -> dict[str, Any]:
            flt_a = MetaFilter(**{**asdict(base_flt), "manifest_hash": manifest_a, "min_games": 0})
            flt_b = MetaFilter(**{**asdict(base_flt), "manifest_hash": manifest_b, "min_games": 0})
            ov_a = self.get_artifacts_overview(flt_a)
            ov_b = self.get_artifacts_overview(flt_b)

            map_a = {a["artifact_key"]: a for a in ov_a["artifacts"]}
            map_b = {a["artifact_key"]: a for a in ov_b["artifacts"]}
            cat_a = {
                v["artifact_key"]: v
                for v in self._load_artifact_catalog_map(project_id, manifest_a).values()
            }
            cat_b = {
                v["artifact_key"]: v
                for v in self._load_artifact_catalog_map(project_id, manifest_b).values()
            }

            all_keys = sorted(
                set(map_a.keys()) | set(map_b.keys()) | set(cat_a.keys()) | set(cat_b.keys())
            )
            diffs: list[dict[str, Any]] = []

            def _delta(vb: float | None, va: float | None) -> float | None:
                if vb is None or va is None:
                    return None
                return vb - va

            for k in all_keys:
                aa = map_a.get(k)
                ab = map_b.get(k)
                meta_a = cat_a.get(k)
                meta_b = cat_b.get(k)

                catalog_changes: list[dict[str, Any]] = []
                if meta_a and meta_b:
                    for field in (
                        "level",
                        "domain",
                        "unlock_event",
                        "unlock_amount",
                        "unlock_scope",
                        "unlock_text",
                        "ability_value",
                        "ability_value_aux",
                        "text",
                    ):
                        if meta_a.get(field) != meta_b.get(field):
                            catalog_changes.append(
                                {"field": field, "old": meta_a.get(field), "new": meta_b.get(field)}
                            )

                pick_a = aa["pick_rate"] if aa else 0.0
                pick_b = ab["pick_rate"] if ab else 0.0
                diffs.append(
                    {
                        "artifact_key": k,
                        "display_name": (ab or aa or {}).get("display_name")
                        or (meta_b or meta_a or {}).get("display_name")
                        or k,
                        "level": (ab or aa or {}).get("level")
                        or (meta_b or meta_a or {}).get("level"),
                        "domain": (ab or aa or {}).get("domain")
                        or (meta_b or meta_a or {}).get("domain"),
                        "catalog_changes": catalog_changes,
                        "games_a": aa["games_equipped"] if aa else 0,
                        "games_b": ab["games_equipped"] if ab else 0,
                        "pick_a": pick_a,
                        "pick_b": pick_b,
                        "delta_pick": pick_b - pick_a,
                        "unlock_rate_a": aa["unlock_rate"] if aa else None,
                        "unlock_rate_b": ab["unlock_rate"] if ab else None,
                        "delta_unlock_rate": _delta(
                            ab["unlock_rate"] if ab else None,
                            aa["unlock_rate"] if aa else None,
                        ),
                        "equipped_wr_a": aa["equipped_wr"] if aa else None,
                        "equipped_wr_b": ab["equipped_wr"] if ab else None,
                        "delta_equipped_wr": _delta(
                            ab["equipped_wr"] if ab else None,
                            aa["equipped_wr"] if aa else None,
                        ),
                        "unlock_wpa_a": aa["unlock_wpa"] if aa else None,
                        "unlock_wpa_b": ab["unlock_wpa"] if ab else None,
                        "delta_unlock_wpa": _delta(
                            ab["unlock_wpa"] if ab else None,
                            aa["unlock_wpa"] if aa else None,
                        ),
                        "impact_a": aa["isolated_impact"] if aa else None,
                        "impact_b": ab["isolated_impact"] if ab else None,
                        "delta_impact": _delta(
                            ab["isolated_impact"] if ab else None,
                            aa["isolated_impact"] if aa else None,
                        ),
                        "meta_war_a": aa["meta_war"] if aa else None,
                        "meta_war_b": ab["meta_war"] if ab else None,
                        "delta_meta_war": _delta(
                            ab["meta_war"] if ab else None,
                            aa["meta_war"] if aa else None,
                        ),
                    }
                )

            diffs.sort(
                key=lambda d: (
                    -(abs(d["delta_impact"]) if d["delta_impact"] is not None else 0.0),
                    -(abs(d["delta_unlock_wpa"]) if d["delta_unlock_wpa"] is not None else 0.0),
                    -abs(d["delta_pick"]),
                )
            )
            return {
                "project_id": project_id,
                "manifest_a": manifest_a,
                "manifest_b": manifest_b,
                "games_a": ov_a["kpis"]["games"],
                "games_b": ov_b["kpis"]["games"],
                "diffs": diffs,
            }

        res = self._cached_or_compute(ck, project_id, wm, _compute)
        assert res is not None
        return res
