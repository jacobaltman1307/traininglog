"""Card Meta analytics, versioned catalog, and per-game telemetry ingestion endpoints."""

from __future__ import annotations

import asyncio
import csv
import gzip
import io
import json
from typing import Any

from fastapi import APIRouter, HTTPException, Query, Request
from fastapi.responses import Response
from pydantic import BaseModel, Field

from ..db import sanitize_json_value
from ..meta import MetaFilter

router = APIRouter(prefix="/api/meta", tags=["meta"])


class CardCatalogUpsertRequest(BaseModel):
    project: str = "default"
    manifest_hash: str = ""
    patch_label: str = ""
    notes: str = ""
    num_lanes: int = 4
    cards: list[dict[str, Any]] | dict[str, dict[str, Any]] = Field(default_factory=list)
    artifacts: list[dict[str, Any]] | dict[str, dict[str, Any]] = Field(default_factory=list)


class ArtifactCatalogUpsertRequest(BaseModel):
    project: str = "default"
    manifest_hash: str = ""
    patch_label: str = ""
    notes: str = ""
    num_lanes: int = 4
    artifacts: list[dict[str, Any]] | dict[str, dict[str, Any]] = Field(default_factory=list)


def _strict_json_response(payload: Any) -> Response:
    body = json.dumps(sanitize_json_value(payload), allow_nan=False)
    return Response(content=body, media_type="application/json")


def _build_filter(
    *,
    project: str | None = None,
    source: str | None = None,
    manifest_hash: str | None = None,
    mode: str = "1v1",
    exclude_bots: bool = True,
    min_rating: float | None = None,
    max_rating: float | None = None,
    tier: str | None = None,
    top_k_agents: int | None = None,
    exclude_mirrors: bool = False,
    min_games: int = 10,
    min_pair_games: int | None = None,
    since_ms: int | None = None,
    until_ms: int | None = None,
    faction: str | None = None,
    card_type: str | None = None,
    mana_cost_min: int | None = None,
    mana_cost_max: int | None = None,
    tag: str | None = None,
    critic_perspective: str | None = None,
    artifact_level: int | None = None,
    domain: str | None = None,
    upgrade_type: str | None = None,
    upgrade_scope: str | None = None,
) -> MetaFilter:
    return MetaFilter(
        project=project or None,
        source=source or None,
        manifest_hash=manifest_hash or None,
        mode=mode or "1v1",
        exclude_bots=exclude_bots,
        min_rating=min_rating,
        max_rating=max_rating,
        tier=tier or None,
        top_k_agents=top_k_agents,
        exclude_mirrors=exclude_mirrors,
        min_games=max(0, int(min_games)),
        min_pair_games=min_pair_games,
        since_ms=since_ms,
        until_ms=until_ms,
        faction=faction or None,
        card_type=card_type or None,
        mana_cost_min=mana_cost_min,
        mana_cost_max=mana_cost_max,
        tag=tag or None,
        critic_perspective=critic_perspective or None,
        artifact_level=artifact_level,
        domain=domain or None,
        upgrade_type=upgrade_type or None,
        upgrade_scope=upgrade_scope or None,
    )


def _normalize_artifacts_input(
    raw: list[dict[str, Any]] | dict[str, dict[str, Any]]
) -> list[dict[str, Any]]:
    if isinstance(raw, dict):
        return [
            {**(v if isinstance(v, dict) else {"display_name": str(v)}), "artifact_key": k}
            for k, v in raw.items()
        ]
    return list(raw)


@router.post("/catalog")
def upsert_catalog(req: CardCatalogUpsertRequest, request: Request) -> Response:
    if isinstance(req.cards, dict):
        cards = [
            {**(v if isinstance(v, dict) else {"display_name": str(v)}), "card_key": k}
            for k, v in req.cards.items()
        ]
    else:
        cards = list(req.cards)
    artifacts = _normalize_artifacts_input(req.artifacts)

    res = request.app.state.db.upsert_card_catalog(
        project=req.project,
        manifest_hash=req.manifest_hash,
        cards=cards,
        artifacts=artifacts or None,
        patch_label=req.patch_label,
        notes=req.notes,
        num_lanes=req.num_lanes,
    )
    request.app.state.event_bus.publish("meta_updated", res)
    return _strict_json_response(res)


@router.post("/artifacts/catalog")
def upsert_artifact_catalog(req: ArtifactCatalogUpsertRequest, request: Request) -> Response:
    artifacts = _normalize_artifacts_input(req.artifacts)
    res = request.app.state.db.upsert_artifact_catalog(
        project=req.project,
        manifest_hash=req.manifest_hash,
        artifacts=artifacts,
        patch_label=req.patch_label,
        notes=req.notes,
        num_lanes=req.num_lanes,
    )
    request.app.state.event_bus.publish("meta_updated", res)
    return _strict_json_response(res)


def _parse_and_ingest_games_batch(
    *,
    db: Any,
    raw_body: bytes,
    content_encoding: str,
    project: str,
    source: str,
    manifest_hash: str,
    value_scale: str,
) -> tuple[dict[str, Any], str | None]:
    if "gzip" in content_encoding.lower():
        try:
            raw_body = gzip.decompress(raw_body)
        except OSError as exc:
            raise HTTPException(status_code=400, detail=f"Invalid gzip payload: {exc}") from exc

    text = raw_body.decode("utf-8", errors="replace").strip()
    if not text:
        return (
            {"project": project, "inserted": 0, "duplicates": 0, "total_plays": 0},
            None,
        )

    eff_project = project
    eff_source = source
    eff_manifest = manifest_hash
    eff_match_id: str | None = None
    eff_run_id: str | None = None
    eff_scale = value_scale
    games: list[dict[str, Any]]

    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        # Support NDJSON line-by-line body as well
        games = []
        for line in text.splitlines():
            s = line.strip()
            if not s:
                continue
            try:
                obj = json.loads(s)
            except json.JSONDecodeError as exc:
                raise HTTPException(status_code=400, detail=f"Invalid NDJSON payload: {exc}") from exc
            if isinstance(obj, dict):
                games.append(obj)
    else:
        if isinstance(parsed, dict):
            eff_project = str(parsed.get("project") or project)
            eff_source = str(parsed.get("source") or source)
            eff_manifest = str(
                parsed.get("manifest_hash")
                if parsed.get("manifest_hash") is not None
                else manifest_hash
            )
            eff_match_id = parsed.get("match_id")
            eff_run_id = parsed.get("run_id")
            eff_scale = str(parsed.get("value_scale") or value_scale)
            raw_games = parsed.get("games")
            if raw_games is None:
                raw_games = [parsed] if "players" in parsed else []
            if not isinstance(raw_games, list):
                raise HTTPException(status_code=400, detail="'games' must be a list")
            games = raw_games
        elif isinstance(parsed, list):
            games = parsed
        else:
            raise HTTPException(status_code=400, detail="Expected JSON object, list, or NDJSON")

    if len(games) > 5000:
        raise HTTPException(status_code=400, detail="Batch size exceeds 5000 games limit")

    res = db.insert_meta_games_batch(
        project=eff_project,
        games=games,
        default_source=eff_source,
        default_manifest_hash=eff_manifest,
        default_match_id=eff_match_id,
        default_run_id=eff_run_id,
        value_scale=eff_scale,
    )
    return res, eff_run_id


@router.post("/games/batch")
async def ingest_games_batch(
    request: Request,
    project: str = Query("default"),
    source: str = Query("league"),
    manifest_hash: str = Query(""),
    value_scale: str = Query("prob"),
) -> Response:
    raw_body = await request.body()
    content_encoding = request.headers.get("content-encoding", "")
    res, eff_run_id = await asyncio.to_thread(
        _parse_and_ingest_games_batch,
        db=request.app.state.db,
        raw_body=raw_body,
        content_encoding=content_encoding,
        project=project,
        source=source,
        manifest_hash=manifest_hash,
        value_scale=value_scale,
    )
    if res["inserted"] > 0:
        request.app.state.event_bus.publish("meta_updated", res, run_id=eff_run_id)
        prewarm_fn = getattr(request.app.state, "schedule_meta_prewarm", None)
        if prewarm_fn is not None:
            prewarm_fn(res.get("project") or project)
    return _strict_json_response(res)


@router.get("/progress")
async def get_meta_progress(
    request: Request, project: str | None = Query(None)
) -> Response:
    """Return live progress for any active meta analytics build without touching SQLite."""
    res = request.app.state.meta_engine.get_progress(project=project)
    return _strict_json_response(res)


@router.get("/filters")
def get_meta_filters(request: Request, project: str | None = Query(None)) -> Response:
    res = request.app.state.meta_engine.get_filters(project=project)
    return _strict_json_response(res)


@router.get("/overview")
def get_meta_overview(
    request: Request,
    project: str | None = Query(None),
    source: str | None = Query(None),
    manifest_hash: str | None = Query(None),
    mode: str = Query("1v1"),
    exclude_bots: bool = Query(True),
    min_rating: float | None = Query(None),
    max_rating: float | None = Query(None),
    tier: str | None = Query(None),
    top_k_agents: int | None = Query(None, ge=1),
    exclude_mirrors: bool = Query(False),
    min_games: int = Query(10, ge=0),
    min_pair_games: int | None = Query(None, ge=1),
    since_ms: int | None = Query(None),
    until_ms: int | None = Query(None),
    faction: str | None = Query(None),
    card_type: str | None = Query(None),
    mana_cost_min: int | None = Query(None),
    mana_cost_max: int | None = Query(None),
    tag: str | None = Query(None),
    critic_perspective: str | None = Query(None),
) -> Response:
    flt = _build_filter(
        project=project,
        source=source,
        manifest_hash=manifest_hash,
        mode=mode,
        exclude_bots=exclude_bots,
        min_rating=min_rating,
        max_rating=max_rating,
        tier=tier,
        top_k_agents=top_k_agents,
        exclude_mirrors=exclude_mirrors,
        min_games=min_games,
        min_pair_games=min_pair_games,
        since_ms=since_ms,
        until_ms=until_ms,
        faction=faction,
        card_type=card_type,
        mana_cost_min=mana_cost_min,
        mana_cost_max=mana_cost_max,
        tag=tag,
        critic_perspective=critic_perspective,
    )
    return _strict_json_response(request.app.state.meta_engine.get_overview(flt))


@router.get("/cards/{card_key}")
def get_meta_card_detail(
    card_key: str,
    request: Request,
    project: str | None = Query(None),
    source: str | None = Query(None),
    manifest_hash: str | None = Query(None),
    mode: str = Query("1v1"),
    exclude_bots: bool = Query(True),
    min_rating: float | None = Query(None),
    max_rating: float | None = Query(None),
    tier: str | None = Query(None),
    top_k_agents: int | None = Query(None, ge=1),
    exclude_mirrors: bool = Query(False),
    min_pair_games: int | None = Query(None, ge=1),
    since_ms: int | None = Query(None),
    until_ms: int | None = Query(None),
    critic_perspective: str | None = Query(None),
) -> Response:
    flt = _build_filter(
        project=project,
        source=source,
        manifest_hash=manifest_hash,
        mode=mode,
        exclude_bots=exclude_bots,
        min_rating=min_rating,
        max_rating=max_rating,
        tier=tier,
        top_k_agents=top_k_agents,
        exclude_mirrors=exclude_mirrors,
        min_games=0,
        min_pair_games=min_pair_games,
        since_ms=since_ms,
        until_ms=until_ms,
        critic_perspective=critic_perspective,
    )
    detail = request.app.state.meta_engine.get_card_detail(card_key, flt)
    if detail is None:
        raise HTTPException(status_code=404, detail=f"Card '{card_key}' not found in meta data")
    return _strict_json_response(detail)


@router.get("/synergies")
def get_meta_synergies(
    request: Request,
    project: str | None = Query(None),
    source: str | None = Query(None),
    manifest_hash: str | None = Query(None),
    mode: str = Query("1v1"),
    exclude_bots: bool = Query(True),
    min_rating: float | None = Query(None),
    max_rating: float | None = Query(None),
    tier: str | None = Query(None),
    top_k_agents: int | None = Query(None, ge=1),
    min_pair_games: int | None = Query(None, ge=1),
    level: str = Query("played"),
    limit: int = Query(40, ge=1, le=200),
) -> Response:
    flt = _build_filter(
        project=project,
        source=source,
        manifest_hash=manifest_hash,
        mode=mode,
        exclude_bots=exclude_bots,
        min_rating=min_rating,
        max_rating=max_rating,
        tier=tier,
        top_k_agents=top_k_agents,
        min_games=0,
        min_pair_games=min_pair_games,
    )
    return _strict_json_response(
        request.app.state.meta_engine.get_synergies(flt, level=level, limit=limit)
    )


@router.get("/trends")
def get_meta_trends(
    request: Request,
    project: str | None = Query(None),
    source: str | None = Query(None),
    manifest_hash: str | None = Query(None),
    mode: str = Query("1v1"),
    exclude_bots: bool = Query(True),
    min_rating: float | None = Query(None),
    max_rating: float | None = Query(None),
    tier: str | None = Query(None),
    top_k_agents: int | None = Query(None, ge=1),
    cards: str | None = Query(None),
    limit_cards: int = Query(8, ge=1, le=24),
    bucket: str = Query("day"),
) -> Response:
    flt = _build_filter(
        project=project,
        source=source,
        manifest_hash=manifest_hash,
        mode=mode,
        exclude_bots=exclude_bots,
        min_rating=min_rating,
        max_rating=max_rating,
        tier=tier,
        top_k_agents=top_k_agents,
        min_games=0,
    )
    card_list = [c.strip() for c in (cards or "").split(",") if c.strip()] or None
    return _strict_json_response(
        request.app.state.meta_engine.get_trends(
            flt, cards=card_list, limit_cards=limit_cards, bucket=bucket
        )
    )


@router.get("/patch-diff")
def get_meta_patch_diff(
    request: Request,
    manifest_a: str = Query(...),
    manifest_b: str = Query(...),
    project: str | None = Query(None),
    source: str | None = Query(None),
    mode: str = Query("1v1"),
    exclude_bots: bool = Query(True),
    exclude_mirrors: bool = Query(False),
) -> Response:
    flt = _build_filter(
        project=project,
        source=source,
        mode=mode,
        exclude_bots=exclude_bots,
        exclude_mirrors=exclude_mirrors,
        min_games=0,
    )
    return _strict_json_response(
        request.app.state.meta_engine.get_patch_diff(flt, manifest_a, manifest_b)
    )


@router.get("/export")
def export_meta_overview(
    request: Request,
    project: str | None = Query(None),
    source: str | None = Query(None),
    manifest_hash: str | None = Query(None),
    mode: str = Query("1v1"),
    exclude_bots: bool = Query(True),
    exclude_mirrors: bool = Query(False),
    min_games: int = Query(10, ge=0),
    format: str = Query("csv"),
) -> Response:
    flt = _build_filter(
        project=project,
        source=source,
        manifest_hash=manifest_hash,
        mode=mode,
        exclude_bots=exclude_bots,
        exclude_mirrors=exclude_mirrors,
        min_games=min_games,
    )
    overview = request.app.state.meta_engine.get_overview(flt)
    cards = overview.get("cards") or []
    fmt = format.strip().lower()
    if fmt == "json":
        body = json.dumps(sanitize_json_value(overview), allow_nan=False, indent=2)
        return Response(
            content=body,
            media_type="application/json",
            headers={"Content-Disposition": 'attachment; filename="meta_cards.json"'},
        )

    buf = io.StringIO()
    fieldnames = [
        "card_key",
        "display_name",
        "games_in_deck",
        "games_drawn",
        "games_played",
        "inclusion_rate",
        "avg_copies",
        "draw_to_play_rate",
        "oh_wr",
        "gih_wr",
        "gns_wr",
        "played_wr",
        "drawn_wpa",
        "played_lift",
        "critic_play_wpa",
        "critic_draw_wpa",
        "isolated_impact",
        "meta_war",
        "synergy_reliance",
        "top_synergy_partner",
        "top_synergy_lift",
        "favored_lane",
        "best_lane",
        "lane_concentration",
        "avg_turn_played",
        "p1_wr",
        "p2_wr",
    ]
    writer = csv.DictWriter(buf, fieldnames=fieldnames)
    writer.writeheader()
    for c in cards:
        lp = c.get("lane_preference") or {}
        ts = c.get("top_synergy") or {}
        row = {
            **{k: c.get(k) for k in fieldnames if k in c},
            "top_synergy_partner": ts.get("partner"),
            "top_synergy_lift": ts.get("lift"),
            "favored_lane": lp.get("favored_lane"),
            "best_lane": lp.get("best_lane"),
            "lane_concentration": lp.get("concentration"),
        }
        writer.writerow(row)
    return Response(
        content=buf.getvalue(),
        media_type="text/csv; charset=utf-8",
        headers={"Content-Disposition": 'attachment; filename="meta_cards.csv"'},
    )


# ------------------------------------------------------------------
# Card Upgrade Value Endpoints
# ------------------------------------------------------------------


@router.get("/upgrades/overview")
def get_meta_upgrades_overview(
    request: Request,
    project: str | None = Query(None),
    source: str | None = Query(None),
    manifest_hash: str | None = Query(None),
    mode: str = Query("1v1"),
    exclude_bots: bool = Query(True),
    min_rating: float | None = Query(None),
    max_rating: float | None = Query(None),
    tier: str | None = Query(None),
    top_k_agents: int | None = Query(None, ge=1),
    exclude_mirrors: bool = Query(False),
    min_games: int = Query(10, ge=0),
    since_ms: int | None = Query(None),
    until_ms: int | None = Query(None),
    faction: str | None = Query(None),
    card_type: str | None = Query(None),
    mana_cost_min: int | None = Query(None),
    mana_cost_max: int | None = Query(None),
    tag: str | None = Query(None),
    upgrade_type: str | None = Query(None),
    upgrade_scope: str | None = Query(None),
    critic_perspective: str | None = Query(None),
) -> Response:
    flt = _build_filter(
        project=project,
        source=source,
        manifest_hash=manifest_hash,
        mode=mode,
        exclude_bots=exclude_bots,
        min_rating=min_rating,
        max_rating=max_rating,
        tier=tier,
        top_k_agents=top_k_agents,
        exclude_mirrors=exclude_mirrors,
        min_games=min_games,
        since_ms=since_ms,
        until_ms=until_ms,
        faction=faction,
        card_type=card_type,
        mana_cost_min=mana_cost_min,
        mana_cost_max=mana_cost_max,
        tag=tag,
        upgrade_type=upgrade_type,
        upgrade_scope=upgrade_scope,
        critic_perspective=critic_perspective,
    )
    return _strict_json_response(request.app.state.meta_engine.get_upgrades_overview(flt))


@router.get("/upgrades/export")
def export_meta_upgrades(
    request: Request,
    project: str | None = Query(None),
    source: str | None = Query(None),
    manifest_hash: str | None = Query(None),
    mode: str = Query("1v1"),
    exclude_bots: bool = Query(True),
    exclude_mirrors: bool = Query(False),
    min_games: int = Query(10, ge=0),
    faction: str | None = Query(None),
    card_type: str | None = Query(None),
    upgrade_type: str | None = Query(None),
    upgrade_scope: str | None = Query(None),
    format: str = Query("csv"),
) -> Response:
    flt = _build_filter(
        project=project,
        source=source,
        manifest_hash=manifest_hash,
        mode=mode,
        exclude_bots=exclude_bots,
        exclude_mirrors=exclude_mirrors,
        min_games=min_games,
        faction=faction,
        card_type=card_type,
        upgrade_type=upgrade_type,
        upgrade_scope=upgrade_scope,
    )
    data = request.app.state.meta_engine.get_upgrades_overview(flt)
    items = data.get("upgrades") or []
    fmt = format.strip().lower()
    if fmt == "json":
        body = json.dumps(sanitize_json_value(data), allow_nan=False, indent=2)
        return Response(
            content=body,
            media_type="application/json",
            headers={"Content-Disposition": 'attachment; filename="meta_upgrades.json"'},
        )

    buf = io.StringIO()
    fieldnames = [
        "card_key",
        "display_name",
        "is_unique",
        "continual_upgrade",
        "upgrade_type",
        "is_self_upgrading",
        "max_upgrade_level_seen",
        "games_in_deck",
        "games_upgraded",
        "games_played_upgraded",
        "games_played_base_only",
        "games_upgraded_not_played",
        "upgrade_rate",
        "upgraded_play_share",
        "avg_upgrades_per_game",
        "avg_max_tier",
        "copies_cashed_in",
        "wasted_upgrade_rate",
        "avg_upgrade_turn",
        "upgrade_to_play_lag",
        "upgraded_played_wr",
        "base_only_played_wr",
        "upgrade_wpa",
        "survival_upgrade_wpa",
        "critic_base_play_wpa",
        "critic_upgraded_play_wpa",
        "critic_play_wpa_delta",
        "critic_upgrade_event_wpa",
        "upgrade_impact",
        "upgrade_war",
        "top_source",
    ]
    writer = csv.DictWriter(buf, fieldnames=fieldnames)
    writer.writeheader()
    for u in items:
        writer.writerow({k: u.get(k) for k in fieldnames})
    return Response(
        content=buf.getvalue(),
        media_type="text/csv; charset=utf-8",
        headers={"Content-Disposition": 'attachment; filename="meta_upgrades.csv"'},
    )


# ------------------------------------------------------------------
# Artifact & Loadout Meta Endpoints
# ------------------------------------------------------------------


@router.get("/artifacts/overview")
def get_meta_artifacts_overview(
    request: Request,
    project: str | None = Query(None),
    source: str | None = Query(None),
    manifest_hash: str | None = Query(None),
    mode: str = Query("1v1"),
    exclude_bots: bool = Query(True),
    min_rating: float | None = Query(None),
    max_rating: float | None = Query(None),
    tier: str | None = Query(None),
    top_k_agents: int | None = Query(None, ge=1),
    exclude_mirrors: bool = Query(False),
    min_games: int = Query(10, ge=0),
    min_pair_games: int | None = Query(None, ge=1),
    since_ms: int | None = Query(None),
    until_ms: int | None = Query(None),
    artifact_level: int | None = Query(None, ge=1, le=3),
    domain: str | None = Query(None),
    critic_perspective: str | None = Query(None),
) -> Response:
    flt = _build_filter(
        project=project,
        source=source,
        manifest_hash=manifest_hash,
        mode=mode,
        exclude_bots=exclude_bots,
        min_rating=min_rating,
        max_rating=max_rating,
        tier=tier,
        top_k_agents=top_k_agents,
        exclude_mirrors=exclude_mirrors,
        min_games=min_games,
        min_pair_games=min_pair_games,
        since_ms=since_ms,
        until_ms=until_ms,
        artifact_level=artifact_level,
        domain=domain,
        critic_perspective=critic_perspective,
    )
    return _strict_json_response(request.app.state.meta_engine.get_artifacts_overview(flt))


@router.get("/artifacts/loadouts")
def get_meta_artifact_loadouts(
    request: Request,
    project: str | None = Query(None),
    source: str | None = Query(None),
    manifest_hash: str | None = Query(None),
    mode: str = Query("1v1"),
    exclude_bots: bool = Query(True),
    min_rating: float | None = Query(None),
    max_rating: float | None = Query(None),
    tier: str | None = Query(None),
    top_k_agents: int | None = Query(None, ge=1),
    exclude_mirrors: bool = Query(False),
    min_games: int = Query(10, ge=0),
    since_ms: int | None = Query(None),
    until_ms: int | None = Query(None),
    critic_perspective: str | None = Query(None),
) -> Response:
    flt = _build_filter(
        project=project,
        source=source,
        manifest_hash=manifest_hash,
        mode=mode,
        exclude_bots=exclude_bots,
        min_rating=min_rating,
        max_rating=max_rating,
        tier=tier,
        top_k_agents=top_k_agents,
        exclude_mirrors=exclude_mirrors,
        min_games=min_games,
        since_ms=since_ms,
        until_ms=until_ms,
        critic_perspective=critic_perspective,
    )
    return _strict_json_response(request.app.state.meta_engine.get_artifact_loadouts(flt))


@router.get("/artifacts/synergies")
def get_meta_artifact_synergies(
    request: Request,
    project: str | None = Query(None),
    source: str | None = Query(None),
    manifest_hash: str | None = Query(None),
    mode: str = Query("1v1"),
    exclude_bots: bool = Query(True),
    min_rating: float | None = Query(None),
    max_rating: float | None = Query(None),
    tier: str | None = Query(None),
    top_k_agents: int | None = Query(None, ge=1),
    min_pair_games: int | None = Query(None, ge=1),
    level: str = Query("card_artifact"),
    limit: int = Query(40, ge=1, le=200),
) -> Response:
    flt = _build_filter(
        project=project,
        source=source,
        manifest_hash=manifest_hash,
        mode=mode,
        exclude_bots=exclude_bots,
        min_rating=min_rating,
        max_rating=max_rating,
        tier=tier,
        top_k_agents=top_k_agents,
        min_games=0,
        min_pair_games=min_pair_games,
    )
    return _strict_json_response(
        request.app.state.meta_engine.get_artifact_synergies(flt, level=level, limit=limit)
    )


@router.get("/artifacts/trends")
def get_meta_artifact_trends(
    request: Request,
    project: str | None = Query(None),
    source: str | None = Query(None),
    manifest_hash: str | None = Query(None),
    mode: str = Query("1v1"),
    exclude_bots: bool = Query(True),
    min_rating: float | None = Query(None),
    max_rating: float | None = Query(None),
    tier: str | None = Query(None),
    top_k_agents: int | None = Query(None, ge=1),
    artifacts: str | None = Query(None),
    limit_artifacts: int = Query(8, ge=1, le=24),
    bucket: str = Query("day"),
) -> Response:
    flt = _build_filter(
        project=project,
        source=source,
        manifest_hash=manifest_hash,
        mode=mode,
        exclude_bots=exclude_bots,
        min_rating=min_rating,
        max_rating=max_rating,
        tier=tier,
        top_k_agents=top_k_agents,
        min_games=0,
    )
    art_list = [a.strip() for a in (artifacts or "").split(",") if a.strip()] or None
    return _strict_json_response(
        request.app.state.meta_engine.get_artifact_trends(
            flt, artifacts=art_list, limit_artifacts=limit_artifacts, bucket=bucket
        )
    )


@router.get("/artifacts/patch-diff")
def get_meta_artifact_patch_diff(
    request: Request,
    manifest_a: str = Query(...),
    manifest_b: str = Query(...),
    project: str | None = Query(None),
    source: str | None = Query(None),
    mode: str = Query("1v1"),
    exclude_bots: bool = Query(True),
    exclude_mirrors: bool = Query(False),
) -> Response:
    flt = _build_filter(
        project=project,
        source=source,
        mode=mode,
        exclude_bots=exclude_bots,
        exclude_mirrors=exclude_mirrors,
        min_games=0,
    )
    return _strict_json_response(
        request.app.state.meta_engine.get_artifact_patch_diff(flt, manifest_a, manifest_b)
    )


@router.get("/artifacts/export")
def export_meta_artifacts(
    request: Request,
    project: str | None = Query(None),
    source: str | None = Query(None),
    manifest_hash: str | None = Query(None),
    mode: str = Query("1v1"),
    exclude_bots: bool = Query(True),
    exclude_mirrors: bool = Query(False),
    min_games: int = Query(10, ge=0),
    artifact_level: int | None = Query(None, ge=1, le=3),
    domain: str | None = Query(None),
    kind: str = Query("artifacts"),
    format: str = Query("csv"),
) -> Response:
    flt = _build_filter(
        project=project,
        source=source,
        manifest_hash=manifest_hash,
        mode=mode,
        exclude_bots=exclude_bots,
        exclude_mirrors=exclude_mirrors,
        min_games=min_games,
        artifact_level=artifact_level,
        domain=domain,
    )
    fmt = format.strip().lower()
    if kind == "loadouts":
        data = request.app.state.meta_engine.get_artifact_loadouts(flt)
        if fmt == "json":
            body = json.dumps(sanitize_json_value(data), allow_nan=False, indent=2)
            return Response(
                content=body,
                media_type="application/json",
                headers={"Content-Disposition": 'attachment; filename="meta_loadouts.json"'},
            )
        buf = io.StringIO()
        fieldnames = [
            "loadout_key",
            "games",
            "pick_rate",
            "win_rate",
            "avg_unlocked",
            "l2_unlock_rate",
            "l3_unlock_rate",
            "l3_given_l2_rate",
            "avg_l2_unlock_round",
            "avg_l3_unlock_round",
            "p1_wr",
            "p2_wr",
            "seat_delta",
        ]
        writer = csv.DictWriter(buf, fieldnames=fieldnames)
        writer.writeheader()
        for lo in data.get("loadouts") or []:
            writer.writerow({k: lo.get(k) for k in fieldnames})
        return Response(
            content=buf.getvalue(),
            media_type="text/csv; charset=utf-8",
            headers={"Content-Disposition": 'attachment; filename="meta_loadouts.csv"'},
        )

    overview = request.app.state.meta_engine.get_artifacts_overview(flt)
    artifacts = overview.get("artifacts") or []
    if fmt == "json":
        body = json.dumps(sanitize_json_value(overview), allow_nan=False, indent=2)
        return Response(
            content=body,
            media_type="application/json",
            headers={"Content-Disposition": 'attachment; filename="meta_artifacts.json"'},
        )

    buf = io.StringIO()
    fieldnames = [
        "artifact_key",
        "display_name",
        "level",
        "domain",
        "games_equipped",
        "games_unlocked",
        "games_locked",
        "pick_rate",
        "unlock_rate",
        "equipped_wr",
        "unlocked_wr",
        "locked_wr",
        "unlock_wpa",
        "survival_unlock_wpa",
        "critic_unlock_wpa",
        "critic_trigger_wpa",
        "isolated_impact",
        "unlock_impact",
        "meta_war",
        "avg_unlock_round",
        "median_unlock_round",
        "avg_triggers",
        "trigger_rate",
        "trigger_lift",
        "avg_progress_pct_when_locked",
        "near_miss_rate",
        "prereq_blocked_rate",
        "unlock_rate_given_prereq",
        "p1_wr",
        "p2_wr",
    ]
    writer = csv.DictWriter(buf, fieldnames=fieldnames)
    writer.writeheader()
    for a in artifacts:
        writer.writerow({k: a.get(k) for k in fieldnames})
    return Response(
        content=buf.getvalue(),
        media_type="text/csv; charset=utf-8",
        headers={"Content-Disposition": 'attachment; filename="meta_artifacts.csv"'},
    )


@router.get("/artifacts/{artifact_key}")
def get_meta_artifact_detail(
    artifact_key: str,
    request: Request,
    project: str | None = Query(None),
    source: str | None = Query(None),
    manifest_hash: str | None = Query(None),
    mode: str = Query("1v1"),
    exclude_bots: bool = Query(True),
    min_rating: float | None = Query(None),
    max_rating: float | None = Query(None),
    tier: str | None = Query(None),
    top_k_agents: int | None = Query(None, ge=1),
    exclude_mirrors: bool = Query(False),
    min_pair_games: int | None = Query(None, ge=1),
    since_ms: int | None = Query(None),
    until_ms: int | None = Query(None),
    critic_perspective: str | None = Query(None),
) -> Response:
    flt = _build_filter(
        project=project,
        source=source,
        manifest_hash=manifest_hash,
        mode=mode,
        exclude_bots=exclude_bots,
        min_rating=min_rating,
        max_rating=max_rating,
        tier=tier,
        top_k_agents=top_k_agents,
        exclude_mirrors=exclude_mirrors,
        min_games=0,
        min_pair_games=min_pair_games,
        since_ms=since_ms,
        until_ms=until_ms,
        critic_perspective=critic_perspective,
    )
    detail = request.app.state.meta_engine.get_artifact_detail(artifact_key, flt)
    if detail is None:
        raise HTTPException(
            status_code=404, detail=f"Artifact '{artifact_key}' not found in meta data"
        )
    return _strict_json_response(detail)
