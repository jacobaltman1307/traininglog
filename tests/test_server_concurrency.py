"""Regression tests for event-loop responsiveness, WAL read/write concurrency, and meta single-flight caching."""

from __future__ import annotations

import concurrent.futures
import random
import socket
import threading
import time
from pathlib import Path
from typing import Any

import httpx
import uvicorn

from traininglog.server.app import create_app
from traininglog.server.config import ServerConfig
from traininglog.server.db import Database
from traininglog.server.meta import MetaAnalyticsEngine, MetaFilter


def _start_server(data_dir: Path) -> tuple[str, Any, uvicorn.Server, threading.Thread]:
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    sock.bind(("127.0.0.1", 0))
    port = int(sock.getsockname()[1])
    cfg = ServerConfig(
        data_dir=data_dir,
        host="127.0.0.1",
        port=port,
        stall_timeout_sec=300,
        stall_check_interval_sec=1,
    )
    app = create_app(cfg)
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning"))
    thread = threading.Thread(target=server.run, kwargs={"sockets": [sock]}, daemon=True)
    thread.start()
    deadline = time.monotonic() + 5.0
    while not server.started and time.monotonic() < deadline:
        time.sleep(0.02)
    return f"http://127.0.0.1:{port}", app, server, thread


def _sample_games(start_idx: int, count: int) -> list[dict[str, Any]]:
    rng = random.Random(1000 + start_idx)
    cards = [f"Card_{i:02d}" for i in range(30)]
    out: list[dict[str, Any]] = []
    for k in range(count):
        gid = start_idx + k
        d0 = rng.sample(cards, 12)
        d1 = rng.sample(cards, 12)
        dr0 = d0[:6]
        dr1 = d1[:6]
        p0_win = gid % 2 == 0
        out.append(
            {
                "source_key": f"stress:{gid}",
                "source": "league",
                "manifest_hash": "m_stress",
                "rounds": 8,
                "players": [
                    {
                        "seat": 0,
                        "player_key": "AgentA",
                        "actor_type": "ai",
                        "rating": 1650.0,
                        "outcome_score": 1.0 if p0_win else 0.0,
                        "deck": d0,
                        "opening_hand": dr0[:3],
                        "drawn": dr0,
                        "plays": [{"card": c, "turn": i + 1, "lane": i % 4} for i, c in enumerate(dr0[:4])],
                    },
                    {
                        "seat": 1,
                        "player_key": "AgentB",
                        "actor_type": "ai",
                        "rating": 1620.0,
                        "outcome_score": 0.0 if p0_win else 1.0,
                        "deck": d1,
                        "opening_hand": dr1[:3],
                        "drawn": dr1,
                        "plays": [{"card": c, "turn": i + 1, "lane": i % 4} for i, c in enumerate(dr1[:4])],
                    },
                ],
            }
        )
    return out


def test_lightweight_and_read_endpoints_stay_responsive_during_write_lock(tmp_path: Path) -> None:
    """Even while a write holds db._lock AND /api/meta/games/batch waits on it,
    /api/health, /openapi.json, /api/projects, and /api/meta/filters must respond immediately.
    """
    url, app, server, thread = _start_server(tmp_path / "data")
    try:
        # Seed a project and a few meta games first
        with httpx.Client(base_url=url, timeout=5.0) as client:
            r = client.post(
                "/api/meta/games/batch",
                json={"project": "cardgame-ppo", "games": _sample_games(0, 20)},
            )
            assert r.status_code == 200
            assert r.json()["inserted"] == 20

        lock_acquired = threading.Event()
        release_lock = threading.Event()

        def hold_write_lock() -> None:
            with app.state.db._lock:
                lock_acquired.set()
                release_lock.wait(timeout=3.0)

        holder = threading.Thread(target=hold_write_lock, daemon=True)
        holder.start()
        assert lock_acquired.wait(timeout=2.0)

        # Fire an async write endpoint (/api/meta/games/batch) that must block in a worker thread,
        # NOT on FastAPI's asyncio event loop.
        batch_result: dict[str, Any] = {}

        def post_blocked_batch() -> None:
            with httpx.Client(base_url=url, timeout=5.0) as c:
                resp = c.post(
                    "/api/meta/games/batch",
                    json={"project": "cardgame-ppo", "games": _sample_games(20, 10)},
                )
                batch_result["status"] = resp.status_code
                batch_result["body"] = resp.json()

        batch_thread = threading.Thread(target=post_blocked_batch, daemon=True)
        batch_thread.start()
        time.sleep(0.1)  # Ensure batch request reached db._lock

        try:
            with httpx.Client(base_url=url, timeout=0.6) as probe:
                t0 = time.monotonic()
                for path in ("/api/health", "/openapi.json", "/api/projects", "/api/meta/filters"):
                    resp = probe.get(path)
                    assert resp.status_code == 200, f"{path} returned {resp.status_code}"
                elapsed = time.monotonic() - t0
                assert elapsed < 0.6, f"Probes were blocked ({elapsed:.2f}s)"
        finally:
            release_lock.set()
            holder.join(timeout=3.0)
            batch_thread.join(timeout=5.0)

        assert batch_result.get("status") == 200
        assert batch_result["body"]["inserted"] == 10
    finally:
        server.should_exit = True
        thread.join(timeout=5.0)


def test_meta_overview_singleflight_coalescing_and_concurrent_ingest(tmp_path: Path) -> None:
    """Concurrent identical /api/meta/overview requests coalesce into a single computation,
    and concurrent batch uploads + overview queries never block /api/health or /openapi.json.
    """
    url, app, server, thread = _start_server(tmp_path / "data")
    try:
        with httpx.Client(base_url=url, timeout=15.0) as client:
            for b in range(3):
                r = client.post(
                    "/api/meta/games/batch",
                    json={"project": "cardgame-ppo", "games": _sample_games(b * 200, 200)},
                )
                assert r.status_code == 200

        engine: MetaAnalyticsEngine = app.state.meta_engine
        orig_compute = engine._compute_full_state_impl
        compute_calls = 0
        calls_lock = threading.Lock()

        def counting_compute(flt: MetaFilter, project_id: str) -> dict[str, Any]:
            nonlocal compute_calls
            with calls_lock:
                compute_calls += 1
            time.sleep(0.15)  # Give concurrent callers time to pile onto the same key
            return orig_compute(flt, project_id)

        engine._compute_full_state_impl = counting_compute  # type: ignore[method-assign]

        def fetch_overview(_: int) -> int:
            with httpx.Client(base_url=url, timeout=10.0) as c:
                resp = c.get(
                    "/api/meta/overview",
                    params={
                        "project": "cardgame-ppo",
                        "source": "league",
                        "manifest_hash": "m_stress",
                        "min_games": 0,
                    },
                )
                assert resp.status_code == 200
                assert resp.json()["kpis"]["games"] == 600
                return resp.status_code

        with concurrent.futures.ThreadPoolExecutor(max_workers=10) as pool:
            statuses = list(pool.map(fetch_overview, range(10)))

        assert all(s == 200 for s in statuses)
        assert compute_calls == 1, f"Expected 1 single-flight compute, got {compute_calls}"

        # Now run concurrent batch ingestion + overview + rapid lightweight health/openapi probes
        engine._compute_full_state_impl = orig_compute  # type: ignore[method-assign]
        stop_probes = threading.Event()
        probe_errors: list[str] = []

        def probe_loop() -> None:
            with httpx.Client(base_url=url, timeout=1.5) as c:
                while not stop_probes.is_set():
                    for path in ("/api/health", "/openapi.json", "/api/projects"):
                        try:
                            resp = c.get(path)
                            if resp.status_code != 200:
                                probe_errors.append(f"{path}: HTTP {resp.status_code}")
                        except Exception as exc:
                            probe_errors.append(f"{path}: {exc}")
                    time.sleep(0.03)

        probe_thread = threading.Thread(target=probe_loop, daemon=True)
        probe_thread.start()
        try:
            with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
                futs = []
                for b in range(3, 6):
                    futs.append(
                        pool.submit(
                            httpx.post,
                            f"{url}/api/meta/games/batch",
                            json={"project": "cardgame-ppo", "games": _sample_games(b * 200, 200)},
                            timeout=15.0,
                        )
                    )
                for _ in range(4):
                    futs.append(
                        pool.submit(
                            httpx.get,
                            f"{url}/api/meta/overview",
                            params={"project": "cardgame-ppo", "min_games": 0},
                            timeout=15.0,
                        )
                    )
                for f in futs:
                    assert f.result().status_code == 200
        finally:
            stop_probes.set()
            probe_thread.join(timeout=5.0)

        assert not probe_errors, f"Lightweight probes failed under load: {probe_errors}"
    finally:
        server.should_exit = True
        thread.join(timeout=5.0)


def test_db_wal_read_connection_visibility_and_clean_close(tmp_path: Path) -> None:
    """Reads inside a thread's own write transaction see uncommitted rows;
    other threads read concurrently via WAL; db.close() closes all read connections.
    """
    db = Database(tmp_path / "wal.db")
    try:
        db.ensure_project("p1")
        started = threading.Event()
        proceed = threading.Event()
        other_thread_projects: list[dict[str, Any]] = []

        def writer() -> None:
            with db._lock:
                with db._conn:
                    db._conn.execute(
                        "INSERT INTO projects (id, name, description, created_at) VALUES (?, ?, ?, ?)",
                        ("proj_uncommitted", "p2", "", 1),
                    )
                    # Current thread holding _lock sees its own uncommitted insert
                    names_in_tx = {p["name"] for p in db.list_projects()}
                    assert "p2" in names_in_tx
                    started.set()
                    proceed.wait(timeout=3.0)

        wt = threading.Thread(target=writer, daemon=True)
        wt.start()
        assert started.wait(timeout=2.0)

        # Another thread reads via WAL without blocking on db._lock and sees only committed data
        t0 = time.monotonic()
        other_thread_projects = db.list_projects()
        assert time.monotonic() - t0 < 0.5
        assert {p["name"] for p in other_thread_projects} == {"p1"}

        proceed.set()
        wt.join(timeout=3.0)

        # After commit, read connection immediately sees p2
        assert {p["name"] for p in db.list_projects()} == {"p1", "p2"}
    finally:
        db.close()
    assert len(db._read_conns) == 0


def test_shared_meta_bundle_makes_dossiers_synergies_and_filters_instant(tmp_path: Path) -> None:
    """Computing /api/meta/overview once must populate the shared slice bundle so
    card dossiers, synergies, trends, and post-filters require zero recomputation.
    """
    url, app, server, thread = _start_server(tmp_path / "data")
    try:
        with httpx.Client(base_url=url, timeout=10.0) as client:
            r = client.post(
                "/api/meta/games/batch",
                json={"project": "bundle-proj", "games": _sample_games(0, 120)},
            )
            assert r.status_code == 200

            engine: MetaAnalyticsEngine = app.state.meta_engine
            orig_compute = engine._compute_full_state_impl
            calls = 0

            def counting_compute(flt: MetaFilter, project_id: str) -> dict[str, Any]:
                nonlocal calls
                calls += 1
                return orig_compute(flt, project_id)

            engine._compute_full_state_impl = counting_compute  # type: ignore[method-assign]

            base_params = {
                "project": "bundle-proj",
                "source": "league",
                "manifest_hash": "m_stress",
                "min_games": 10,
            }
            ov = client.get("/api/meta/overview", params=base_params)
            assert ov.status_code == 200
            cards = ov.json()["cards"]
            assert len(cards) >= 5
            assert calls == 1

            # Clicking multiple card dossiers, synergies, daily trends, and changing min_games
            # must all hit the shared bundle with ZERO recomputations.
            for card in cards[:4]:
                d = client.get(
                    f"/api/meta/cards/{card['card_key']}",
                    params={"project": "bundle-proj", "source": "league", "manifest_hash": "m_stress"},
                )
                assert d.status_code == 200
                assert d.json()["card"]["card_key"] == card["card_key"]

            syn = client.get(
                "/api/meta/synergies",
                params={"project": "bundle-proj", "source": "league", "manifest_hash": "m_stress", "level": "played"},
            )
            assert syn.status_code == 200

            tr = client.get(
                "/api/meta/trends",
                params={"project": "bundle-proj", "source": "league", "manifest_hash": "m_stress", "bucket": "day"},
            )
            assert tr.status_code == 200
            assert tr.json()["trends"]

            ov_strict = client.get("/api/meta/overview", params={**base_params, "min_games": 50})
            assert ov_strict.status_code == 200
            assert calls == 1, f"Expected 1 shared bundle build, got {calls}"
    finally:
        server.should_exit = True
        thread.join(timeout=5.0)


def test_meta_progress_endpoint_reports_live_build_progress(tmp_path: Path) -> None:
    """GET /api/meta/progress must respond immediately on the event loop with live
    progress during an active meta build, and return active=False once done.
    """
    url, app, server, thread = _start_server(tmp_path / "data")
    try:
        with httpx.Client(base_url=url, timeout=10.0) as client:
            r = client.post(
                "/api/meta/games/batch",
                json={"project": "prog-proj", "games": _sample_games(0, 80)},
            )
            assert r.status_code == 200

            idle = client.get("/api/meta/progress", params={"project": "prog-proj"})
            assert idle.status_code == 200
            assert idle.json()["active"] is False

            engine: MetaAnalyticsEngine = app.state.meta_engine
            orig_compute = engine._compute_full_state_impl
            entered = threading.Event()
            release = threading.Event()

            def slowed_compute(flt: MetaFilter, project_id: str) -> dict[str, Any]:
                entered.set()
                release.wait(timeout=3.0)
                return orig_compute(flt, project_id)

            engine._compute_full_state_impl = slowed_compute  # type: ignore[method-assign]

            def run_overview() -> int:
                with httpx.Client(base_url=url, timeout=10.0) as c:
                    return c.get(
                        "/api/meta/overview",
                        params={"project": "prog-proj", "source": "league", "manifest_hash": "m_stress"},
                    ).status_code

            t = threading.Thread(target=run_overview, daemon=True)
            t.start()
            assert entered.wait(timeout=2.0)

            try:
                prog = client.get("/api/meta/progress", params={"project": "prog-proj"}, timeout=0.5)
                assert prog.status_code == 200
                body = prog.json()
                assert body["active"] is True
                assert body["pct"] > 0
                assert body["label"]
            finally:
                release.set()
                t.join(timeout=5.0)

            done = client.get("/api/meta/progress", params={"project": "prog-proj"})
            assert done.status_code == 200
            assert done.json()["active"] is False
    finally:
        server.should_exit = True
        thread.join(timeout=5.0)
