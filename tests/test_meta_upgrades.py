"""Comprehensive tests for Card Upgrade Value analytics, Dual Upgrade WPA, Ridge Marginal Impact, Tier Scaling, and Normal vs Unique Payoff."""

from __future__ import annotations

import csv
import io
import math
import random
import socket
import sqlite3
import threading
import time
from pathlib import Path

import httpx
import uvicorn

import traininglog as tl
from traininglog.server.app import create_app
from traininglog.server.config import ServerConfig
from traininglog.server.db import Database


def _start_server(data_dir: Path) -> tuple[str, uvicorn.Server, threading.Thread]:
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    sock.bind(("127.0.0.1", 0))
    port = int(sock.getsockname()[1])
    cfg = ServerConfig(
        data_dir=data_dir,
        host="127.0.0.1",
        port=port,
        stall_timeout_sec=300,
        stall_check_interval_sec=60,
    )
    app = create_app(cfg)
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning"))
    thread = threading.Thread(target=server.run, kwargs={"sockets": [sock]}, daemon=True)
    thread.start()
    deadline = time.monotonic() + 5.0
    while not server.started and time.monotonic() < deadline:
        time.sleep(0.02)
    return f"http://127.0.0.1:{port}", server, thread


def test_legacy_db_column_migration(tmp_path: Path) -> None:
    """Ensure existing SQLite databases without upgrade columns migrate cleanly."""
    db_path = tmp_path / "legacy.db"
    conn = sqlite3.connect(str(db_path))
    conn.executescript(
        """
        CREATE TABLE projects (
            id TEXT PRIMARY KEY, name TEXT UNIQUE NOT NULL, description TEXT NOT NULL DEFAULT '', created_at INTEGER NOT NULL
        );
        CREATE TABLE meta_cards (
            id INTEGER PRIMARY KEY AUTOINCREMENT, project_id TEXT NOT NULL, card_key TEXT NOT NULL, UNIQUE(project_id, card_key)
        );
        CREATE TABLE meta_card_catalog (
            project_id TEXT NOT NULL, manifest_hash TEXT NOT NULL, card_id INTEGER NOT NULL,
            display_name TEXT NOT NULL, mana_cost INTEGER, faction TEXT, card_type TEXT, rarity TEXT,
            attack INTEGER, health INTEGER, tags_json TEXT NOT NULL DEFAULT '[]', text TEXT NOT NULL DEFAULT '',
            extra_json TEXT NOT NULL DEFAULT '{}', PRIMARY KEY (project_id, manifest_hash, card_id)
        );
        CREATE TABLE meta_game_cards (
            game_player_id INTEGER NOT NULL, card_id INTEGER NOT NULL, copies_in_deck INTEGER NOT NULL DEFAULT 1,
            in_opening_hand INTEGER NOT NULL DEFAULT 0, mulligan_offered INTEGER NOT NULL DEFAULT 0,
            mulligan_kept INTEGER NOT NULL DEFAULT 0, drawn_count INTEGER NOT NULL DEFAULT 0,
            played_count INTEGER NOT NULL DEFAULT 0, first_turn_played INTEGER, lane_mask INTEGER NOT NULL DEFAULT 0,
            critic_play_wpa_sum REAL, critic_play_wpa_count INTEGER NOT NULL DEFAULT 0,
            critic_draw_wpa_sum REAL, critic_draw_wpa_count INTEGER NOT NULL DEFAULT 0,
            PRIMARY KEY (game_player_id, card_id)
        );
        CREATE TABLE meta_card_plays (
            id INTEGER PRIMARY KEY AUTOINCREMENT, game_player_id INTEGER NOT NULL, card_id INTEGER NOT NULL,
            turn INTEGER NOT NULL, lane INTEGER, lane_context TEXT, win_prob_before REAL, win_prob_after REAL
        );
        """
    )
    conn.commit()
    conn.close()

    db = Database(db_path)
    try:
        with db.read_connection() as rconn:
            cat_cols = {r["name"] for r in rconn.execute("PRAGMA table_info(meta_card_catalog)").fetchall()}
            gc_cols = {r["name"] for r in rconn.execute("PRAGMA table_info(meta_game_cards)").fetchall()}
            cp_cols = {r["name"] for r in rconn.execute("PRAGMA table_info(meta_card_plays)").fetchall()}
            assert {"is_unique", "continual_upgrade", "upgrade_type", "upgrade_requirement", "upgraded_text"} <= cat_cols
            assert {"upgrade_count", "max_upgrade_level", "first_upgrade_turn", "upgraded_played_count", "critic_upgrade_wpa_sum"} <= gc_cols
            assert "upgrade_level" in cp_cols
    finally:
        db.close()


def test_card_upgrade_value_full_pipeline(tmp_path: Path) -> None:
    url, server, thread = _start_server(tmp_path / "data")
    try:
        catalog_v1 = [
            {
                "card_key": "AnvilGolem",
                "display_name": "Anvil Golem",
                "mana_cost": 5,
                "faction": "Dwarven",
                "card_type": "Unit",
                "is_unique": False,
                "continual_upgrade": True,
                "upgrade_type": "Forge",
                "upgrade_requirement": "Forge (repeatable)",
                "text": "5/6 Golem",
                "upgraded_text": "+2/+2 per Forge across all copies",
            },
            {
                "card_key": "MicaLegendary",
                "display_name": "Mica, Anvil Bringer",
                "mana_cost": 6,
                "faction": "Dwarven",
                "card_type": "Unit",
                "is_unique": True,
                "continual_upgrade": False,
                "upgrade_type": "Forge",
                "upgrade_requirement": "Forge this copy",
                "text": "6/6 Unique Legendary",
                "upgraded_text": "8/8 Unique Legendary",
            },
            {
                "card_key": "AstosSelf",
                "display_name": "Astos, Blade Unending",
                "mana_cost": 5,
                "faction": "Heaven",
                "card_type": "Unit",
                "is_unique": True,
                "continual_upgrade": True,
                "upgrade_type": "Self",
                "upgrade_requirement": "Self-upgrades on death",
                "text": "5/4 Angel",
                "upgraded_text": "+2/+1 per death",
            },
            {
                "card_key": "TrapCannon",
                "display_name": "Trap Cannon",
                "mana_cost": 4,
                "faction": "Dwarven",
                "card_type": "Unit",
                "is_unique": False,
                "continual_upgrade": False,
                "upgrade_type": "Forge",
                "upgrade_requirement": "Forge in hand",
                "text": "4/3 Unit",
                "upgraded_text": "4/4 Unit (weak upgrade)",
            },
        ]
        catalog_v2 = [dict(c) for c in catalog_v1]
        catalog_v2[0]["upgraded_text"] = "+3/+3 per Forge across all copies"

        tl.log_card_catalog(
            catalog_v1, project="upg-meta", manifest_hash="u_v1", patch_label="v1", server_url=url
        )
        tl.log_card_catalog(
            catalog_v2, project="upg-meta", manifest_hash="u_v2", patch_label="v2", server_url=url
        )

        rng = random.Random(2026)
        now_ms = int(time.time() * 1000)
        games = []

        for i in range(220):
            rounds = rng.randint(5, 11)
            players = []
            strengths = []
            for seat in (0, 1):
                deck = {"AnvilGolem": 3, "MicaLegendary": 1, "AstosSelf": 1, "TrapCannon": 2}
                drawn = ["AnvilGolem", "MicaLegendary", "AstosSelf", "TrapCannon"]
                plays = []
                upgrades = []
                strength = 0.0

                # 1. AnvilGolem: Normal continual Forge card — high upgrade value, cashes in 2 copies!
                ag_lvl = rng.choices([0, 1, 2, 3], weights=[0.42, 0.28, 0.18, 0.12])[0]
                if ag_lvl > 0:
                    src = "HeavyHammer" if rng.random() < 0.6 else "RuneForge"
                    for lv in range(1, ag_lvl + 1):
                        upgrades.append(
                            {
                                "card": "AnvilGolem",
                                "turn": min(rounds, 1 + lv * 2),
                                "from_level": lv - 1,
                                "to_level": lv,
                                "upgrade_type": "Forge",
                                "source": src,
                                "win_prob_before": 0.50,
                                "win_prob_after": 0.56,
                            }
                        )
                    # 10% wasted upgrade (upgraded, never played)
                    if rng.random() >= 0.10:
                        t_p1 = min(rounds, 4)
                        plays.append(
                            {
                                "card": "AnvilGolem",
                                "turn": t_p1,
                                "lane": 1,
                                "upgrade_level": ag_lvl,
                                "win_prob_before": 0.50,
                                "win_prob_after": 0.52 + 0.04 * ag_lvl,
                            }
                        )
                        # Normal card global upgrade -> play 2nd upgraded copy 70% of the time!
                        if rng.random() < 0.70:
                            plays.append(
                                {
                                    "card": "AnvilGolem",
                                    "turn": min(rounds, t_p1 + 2),
                                    "lane": 2,
                                    "upgrade_level": ag_lvl,
                                    "win_prob_before": 0.55,
                                    "win_prob_after": 0.58 + 0.03 * ag_lvl,
                                }
                            )
                        strength += 0.55 * ag_lvl
                else:
                    plays.append(
                        {
                            "card": "AnvilGolem",
                            "turn": 4,
                            "lane": 1,
                            "upgrade_level": 0,
                            "win_prob_before": 0.50,
                            "win_prob_after": 0.51,
                        }
                    )

                # 2. MicaLegendary: Unique single-copy upgrade (max 1 upgraded play)
                mica_upg = rng.random() < 0.45
                if mica_upg:
                    upgrades.append(
                        {
                            "card": "MicaLegendary",
                            "turn": 3,
                            "from_level": 0,
                            "to_level": 1,
                            "upgrade_type": "Forge",
                            "source": "HeavyHammer",
                            "win_prob_before": 0.50,
                            "win_prob_after": 0.54,
                        }
                    )
                    if rng.random() >= 0.30:  # 30% wasted upgrade
                        plays.append(
                            {
                                "card": "MicaLegendary",
                                "turn": 5,
                                "lane": 0,
                                "upgrade_level": 1,
                                "win_prob_before": 0.50,
                                "win_prob_after": 0.57,
                            }
                        )
                        strength += 0.45
                else:
                    plays.append(
                        {
                            "card": "MicaLegendary",
                            "turn": 5,
                            "lane": 0,
                            "upgrade_level": 0,
                            "win_prob_before": 0.50,
                            "win_prob_after": 0.52,
                        }
                    )

                # 3. AstosSelf: Self-upgrading continual Unique card
                astos_lvl = rng.choices([0, 1, 2], weights=[0.50, 0.32, 0.18])[0]
                if astos_lvl > 0:
                    for lv in range(1, astos_lvl + 1):
                        upgrades.append(
                            {
                                "card": "AstosSelf",
                                "turn": min(rounds, 2 + lv * 2),
                                "from_level": lv - 1,
                                "to_level": lv,
                                "upgrade_type": "Self",
                                "source": "Self",
                                "is_self_upgrade": True,
                                "win_prob_before": 0.50,
                                "win_prob_after": 0.55,
                            }
                        )
                    plays.append(
                        {
                            "card": "AstosSelf",
                            "turn": min(rounds, 5 + astos_lvl),
                            "lane": 2,
                            "upgrade_level": astos_lvl,
                            "win_prob_before": 0.50,
                            "win_prob_after": 0.53 + 0.03 * astos_lvl,
                        }
                    )
                    strength += 0.35 * astos_lvl
                else:
                    plays.append(
                        {
                            "card": "AstosSelf",
                            "turn": 4,
                            "lane": 2,
                            "upgrade_level": 0,
                            "win_prob_before": 0.50,
                            "win_prob_after": 0.51,
                        }
                    )

                # 4. TrapCannon: weak upgrade target (negative lift)
                tc_upg = rng.random() < 0.40
                if tc_upg:
                    upgrades.append(
                        {
                            "card": "TrapCannon",
                            "turn": 3,
                            "from_level": 0,
                            "to_level": 1,
                            "upgrade_type": "Forge",
                            "source": "RuneForge",
                            "win_prob_before": 0.50,
                            "win_prob_after": 0.49,
                        }
                    )
                    plays.append(
                        {
                            "card": "TrapCannon",
                            "turn": 4,
                            "lane": 3,
                            "upgrade_level": 1,
                            "win_prob_before": 0.50,
                            "win_prob_after": 0.49,
                        }
                    )
                    strength -= 0.35
                else:
                    plays.append(
                        {
                            "card": "TrapCannon",
                            "turn": 4,
                            "lane": 3,
                            "upgrade_level": 0,
                            "win_prob_before": 0.50,
                            "win_prob_after": 0.51,
                        }
                    )

                strengths.append(strength)
                players.append(
                    {
                        "seat": seat,
                        "player_key": f"Agent_{seat}",
                        "actor_type": "ai",
                        "rating": 1700.0,
                        "deck_name": "Forge_Test",
                        "deck": deck,
                        "drawn": {c: 1 for c in drawn},
                        "plays": plays,
                        "upgrades": upgrades,
                    }
                )

            p0_p = 1.0 / (1.0 + math.exp(-(strengths[0] - strengths[1])))
            p0_won = rng.random() < p0_p
            players[0]["outcome_score"] = 1.0 if p0_won else 0.0
            players[0]["rank"] = 1 if p0_won else 2
            players[1]["outcome_score"] = 0.0 if p0_won else 1.0
            players[1]["rank"] = 2 if p0_won else 1

            games.append(
                {
                    "source_key": f"upg_g:{i}",
                    "source": "league",
                    "manifest_hash": "u_v1" if i < 110 else "u_v2",
                    "rounds": rounds,
                    "played_at": now_ms - (2 - (i % 3)) * 86_400_000,
                    "critic_perspective": "reference_public",
                    "players": players,
                }
            )

        ing = tl.log_meta_games(games, project="upg-meta", server_url=url)
        assert ing["inserted"] == 220

        with httpx.Client(base_url=url) as client:
            # 1. Filters include upgrade_types and total_upgrade_games
            f_res = client.get("/api/meta/filters", params={"project": "upg-meta"}).json()
            assert f_res["total_upgrade_games"] == 220
            assert set(f_res["upgrade_types"]) == {"Forge", "Self"}

            # 2. Upgrades overview ranks AnvilGolem at top and TrapCannon negative
            ov = client.get(
                "/api/meta/upgrades/overview",
                params={"project": "upg-meta", "manifest_hash": "all", "min_games": 5},
            ).json()
            assert ov["kpis"]["upgrade_games"] == 220
            assert len(ov["upgrades"]) == 4
            by_key = {u["card_key"]: u for u in ov["upgrades"]}

            ag = by_key["AnvilGolem"]
            assert ag["is_unique"] is False
            assert ag["continual_upgrade"] is True
            assert ag["max_upgrade_level_seen"] == 3
            assert ag["upgrade_wpa"] is not None and ag["upgrade_wpa"] > 0.10
            assert ag["survival_upgrade_wpa"] is not None and ag["survival_upgrade_wpa"] > 0.05
            assert ag["upgrade_impact"] is not None and ag["upgrade_impact"] > 0.05
            assert ag["critic_play_wpa_delta"] is not None and ag["critic_play_wpa_delta"] > 0.04
            assert ag["critic_upgrade_event_wpa"] is not None and abs(ag["critic_upgrade_event_wpa"] - 0.06) < 1e-5
            # Normal card cashes in > 1.2 upgraded copies per upgraded game!
            assert ag["copies_cashed_in"] > 1.2
            assert ag["wasted_upgrade_rate"] is not None and ag["wasted_upgrade_rate"] > 0.0
            # Tier scaling has Base, +1, +2, +3 with increasing WR vs Base
            tier_map = {t["tier"]: t for t in ag["tiers"]}
            assert set(tier_map.keys()) == {0, 1, 2, 3}
            assert tier_map[3]["wr_vs_base"] > tier_map[1]["wr_vs_base"] > 0.0
            assert tier_map[2]["marginal_wr_delta"] is not None

            # Unique card checks
            mica = by_key["MicaLegendary"]
            assert mica["is_unique"] is True
            assert mica["copies_cashed_in"] <= 1.0
            assert mica["wasted_upgrade_rate"] > 0.15

            # Self-upgrading card checks
            astos = by_key["AstosSelf"]
            assert astos["is_self_upgrading"] is True
            assert astos["self_upgrade_share"] == 1.0

            # Trap cannon has negative Upgrade WPA and negative Ridge upgrade_impact
            tc = by_key["TrapCannon"]
            assert tc["upgrade_wpa"] < 0.0
            assert tc["upgrade_impact"] < 0.0

            # 3. Scope & Type filters on /api/meta/upgrades/overview
            unique_only = client.get(
                "/api/meta/upgrades/overview",
                params={"project": "upg-meta", "manifest_hash": "all", "upgrade_scope": "unique", "min_games": 0},
            ).json()
            assert {u["card_key"] for u in unique_only["upgrades"]} == {"MicaLegendary", "AstosSelf"}

            normal_only = client.get(
                "/api/meta/upgrades/overview",
                params={"project": "upg-meta", "manifest_hash": "all", "upgrade_scope": "normal", "min_games": 0},
            ).json()
            assert {u["card_key"] for u in normal_only["upgrades"]} == {"AnvilGolem", "TrapCannon"}

            self_only = client.get(
                "/api/meta/upgrades/overview",
                params={"project": "upg-meta", "manifest_hash": "all", "upgrade_scope": "self", "min_games": 0},
            ).json()
            assert [u["card_key"] for u in self_only["upgrades"]] == ["AstosSelf"]

            forge_only = client.get(
                "/api/meta/upgrades/overview",
                params={"project": "upg-meta", "manifest_hash": "all", "upgrade_type": "Forge", "min_games": 0},
            ).json()
            assert {u["card_key"] for u in forge_only["upgrades"]} == {"AnvilGolem", "MicaLegendary", "TrapCannon"}

            # 4. Card Dossier embeds full upgrade breakdown, sources, and timing curve
            det = client.get(
                "/api/meta/cards/AnvilGolem",
                params={"project": "upg-meta", "manifest_hash": "all"},
            ).json()
            assert det["upgrades"] is not None
            assert len(det["upgrades"]["tiers"]) == 4
            assert len(det["upgrades"]["sources"]) == 2
            assert {s["source"] for s in det["upgrades"]["sources"]} == {"HeavyHammer", "RuneForge"}
            assert len(det["upgrades"]["upgrade_turn_curve"]) > 0

            # 5. Patch Diff tracks upgraded_text changes
            pdiff = client.get(
                "/api/meta/patch-diff",
                params={"project": "upg-meta", "manifest_a": "u_v1", "manifest_b": "u_v2"},
            ).json()
            ag_diff = next(d for d in pdiff["diffs"] if d["card_key"] == "AnvilGolem")
            changed_fields = {c["field"] for c in ag_diff["catalog_changes"]}
            assert "upgraded_text" in changed_fields

            # 6. CSV & JSON exports work
            csv_res = client.get(
                "/api/meta/upgrades/export",
                params={"project": "upg-meta", "manifest_hash": "all", "format": "csv", "min_games": 0},
            )
            assert csv_res.status_code == 200
            rows = list(csv.DictReader(io.StringIO(csv_res.text)))
            assert len(rows) == 4
            assert "survival_upgrade_wpa" in rows[0]
            assert "copies_cashed_in" in rows[0]
            assert "wasted_upgrade_rate" in rows[0]
    finally:
        server.should_exit = True
        thread.join(timeout=5.0)
