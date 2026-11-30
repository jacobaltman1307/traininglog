"""Comprehensive tests for Artifact Meta analytics, Dual Unlock WPA, Joint Ridge Impact, Loadouts, and Bidirectional Card<->Artifact Synergy."""

from __future__ import annotations

import csv
import io
import math
import random
import socket
import threading
import time
from pathlib import Path

import httpx
import uvicorn

import traininglog as tl
from traininglog.server.app import create_app
from traininglog.server.config import ServerConfig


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


def _build_artifact_catalog(manifest: str) -> list[dict]:
    hammer_amt = 5 if manifest == "m_v1" else 4
    solar_val = 1 if manifest == "m_v1" else 2
    return [
        {
            "artifact_key": "HeavyHammer",
            "display_name": "Heavy Hammer",
            "level": 1,
            "domain": "Dwarven",
            "unlock_text": "Unlocked by default",
            "ability_value": 1,
            "numeric_id": 201,
            "text": "End of round 1 and round 5: Forge a random card in your hand",
        },
        {
            "artifact_key": "PictureBook",
            "display_name": "Picture Book",
            "level": 1,
            "domain": "Universal",
            "unlock_text": "Unlocked by default",
            "ability_value": 2,
            "numeric_id": 204,
            "text": "End of round 1: Draw 2",
        },
        {
            "artifact_key": "InsuranceCard",
            "display_name": "Insurance Card",
            "level": 1,
            "domain": "Universal",
            "unlock_text": "Unlocked by default",
            "ability_value": 2,
            "numeric_id": 205,
            "text": "When you play a 3 cost card, heal 2",
        },
        {
            "artifact_key": "BlacksmithsLedger",
            "display_name": "Blacksmith's Ledger",
            "level": 2,
            "domain": "Dwarven",
            "unlock_event": "EventForge",
            "unlock_amount": 2,
            "unlock_scope": "Turn",
            "prerequisites": [1],
            "unlock_text": "Forge 2 times in a turn",
            "ability_value": 1,
            "numeric_id": 202,
            "text": "The second time you Forge in a turn, draw 1 card",
        },
        {
            "artifact_key": "HammerOfTheForge",
            "display_name": "Hammer of the Forge",
            "level": 3,
            "domain": "Dwarven",
            "unlock_event": "EventForge",
            "unlock_amount": hammer_amt,
            "unlock_scope": "Game",
            "prerequisites": [1, 2],
            "unlock_text": f"Forge {hammer_amt} times",
            "ability_value": 2,
            "numeric_id": 203,
            "text": "Whenever you Forge, deal 2 damage to a random enemy",
        },
        {
            "artifact_key": "BookOfLife",
            "display_name": "Book of Life",
            "level": 2,
            "domain": "Heaven",
            "unlock_event": "eventUnitDied",
            "unlock_amount": 4,
            "unlock_scope": "Game",
            "prerequisites": [1],
            "unlock_text": "Have 4 units you control die",
            "ability_value": 1,
            "ability_value_aux": 1,
            "numeric_id": 207,
            "text": "When you play an Angel, buff another random unit +1/+1",
        },
        {
            "artifact_key": "SolarArtillery",
            "display_name": "Solar Artillery",
            "level": 3,
            "domain": "Heaven",
            "unlock_event": "eventRoundEnd",
            "unlock_amount": 10,
            "unlock_scope": "Game",
            "prerequisites": [1, 2],
            "unlock_text": "After Round 10",
            "ability_value": solar_val,
            "numeric_id": 206,
            "text": f"After Combat: deal {solar_val} damage to opponent per unit",
        },
    ]


def test_artifact_catalog_and_full_analytics_pipeline(tmp_path: Path) -> None:
    url, server, thread = _start_server(tmp_path / "data")
    try:
        res_c1 = tl.log_artifact_catalog(
            _build_artifact_catalog("m_v1"),
            project="art-meta",
            manifest_hash="m_v1",
            patch_label="v1.0",
            server_url=url,
        )
        assert res_c1["upserted"] == 7

        res_c2 = tl.log_card_catalog(
            [
                {"card_key": "RuneForge", "display_name": "Rune Forge", "mana_cost": 3, "faction": "Dwarven", "card_type": "Spell"},
                {"card_key": "IronGuard", "display_name": "Iron Guard", "mana_cost": 2, "faction": "Dwarven", "card_type": "Unit"},
                {"card_key": "SkyAngel", "display_name": "Sky Angel", "mana_cost": 3, "faction": "Heaven", "card_type": "Unit"},
                {"card_key": "HolyMace", "display_name": "Holy Mace", "mana_cost": 2, "faction": "Heaven", "card_type": "Spell"},
            ],
            artifacts=_build_artifact_catalog("m_v2"),
            project="art-meta",
            manifest_hash="m_v2",
            patch_label="v1.1",
            server_url=url,
        )
        assert res_c2["upserted"] == 4
        assert res_c2["artifacts_upserted"] == 7

        rng = random.Random(1337)
        now_ms = int(time.time() * 1000)
        day_ms = 86_400_000

        def make_games(mhash: str, count: int, day_start: int) -> list[dict]:
            out = []
            for i in range(count):
                rounds = rng.randint(5, 13)
                players = []
                scores_raw = []
                for seat in (0, 1):
                    is_dwarf = (i + seat) % 2 == 0
                    if is_dwarf:
                        deck = {"RuneForge": 2, "IronGuard": 2, "HolyMace": 2}
                        drawn = ["IronGuard"] + (["RuneForge"] if rng.random() < 0.65 else ["HolyMace"])
                        l1 = "HeavyHammer" if rng.random() < 0.55 else "PictureBook"
                        has_forge_card = "RuneForge" in drawn
                        # RuneForge strongly enables BlacksmithsLedger & HammerOfTheForge!
                        l2_un = rounds >= 4 and rng.random() < (0.85 if has_forge_card else 0.25)
                        l2_r = rng.randint(3, min(rounds, 6)) if l2_un else None
                        l3_target = 5 if mhash == "m_v1" else 4
                        l3_un = l2_un and rounds >= 6 and rng.random() < (0.78 if has_forge_card else 0.20)
                        l3_r = rng.randint(max(l2_r or 5, 5), min(rounds, 9)) if l3_un else None

                        strength = 0.0
                        if l1 == "HeavyHammer":
                            strength += 0.35
                        if l2_un:
                            strength += 0.45
                        if l3_un:
                            strength += 0.85
                        if has_forge_card and l1 == "HeavyHammer":
                            strength += 0.40

                        arts = [
                            {
                                "ArtifactID": l1,  # Go-style key test
                                "slot": 0,
                                "Level": 1,
                                "IsUnlocked": True,
                                "trigger_count": 2 if (l1 == "HeavyHammer" and rounds >= 5) else 1,
                                "trigger_events": [
                                    {"round": 1, "turn": 1, "ability": l1, "win_prob_before": 0.50, "win_prob_after": 0.54},
                                ],
                            },
                            {
                                "artifact_key": "BlacksmithsLedger",
                                "slot": 1,
                                "level": 2,
                                "unlocked": l2_un,
                                "unlock_round": l2_r,
                                "final_progress": 2 if l2_un else 1,
                                "unlock_target": 2,
                                "trigger_count": 2 if l2_un else 0,
                                "unlock_win_prob_before": 0.50 if l2_un else None,
                                "unlock_win_prob_after": 0.57 if l2_un else None,
                            },
                            {
                                "artifact_key": "HammerOfTheForge",
                                "slot": 2,
                                "level": 3,
                                "unlocked": l3_un,
                                "unlock_round": l3_r,
                                "final_progress": l3_target if l3_un else (l3_target - 1),
                                "unlock_target": l3_target,
                                "trigger_count": 3 if l3_un else 0,
                                "unlock_win_prob_before": 0.52 if l3_un else None,
                                "unlock_win_prob_after": 0.64 if l3_un else None,
                            },
                        ]
                        dname = "Dwarven_Forge"
                    else:
                        deck = {"SkyAngel": 2, "HolyMace": 2, "IronGuard": 2}
                        drawn = ["HolyMace"] + (["SkyAngel"] if rng.random() < 0.65 else ["IronGuard"])
                        l1 = "InsuranceCard" if rng.random() < 0.50 else "PictureBook"
                        has_angel = "SkyAngel" in drawn
                        l2_un = rounds >= 5 and rng.random() < (0.80 if has_angel else 0.30)
                        l2_r = rng.randint(4, min(rounds, 7)) if l2_un else None
                        # SolarArtillery unlocks strictly after Round 10 (if L2 unlocked)
                        l3_un = l2_un and rounds >= 10
                        l3_r = 10 if l3_un else None

                        strength = 0.0
                        if l1 == "PictureBook":
                            strength += 0.20
                        if l2_un:
                            strength += 0.35
                        if l3_un:
                            strength += 0.70 if mhash == "m_v1" else 1.15

                        arts = [
                            {
                                "artifact_key": l1,
                                "slot": 0,
                                "level": 1,
                                "unlocked": True,
                                "trigger_count": 2 if (l1 == "InsuranceCard" and has_angel) else 1,
                                "trigger_events": [
                                    {"round": 2, "turn": 2, "ability": l1, "win_prob_before": 0.48, "win_prob_after": 0.51},
                                ],
                            },
                            {
                                "artifact_key": "BookOfLife",
                                "slot": 1,
                                "level": 2,
                                "unlocked": l2_un,
                                "unlock_round": l2_r,
                                "final_progress": 4 if l2_un else 3,
                                "unlock_target": 4,
                                "trigger_count": 2 if l2_un else 0,
                                "unlock_win_prob_before": 0.49 if l2_un else None,
                                "unlock_win_prob_after": 0.55 if l2_un else None,
                            },
                            {
                                "artifact_key": "SolarArtillery",
                                "slot": 2,
                                "level": 3,
                                "unlocked": l3_un,
                                "unlock_round": l3_r,
                                "final_progress": 10 if l3_un else min(9, rounds),
                                "unlock_target": 10,
                                "trigger_count": max(1, rounds - 9) if l3_un else 0,
                                "unlock_win_prob_before": 0.50 if l3_un else None,
                                "unlock_win_prob_after": 0.61 if l3_un else None,
                            },
                        ]
                        dname = "Heaven_Angels"

                    scores_raw.append(strength)
                    players.append(
                        {
                            "seat": seat,
                            "player_key": f"Agent_{seat}",
                            "actor_type": "ai",
                            "rating": 1650.0,
                            "deck_name": dname,
                            "deck": deck,
                            "drawn": {c: 1 for c in drawn},
                            "plays": [{"card": drawn[0], "turn": 2, "lane": 1}],
                            "artifacts": arts,
                        }
                    )

                p0_win_p = 1.0 / (1.0 + math.exp(-(scores_raw[0] - scores_raw[1])))
                p0_won = rng.random() < p0_win_p
                players[0]["outcome_score"] = 1.0 if p0_won else 0.0
                players[0]["rank"] = 1 if p0_won else 2
                players[1]["outcome_score"] = 0.0 if p0_won else 1.0
                players[1]["rank"] = 2 if p0_won else 1

                out.append(
                    {
                        "source_key": f"art_g:{mhash}:{i}",
                        "source": "league",
                        "manifest_hash": mhash,
                        "rounds": rounds,
                        "played_at": now_ms - (day_start - (i % 3)) * day_ms,
                        "critic_perspective": "reference_public",
                        "players": players,
                    }
                )
            return out

        ing1 = tl.log_meta_games(make_games("m_v1", 120, 5), project="art-meta", server_url=url)
        ing2 = tl.log_meta_games(make_games("m_v2", 120, 2), project="art-meta", server_url=url)
        assert ing1["inserted"] == 120
        assert ing2["inserted"] == 120

        with httpx.Client(base_url=url) as client:
            # 1. Filters include artifact domains, levels, and total_artifact_games
            f_res = client.get("/api/meta/filters", params={"project": "art-meta"}).json()
            assert f_res["total_artifact_games"] == 240
            assert set(f_res["artifact_domains"]) == {"Dwarven", "Heaven", "Universal"}
            assert f_res["artifact_levels"] == [1, 2, 3]

            # 2. Artifacts Overview + Level/Domain filtering
            ov = client.get(
                "/api/meta/artifacts/overview",
                params={"project": "art-meta", "manifest_hash": "all", "min_games": 5},
            ).json()
            assert ov["kpis"]["games"] == 240
            assert len(ov["artifacts"]) == 7
            by_key = {a["artifact_key"]: a for a in ov["artifacts"]}

            # L1 auto-unlocked checks
            hh = by_key["HeavyHammer"]
            assert hh["level"] == 1
            assert hh["unlock_rate"] == 1.0
            assert hh["unlock_wpa"] is None
            assert hh["survival_unlock_wpa"] is None
            assert hh["critic_trigger_wpa"] is not None and hh["critic_trigger_wpa"] > 0.02
            assert hh["isolated_impact"] is not None

            # L3 unlock WPA, Survival-Adjusted WPA, Critic Unlock WPA, Ridge Unlock β, and Prerequisite diagnostics
            hotf = by_key["HammerOfTheForge"]
            assert hotf["level"] == 3
            assert 0.0 < hotf["unlock_rate"] < 1.0
            assert hotf["unlock_wpa"] is not None and hotf["unlock_wpa"] > 0.05
            assert hotf["survival_unlock_wpa"] is not None and hotf["survival_unlock_wpa"] > 0.0
            assert hotf["critic_unlock_wpa"] is not None and abs(hotf["critic_unlock_wpa"] - 0.12) < 1e-6
            assert hotf["unlock_impact"] is not None and hotf["unlock_impact"] > 0.0
            assert hotf["near_miss_rate"] is not None and hotf["near_miss_rate"] > 0.8
            assert hotf["prereq_blocked_games"] > 0
            assert hotf["unlock_rate_given_prereq"] is not None
            assert hotf["unlock_rate_given_prereq"] > hotf["unlock_rate"]

            # SolarArtillery survival-adjusted WPA specifically checks rounds >= 10
            sa = by_key["SolarArtillery"]
            assert sa["median_unlock_round"] == 10.0
            assert sa["survival_eligible_games"] > 0
            assert sa["survival_unlock_wpa"] is not None

            # Filter by level=3 and domain=Dwarven
            ov_l3 = client.get(
                "/api/meta/artifacts/overview",
                params={"project": "art-meta", "manifest_hash": "all", "artifact_level": 3, "domain": "Dwarven"},
            ).json()
            assert [a["artifact_key"] for a in ov_l3["artifacts"]] == ["HammerOfTheForge"]

            # 3. Artifact Dossier + Bidirectional Card<->Artifact Synergy + Unlock Enablers
            det = client.get(
                "/api/meta/artifacts/HammerOfTheForge",
                params={"project": "art-meta", "manifest_hash": "all"},
            ).json()
            assert det["artifact"]["artifact_key"] == "HammerOfTheForge"
            assert det["funnel"]["equipped"] == 240
            assert len(det["unlock_round_curve"]) > 0
            assert len(det["unlock_enablers"]) > 0
            assert det["unlock_enablers"][0]["card_key"] == "RuneForge"
            assert det["unlock_enablers"][0]["unlock_rate_lift"] > 0.10

            # Card Dossier also exposes Artifact Synergies!
            card_det = client.get(
                "/api/meta/cards/RuneForge",
                params={"project": "art-meta", "manifest_hash": "all"},
            ).json()
            assert len(card_det["artifact_synergies"]) > 0
            art_syn_keys = {a["artifact_key"] for a in card_det["artifact_synergies"]}
            assert "HammerOfTheForge" in art_syn_keys

            # Global card_artifact synergy works on both /api/meta/synergies and /api/meta/artifacts/synergies
            syn_c = client.get(
                "/api/meta/synergies",
                params={"project": "art-meta", "manifest_hash": "all", "level": "card_artifact"},
            ).json()
            assert len(syn_c["positive"]) > 0
            syn_a = client.get(
                "/api/meta/artifacts/synergies",
                params={"project": "art-meta", "manifest_hash": "all", "level": "artifact_pair"},
            ).json()
            assert len(syn_a["positive"]) > 0
            syn_ctr = client.get(
                "/api/meta/artifacts/synergies",
                params={"project": "art-meta", "manifest_hash": "all", "level": "artifact_counters"},
            ).json()
            assert len(syn_ctr["positive"]) > 0

            # 4. Loadouts + Matchups
            lo_res = client.get(
                "/api/meta/artifacts/loadouts",
                params={"project": "art-meta", "manifest_hash": "all", "min_games": 5},
            ).json()
            assert len(lo_res["loadouts"]) >= 4
            assert len(lo_res["matchups"]) > 0
            first_lo = lo_res["loadouts"][0]
            assert len(first_lo["artifacts"]) == 3
            assert first_lo["l2_unlock_rate"] is not None
            assert first_lo["l3_unlock_rate"] is not None

            # 5. Artifact Patch Diff & Trends
            pdiff = client.get(
                "/api/meta/artifacts/patch-diff",
                params={"project": "art-meta", "manifest_a": "m_v1", "manifest_b": "m_v2"},
            ).json()
            diff_map = {d["artifact_key"]: d for d in pdiff["diffs"]}
            hotf_changes = {c["field"]: (c["old"], c["new"]) for c in diff_map["HammerOfTheForge"]["catalog_changes"]}
            assert hotf_changes["unlock_amount"] == (5, 4)
            sa_changes = {c["field"]: (c["old"], c["new"]) for c in diff_map["SolarArtillery"]["catalog_changes"]}
            assert sa_changes["ability_value"] == (1, 2)

            tr = client.get(
                "/api/meta/artifacts/trends",
                params={"project": "art-meta", "manifest_hash": "all"},
            ).json()
            assert len(tr["trends"]) > 0

            # 6. CSV & JSON Exports (Artifacts & Loadouts)
            csv_art = client.get(
                "/api/meta/artifacts/export",
                params={"project": "art-meta", "manifest_hash": "all", "kind": "artifacts", "format": "csv"},
            )
            assert csv_art.status_code == 200
            rows = list(csv.DictReader(io.StringIO(csv_art.text)))
            assert len(rows) == 7
            assert "survival_unlock_wpa" in rows[0]
            assert "unlock_impact" in rows[0]

            csv_lo = client.get(
                "/api/meta/artifacts/export",
                params={"project": "art-meta", "manifest_hash": "all", "kind": "loadouts", "format": "csv"},
            )
            assert csv_lo.status_code == 200
            lo_rows = list(csv.DictReader(io.StringIO(csv_lo.text)))
            assert len(lo_rows) >= 4

            # 7. Missing artifact returns 404
            r404 = client.get("/api/meta/artifacts/DoesNotExist", params={"project": "art-meta"})
            assert r404.status_code == 404
    finally:
        server.should_exit = True
        thread.join(timeout=5.0)


def test_artifact_triggers_pruning_and_mirror_exclusion(tmp_path: Path) -> None:
    url, server, thread = _start_server(tmp_path / "data")
    try:
        old_ts = int(time.time() * 1000) - 120 * 86_400_000
        games = [
            # Mirror game where both players unlock BlacksmithsLedger
            {
                "source_key": "mirror_1",
                "source": "league",
                "manifest_hash": "m1",
                "rounds": 8,
                "played_at": old_ts,
                "players": [
                    {
                        "seat": 0,
                        "player_key": "A",
                        "outcome_score": 1.0,
                        "deck": {"CardA": 2},
                        "drawn": {"CardA": 1},
                        "artifacts": [
                            {"artifact_key": "HeavyHammer", "level": 1, "unlocked": True, "trigger_events": [{"round": 1, "win_prob_before": 0.5, "win_prob_after": 0.55}]},
                            {"artifact_key": "BlacksmithsLedger", "level": 2, "unlocked": True, "unlock_round": 4},
                        ],
                    },
                    {
                        "seat": 1,
                        "player_key": "B",
                        "outcome_score": 0.0,
                        "deck": {"CardA": 2},
                        "drawn": {"CardA": 1},
                        "artifacts": [
                            {"artifact_key": "HeavyHammer", "level": 1, "unlocked": True},
                            {"artifact_key": "BlacksmithsLedger", "level": 2, "unlocked": True, "unlock_round": 5},
                        ],
                    },
                ],
            },
            # Non-mirror game where only seat 0 equips and wins with BlacksmithsLedger
            {
                "source_key": "nonmirror_1",
                "source": "league",
                "manifest_hash": "m1",
                "rounds": 7,
                "played_at": old_ts,
                "players": [
                    {
                        "seat": 0,
                        "player_key": "A",
                        "outcome_score": 1.0,
                        "deck": {"CardA": 2},
                        "drawn": {"CardA": 1},
                        "artifacts": [
                            {"artifact_key": "HeavyHammer", "level": 1, "unlocked": True},
                            {"artifact_key": "BlacksmithsLedger", "level": 2, "unlocked": True, "unlock_round": 4},
                        ],
                    },
                    {
                        "seat": 1,
                        "player_key": "B",
                        "outcome_score": 0.0,
                        "deck": {"CardB": 2},
                        "drawn": {"CardB": 1},
                        "artifacts": [
                            {"artifact_key": "PictureBook", "level": 1, "unlocked": True},
                            {"artifact_key": "BookOfLife", "level": 2, "unlocked": False, "final_progress": 2, "unlock_target": 4},
                        ],
                    },
                ],
            },
        ]
        res = tl.log_meta_games(games, project="art-mirror", server_url=url)
        assert res["inserted"] == 2

        with httpx.Client(base_url=url) as client:
            ov_all = client.get(
                "/api/meta/artifacts/overview",
                params={"project": "art-mirror", "min_games": 0, "exclude_mirrors": "false"},
            ).json()
            ov_nm = client.get(
                "/api/meta/artifacts/overview",
                params={"project": "art-mirror", "min_games": 0, "exclude_mirrors": "true"},
            ).json()
            bl_all = next(a for a in ov_all["artifacts"] if a["artifact_key"] == "BlacksmithsLedger")
            bl_nm = next(a for a in ov_nm["artifacts"] if a["artifact_key"] == "BlacksmithsLedger")
            # With mirror: 2 wins / 3 equipped = 0.6667; without mirror: 1 win / 1 = 1.0
            assert abs(bl_all["equipped_wr"] - (2.0 / 3.0)) < 1e-6
            assert abs(bl_nm["equipped_wr"] - 1.0) < 1e-6
    finally:
        server.should_exit = True
        thread.join(timeout=5.0)
