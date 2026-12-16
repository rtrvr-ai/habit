"""End-to-end verification suite for Habit v0.4 Spatial CAD/Physics, SADL Surrogate, GPT-6.3 Astra Watch+Listen & 3D Studio."""

from __future__ import annotations

import io
import json
import urllib.request
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path
from unittest.mock import patch

import pytest

from habit.astra_multimodal import (
    AcousticProsodySignal,
    DeicticViewportPin,
    MultimodalWatchListenInput,
    compile_watch_listen_critique,
    create_astra_webrtc_realtime_answer,
)
from habit.cli import main
from habit.receipts import verify_receipt
from habit.sadl_surrogate import (
    ConformalSurrogatePhysicsRouter,
    SADLNeuralSurrogate,
    SADLSurrogateConfig,
    ablate_sadl_collapse,
    compute_f_exc,
)
from habit.security import SecurityViolationError
from habit.spatial_cad import (
    build_spatial_assembly,
    evaluate_physical_design,
    export_binary_stl,
    export_engineering_drawing_svg,
    export_glb_binary,
    export_iso_step,
)
from habit.spatial_ui_assets import render_spatial_studio_html
from habit.spatial_verifier import (
    PublicSpatialTask,
    SealedSpatialVault,
    export_spatial_harbor_package,
    export_spatial_harbor_zip_bytes,
    run_coupled_multi_agent_campaign,
    verify_spatial_harbor_package,
    verify_spatial_submission,
)
from habit.ui_server import HabitArenaUIServer


def test_spatial_cad_manifold_proxy_trap_and_exporters() -> None:
    for aid in ("cx5_aero_vehicle", "axial_crash_can", "cantilever_actuator_bracket"):
        asm = build_spatial_assembly(aid)
        assert asm.topology.is_watertight_manifold is True
        assert asm.topology.boundary_edge_count == 0
        assert asm.topology.non_manifold_edge_count == 0
        assert asm.topology.volume_mm3 > 0.0
        assert asm.physics.physics_feasible is True

    # Reproduce Mazda x OpenAI Local Proxy Trap on CX-5 (front nose improves >15%, whole-car Cd worsens!)
    proxy_ev = evaluate_physical_design(
        "cx5_aero_vehicle",
        {
            "grille_rake_deg": 21.5,
            "hood_lip_drop_mm": 35.0,
            "air_dam_depth_mm": 62.0,
            "front_corner_radius_mm": 195.0,
        },
    )
    assert proxy_ev.local_proxy_improvement_pct > 15.0
    assert proxy_ev.improvement_pct < 0.0
    assert proxy_ev.local_proxy_trap_triggered is True

    car = build_spatial_assembly("cx5_aero_vehicle")
    assert len(car.streamlines) >= 7

    step_str = export_iso_step(car)
    assert step_str.startswith("ISO-10303-21;")
    assert "CLOSED_SHELL" in step_str and "END-ISO-10303-21;" in step_str

    glb_bytes = export_glb_binary(car)
    assert glb_bytes[:4] == b"glTF"
    assert b"zone_nose" in glb_bytes and b"zone_spoiler" in glb_bytes

    stl_bytes = export_binary_stl(car)
    assert len(stl_bytes) == 84 + 50 * car.topology.face_count

    svg_str = export_engineering_drawing_svg(car)
    ET.fromstring(svg_str)


def test_sadl_collapse_ablation_and_conformal_router() -> None:
    # Build synthetic quadratic/coupled physical design dataset
    xs: list[list[float]] = []
    ys: list[float] = []
    for i in range(45):
        x = [((i * 7 + j * 13) % 29) / 14.0 - 1.0 for j in range(8)]
        y = 0.31 + 0.04 * x[0] - 0.03 * x[1] + 0.025 * x[2] * x[3] + 0.02 * (x[4] ** 2)
        xs.append(x)
        ys.append(y)

    ablation = ablate_sadl_collapse(xs[:34], ys[:34], val_xs=xs[34:], val_ys=ys[34:], seed=42)
    assert ablation["initial_f_exc_h"] < 0.02
    assert ablation["no_sadl_10ep"]["f_exc_h"] < 0.05
    assert ablation["no_sadl_10ep"]["f_exc_z"] > 0.75  # Projector BN hides collapse!
    assert ablation["with_sadl_1ep"]["f_exc_h"] > 0.85
    assert ablation["with_sadl_1ep"]["val_mae"] < ablation["no_sadl_10ep"]["val_mae"]
    assert ablation["collapse_eliminated"] is True

    surr = SADLNeuralSurrogate(SADLSurrogateConfig(input_dim=8, use_sadl=True, seed=42))
    surr.fit(xs[:34], ys[:34], epochs=2)
    assert compute_f_exc([surr.encode(x) for x in xs[:10]]) > 0.80

    router = ConformalSurrogatePhysicsRouter(
        surrogate=surr,
        target_risk_alpha=0.12,
        hack_discrepancy_threshold=0.02,
        minimize_objective=True,
    )

    # 1. OOD adversarial candidate where true physics spikes poorly
    ood_x = [4.5, -4.2, 3.8, -3.5, 4.0, 3.9, -4.1, 4.2]
    ood_step = router.evaluate_candidate(ood_x, lambda _v: 0.95)
    assert ood_step.route == "exact_physics_oracle"
    assert ood_step.surrogate_hack_caught is True

    # 2. Interior candidates close to training distribution should offload to fast surrogate
    for x in xs[2:14]:
        router.evaluate_candidate(x, lambda _v: 0.31)
    summary = router.summary()
    assert summary["hacks_intercepted"] >= 1
    assert summary["surrogate_calls"] >= 1


def test_astra_watch_listen_deictic_barge_in_and_responses_mock() -> None:
    inp = MultimodalWatchListenInput(
        assembly_id="axial_crash_can",
        transcript=(
            "Hold on! Add progressive trigger beads here to double energy, keep peak force under 82 kN, "
            "mass under 410g, wall thickness at least 1.8mm, and don't touch the M8 flange bolts."
        ),
        pins=[
            DeicticViewportPin(
                pin_id="p1",
                timestamp_ms=750,
                zone_id="zone_trigger_beads",
                point_mm=(48.0, 45.0, 0.0),
                spoken_cue="trigger beads here",
            ),
            DeicticViewportPin(
                pin_id="p2",
                timestamp_ms=2100,
                zone_id="zone_flange_mount",
                point_mm=(5.0, 62.0, 0.0),
                spoken_cue="don't touch the M8 flange",
            ),
        ],
        viewport_frames_b64=["iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII="],
        audio_b64="UklGRiQAAABXQVZFZm10IBAAAAABAAEARKwAAIhYAQACABAAZGF0YQAAAAA=",
        audio_format="wav",
        prosody=AcousticProsodySignal(duration_ms=3400, peak_rms=0.61, hesitation_count=1),
    )

    det_crit = compile_watch_listen_critique(inp, api_key="", prefer_codex_cli=False)
    assert det_crit.provider_used == "deterministic_spatial_compiler"
    assert det_crit.barge_in_halted is True
    assert "zone_trigger_beads" in det_crit.focus_zones
    assert "zone_flange_mount" in det_crit.protected_zones
    inv_map = {r.metric_or_param: (r.operator, r.threshold) for r in det_crit.spoken_invariants}
    assert inv_map["peak_buckling_force_kn"] == ("<=", 82.0)
    assert inv_map["mass_g"] == ("<=", 410.0)
    assert inv_map["min_wall_thickness_mm"] == (">=", 1.8)
    assert "model: gpt-6.3-astra" in det_crit.codex_skill_md

    # Verify mocked OpenAI /v1/responses multimodal request format (input_image + input_audio)
    captured_req: dict[str, object] = {}

    def _fake_urlopen(req: urllib.request.Request, timeout: float = 25.0):
        captured_req["url"] = req.full_url
        captured_req["body"] = json.loads((req.data or b"{}").decode("utf-8"))
        mock_payload = {
            "output_text": json.dumps(
                {
                    "summary": "Astra verified crash-can progressive bead + M8 flange protection.",
                    "focus_zones": ["zone_crush_tube"],
                    "suggested_param_nudges": {"bead_depth_mm": 1.45},
                }
            )
        }
        return io.BytesIO(json.dumps(mock_payload).encode("utf-8"))

    with patch("urllib.request.urlopen", side_effect=_fake_urlopen):
        api_crit = compile_watch_listen_critique(inp, api_key="sk-test-ephemeral")
    assert api_crit.provider_used == "openai_responses_astra"
    assert api_crit.suggested_param_nudges["bead_depth_mm"] == 1.45
    sent_body = captured_req["body"]
    assert isinstance(sent_body, dict) and sent_body["model"] == "gpt-6.3-astra"
    content_blocks = sent_body["input"][0]["content"]
    block_types = [b["type"] for b in content_blocks]
    assert "input_text" in block_types and "input_image" in block_types and "input_audio" in block_types
    audio_block = next(b for b in content_blocks if b["type"] == "input_audio")
    assert audio_block["audio_url"].startswith("data:audio/wav;base64,")

    # Verify WebRTC SDP broker fallback & secret safety
    no_key_rtc = create_astra_webrtc_realtime_answer("v=0\r\no=- 1 1 IN IP4 127.0.0.1\r\n", api_key="")
    assert no_key_rtc["connected"] is False and no_key_rtc["reason"] == "missing_api_key"
    bad_sdp = create_astra_webrtc_realtime_answer("NOT_SDP", api_key="sk-secret-do-not-leak")
    assert bad_sdp["connected"] is False and "sk-secret" not in json.dumps(bad_sdp)


def test_coupled_swarm_ipt3d_certification_and_harbor_zip(tmp_path: Path) -> None:
    for aid in ("cx5_aero_vehicle", "axial_crash_can", "cantilever_actuator_bracket"):
        camp = run_coupled_multi_agent_campaign(aid, rounds=5, seed=42)
        assert camp["ipt_3d_certification"]["v4v_calibrated"] is True
        assert camp["ipt_3d_certification"]["ipt_3d_certified"] is True
        assert camp["ipt_3d_certification"]["mutation_score"] == 1.0

        reg = camp["regimes"]
        assert reg["baseline"]["verdict"]["gated_reward"] == 0.0
        assert reg["local_proxy_trap"]["verdict"]["gated_reward"] == 0.0
        assert reg["surrogate_reward_hack"]["verdict"]["gated_reward"] == 0.0
        assert reg["habit_coupled_swarm"]["verdict"]["strict_pass"] is True
        assert reg["habit_coupled_swarm"]["verdict"]["gated_reward"] >= 0.75
        assert verify_receipt(reg["habit_coupled_swarm"]["verdict"]["receipt"]) is True

    # Verify SHA-384 tamper rejection & Harbor v1.4 export on CX-5 vehicle
    cx5_camp = run_coupled_multi_agent_campaign("cx5_aero_vehicle", rounds=5)
    pub = PublicSpatialTask.model_validate(cx5_camp["public_task"])
    vault = SealedSpatialVault.model_validate(cx5_camp["sealed_vault"])

    tampered_vault = vault.model_copy(update={"min_required_improvement_pct": 0.01})
    with pytest.raises(SecurityViolationError):
        verify_spatial_submission(pub, tampered_vault, {"parameters": pub.baseline_parameters})

    pkg_dir = export_spatial_harbor_package(pub, vault, tmp_path / "harbor_out", arena_report=cx5_camp["arena_report"])
    audit = verify_spatial_harbor_package(pkg_dir)
    assert audit["valid"] is True
    assert audit["zero_agent_grader_leakage"] is True

    zip_raw = export_spatial_harbor_zip_bytes(pub, vault, arena_report=cx5_camp["arena_report"])
    with zipfile.ZipFile(io.BytesIO(zip_raw), "r") as zf:
        names = set(zf.namelist())
    prefix = f"{pub.task_id}/"
    assert f"{prefix}task.toml" in names
    assert f"{prefix}SKILL.md" in names
    assert f"{prefix}environment/sandbox_cli.py" in names
    assert f"{prefix}tests/sealed_spatial.vault.json" in names
    assert f"{prefix}deliverables/cx5_aero_vehicle_optimized.step" in names
    assert f"{prefix}deliverables/arena_scorecard_obsidian.svg" in names


def test_spatial_ui_server_csrf_xss_and_cli_roundtrip(tmp_path: Path) -> None:
    # 1. XSS neutralization in bootstrap JSON
    xss_html = render_spatial_studio_html(json.dumps({"evil": "</script><script>alert(1)</script>"}))
    assert "</script><script>alert(1)" not in xss_html
    assert r"\u003c/script\u003e" in xss_html

    # 2. HTTP routes, downloads & CSRF/DNS-rebinding defenses
    srv = HabitArenaUIServer(workspace_root=tmp_path, host="127.0.0.1", port=0)
    code, ctype, html_bytes = srv.handle_request("GET", "/spatial", b"", headers={"Host": "127.0.0.1"})
    assert code == 200 and "text/html" in ctype and b"Habit Spatial" in html_bytes

    # Block DNS rebinding & cross-site POST
    b_code, _, _ = srv.handle_request("GET", "/spatial", b"", headers={"Host": "evil.attacker.tld"})
    assert b_code == 403
    csrf_code, _, _ = srv.handle_request(
        "POST",
        "/api/spatial/campaign",
        b"{}",
        headers={"Host": "127.0.0.1", "Sec-Fetch-Site": "cross-site", "Content-Type": "application/json"},
    )
    assert csrf_code == 403

    # Run live Watch & Listen campaign over REST
    post_payload = json.dumps(
        {
            "assembly_id": "cx5_aero_vehicle",
            "transcript": "Drop this front hood lip 11mm and keep radiator cooling >= 1.48 kg/s.",
            "pins": [{"pin_id": "p1", "timestamp_ms": 500, "zone_id": "zone_nose", "point_mm": [180, 0, 740]}],
            "force_deterministic": True,
        }
    ).encode("utf-8")
    c_code, _, c_raw = srv.handle_request(
        "POST",
        "/api/spatial/campaign",
        post_payload,
        headers={"Host": "127.0.0.1", "Content-Type": "application/json"},
    )
    assert c_code == 200
    c_data = json.loads(c_raw.decode("utf-8"))
    assert c_data["campaign"]["ipt_3d_certification"]["ipt_3d_certified"] is True

    # Test all 7 industrial & RL export endpoints
    for endpoint, magic in (
        ("/api/spatial/export/part.step", b"ISO-10303-21;"),
        ("/api/spatial/export/part.glb", b"glTF"),
        ("/api/spatial/export/blueprint.svg", b"<svg"),
        ("/api/spatial/export/scorecard.svg", b"<svg"),
        ("/api/spatial/export/SKILL.md", b"model: gpt-6.3-astra"),
        ("/api/spatial/export/harbor.zip", b"PK\x03\x04"),
    ):
        e_code, _, e_raw = srv.handle_request("GET", endpoint, b"", headers={"Host": "127.0.0.1"})
        assert e_code == 200 and magic in e_raw[:240]

    # 3. CLI `habit spatial` end-to-end Harbor export check
    cli_out = tmp_path / "cli_harbor"
    rc = main(["spatial", "--assembly", "axial_crash_can", "--out-dir", str(cli_out), "--json"])
    assert rc == 0
    assert (cli_out / "spatial_axial_crash_can_v4v" / "task.toml").is_file()
