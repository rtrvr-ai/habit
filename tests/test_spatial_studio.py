"""Regressions for the embedded studio, its model surfaces and run-specific files."""

import json
from pathlib import Path
from unittest.mock import patch

from habit.spatial_cad import build_spatial_assembly, list_spatial_assemblies
from habit.spatial_ui_assets import render_spatial_studio_html
from habit.ui_server import HabitArenaUIServer


def test_studio_inlines_assets_and_preserves_inert_json() -> None:
    payload = {"brief": "</script> & <img src=x>", "nested": ["/* studio.js */"]}
    page = render_spatial_studio_html(json.dumps(payload))
    raw = page.split('id="spatial-bootstrap" type="application/json">', 1)[1].split("</script>", 1)[0]
    assert json.loads(raw) == payload
    assert not any(ch in raw for ch in "<>&")
    assert "function createViewport(" in page
    assert "function compare(" in page
    assert "function audioWav(" in page
    assert "<script src=" not in page
    assert "/* studio.css */" not in page
    assert "__SPATIAL_BOOTSTRAP_JSON__" not in page


def test_studio_mesh_bounds_and_hood_zone() -> None:
    for spec in list_spatial_assemblies():
        for field in ("min_val", "default", "max_val"):
            params = {entry["name"]: entry[field] for entry in spec["params"]}
            part = build_spatial_assembly(spec["assembly_id"], params)
            assert part.topology.is_watertight_manifold
            assert part.topology.degenerate_face_count == 0
            assert len(part.faces) == len(part.face_zones)
            if part.assembly_id != "cx5_aero_vehicle":
                continue
            hood = []
            for face, zone in zip(part.faces, part.face_zones):
                points = [part.vertices_mm[i] for i in face]
                if all(600 < x < 1200 and abs(y) < 520 and z > 800 for x, y, z in points):
                    hood.append(zone)
            assert set(hood) == {"zone_nose"}
            assert "zone_wheels" in part.face_zones


def test_local_mode_does_not_call_astra_and_stale_exports_are_blocked(tmp_path: Path) -> None:
    srv = HabitArenaUIServer(workspace_root=tmp_path)
    headers = {"Host": "127.0.0.1", "Content-Type": "application/json"}
    with patch.dict("os.environ", {"OPENAI_API_KEY": "test-only"}), patch("urllib.request.urlopen") as remote:
        code, _, _ = srv.handle_request("GET", "/spatial", b"", headers=headers)
        assert code == 200
        payload = json.dumps({"transcript": "Keep airflow at least 1.48 kg/s.", "force_deterministic": True})
        code, _, body = srv.handle_request("POST", "/api/spatial/campaign", payload.encode(), headers=headers)
        assert code == 200
        remote.assert_not_called()
    data = json.loads(body)
    assert data["critique"]["provider_used"] == "deterministic_spatial_compiler"
    receipt = data["campaign"]["regimes"]["habit_coupled_swarm"]["verdict"]["receipt"]
    url = "/api/spatial/export/SKILL.md?assembly_id=cx5_aero_vehicle&receipt="
    code, _, skill = srv.handle_request("GET", url + receipt["receipt_id"], b"", headers=headers)
    assert code == 200 and b"cooling_airflow_kg_s" in skill
    code, _, _ = srv.handle_request("GET", url + "stale", b"", headers=headers)
    assert code == 409


def test_starter_sessions_and_interrupted_runs(tmp_path: Path) -> None:
    from habit.spatial_ui_assets import SPATIAL_EXAMPLES

    server = HabitArenaUIServer(workspace_root=tmp_path)
    with patch.dict("os.environ", {"OPENAI_API_KEY": "test-only"}), patch("urllib.request.urlopen") as remote:
        for aid, example in SPATIAL_EXAMPLES.items():
            path = "/api/spatial/session?assembly_id=" + aid
            code, _, raw = server.handle_request("GET", path, b"")
            assert code == 200
            result = json.loads(raw)
            critique, campaign = result["critique"], result["campaign"]
            assert campaign["assembly_id"] == aid
            assert campaign["regimes"]["habit_coupled_swarm"]["verdict"]["strict_pass"]
            assert critique["example"]
            assert [[g["resolved_zone_id"], g["point_mm"]] for g in critique["deictic_groundings"]] == example["pins"]
            assert critique["spoken_invariants"]

        payload = {"assembly_id": aid, "transcript": "Hold on, protect that bore.", "force_deterministic": True}
        code, _, body = server.handle_request("POST", "/api/spatial/campaign", json.dumps(payload).encode())
        assert code == 200 and json.loads(body)["campaign"] is None
        assert server.handle_request("GET", path, b"")[2] == raw
        remote.assert_not_called()


def test_video_read_and_cleanup(tmp_path: Path) -> None:
    import base64
    import io

    server = HabitArenaUIServer(workspace_root=tmp_path)
    clip = base64.b64encode(b"\x1aE\xdf\xa3example-video").decode()
    requests = []

    def respond(req, timeout):
        requests.append(req)
        if req.get_method() == "DELETE":
            return io.BytesIO(b'{"deleted":true}')
        if req.full_url.endswith("/files"):
            return io.BytesIO(b'{"id":"file-recording"}')
        answer = {
            "service_tier": "fast",
            "output_text": '{"summary":"Keep the radiator clear."}',
            "output": [
                {"type": "video_read_call", "call_id": "call-a", "status": "completed"},
                {"type": "video_read_call_output", "call_id": "call-a", "status": "completed",
                 "output": {"frames": [{}], "audio": {"start_seconds": 0}}},
            ],
        }
        return io.BytesIO(json.dumps(answer).encode())

    payload = {
        "api_key": "test-key-only", "transcript": "Keep cooling at least 1.48 kg/s.",
        "video_b64": clip, "video_format": "webm", "fast": True,
        "prosody": {"duration_ms": 2300, "max_pause_ms": 420},
    }
    with patch("urllib.request.urlopen", side_effect=respond):
        code, _, body = server.handle_request("POST", "/api/spatial/campaign", json.dumps(payload).encode())
    assert code == 200
    upload, response, delete = requests
    assert upload.full_url.endswith("/v1/files")
    assert b"video/webm" in upload.data and b"example-video" in upload.data
    assert b"user_data" in upload.data and b"expires_after[seconds]" in upload.data
    assert response.full_url.endswith("/v1/responses")
    data = json.loads(response.data)
    assert data["service_tier"] == "fast" and data["store"] is False
    assert data["tools"] == [{"type": "video_read", "execution": "server"}]
    assert data["input"][0]["content"][0] == {
        "type": "input_video_reference", "execution": "server", "file_id": "file-recording",
    }
    assert clip.encode() not in response.data
    assert delete.get_method() == "DELETE" and delete.full_url.endswith("/files/file-recording")
    critique = json.loads(body)["critique"]
    assert critique["provider_used"] == "openai_responses_astra"
    assert critique["video_reads"] == ["frames", "audio"]
    assert not critique["video_cleanup_pending"]
    assert critique["prosody"]["max_pause_ms"] == 420
    _, _, page = server.handle_request("GET", "/spatial", b"")
    assert clip.encode() not in page and b"test-key-only" not in page
    assert payload["transcript"].encode() in page


def test_video_failure_still_deletes_upload_and_fast_is_opt_in() -> None:
    import base64
    import io

    from habit.astra_multimodal import MultimodalWatchListenInput, compile_watch_listen_critique

    inp = MultimodalWatchListenInput(
        transcript="Keep cooling at least 1.48 kg/s.", video_format="mp4",
        video_b64=base64.b64encode(b"\0\0\0\x18ftypmp42").decode(),
    )
    replies = [io.BytesIO(b'{"id":"file-example"}'), TimeoutError(), OSError()]
    with patch("urllib.request.urlopen", side_effect=replies) as remote:
        critique = compile_watch_listen_critique(inp, api_key="test-only")
    assert remote.call_count == 3
    assert "service_tier" not in json.loads(remote.call_args_list[1].args[0].data)
    assert remote.call_args_list[-1].args[0].get_method() == "DELETE"
    assert critique.video_cleanup_pending
    assert critique.provider_used == "deterministic_spatial_compiler"
    assert critique.spoken_invariants[0].threshold == 1.48
    with patch.dict("os.environ", {"OPENAI_API_KEY": "test-only"}), patch("urllib.request.urlopen") as remote:
        compile_watch_listen_critique(inp, api_key="")
        remote.assert_not_called()


def test_live_webrtc_negotiates_input_transcription() -> None:
    import io

    from habit.astra_multimodal import create_astra_webrtc_realtime_answer

    with patch("urllib.request.urlopen", return_value=io.BytesIO(b"v=0\r\na=answer\r\n")) as remote:
        result = create_astra_webrtc_realtime_answer("v=0\r\na=offer\r\n", api_key="test-only")
    assert result["connected"] and "test-only" not in str(result)
    req = remote.call_args.args[0]
    assert req.full_url.endswith("/v1/realtime/calls")
    session = json.loads(req.data.split(b"application/json\r\n\r\n")[1].split(b"\r\n")[0])
    assert session["model"] == "gpt-realtime-2.1"
    assert session["audio"]["input"]["transcription"]["model"] == "gpt-4o-transcribe"
    assert session["audio"]["input"]["turn_detection"]["create_response"] is False


def test_radiator_mass_flow_maps_to_measured_airflow() -> None:
    from habit.astra_multimodal import MultimodalWatchListenInput, compile_watch_listen_critique

    inp = MultimodalWatchListenInput(transcript="Keep radiator mass flow ≥ 1.48 kg/s.")
    result = compile_watch_listen_critique(inp, api_key="")
    rule, = result.spoken_invariants
    assert (rule.metric_or_param, rule.operator, rule.threshold) == ("cooling_airflow_kg_s", ">=", 1.48)


def test_compact_rtrvr_brand_across_studio_arena_and_exports(tmp_path: Path) -> None:
    from xml.etree import ElementTree
    from habit.ui_assets import render_release_scorecard_svg

    server = HabitArenaUIServer(workspace_root=tmp_path)
    code, _, arena = server.handle_request("GET", "/", b"")
    assert code == 200
    studio = render_spatial_studio_html()
    for page in (arena.decode(), studio):
        assert 'id="mark-shape"' in page and 'fill="#F37EB9"' in page
        assert 'by rtrvr.ai' in page
        assert 'href="/favicon.ico"' in page
    assert "Powered by <strong>GPT-6.3 Astra</strong>" in studio
    code, mime, favicon = server.handle_request("GET", "/favicon.ico", b"")
    assert code == 200 and mime.startswith("image/svg+xml")
    mark = ElementTree.fromstring(favicon).find(".//*[@id='mark-shape']/{*}path")
    assert mark is not None
    for theme in ("paper", "obsidian"):
        svg = ElementTree.fromstring(render_release_scorecard_svg({}, theme=theme))
        glyph = svg.find(".//*[@id='mark-shape']/{*}path")
        assert glyph is not None and glyph.get("d") == mark.get("d")
