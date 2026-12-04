import json
from eegagent.worker import app as worker_app


def test_missing_tool_and_missing_argument_are_different():
    unknown = worker_app.call_tool("not_a_tool", worker_app.ToolCall())
    missing = worker_app.call_tool("inspect_record", worker_app.ToolCall())
    assert unknown.status_code == 404
    assert json.loads(unknown.body)["error"]["code"] == "unknown_tool"
    assert missing.status_code == 400
    assert json.loads(missing.body)["error"]["code"] == "missing_argument"


def test_missing_record_identifier_is_an_actionable_correction():
    result = worker_app.call_tool("analyze_signal", worker_app.ToolCall(args={"eeg_metadata": {"channel_names": ["F3"]}, "end_s": 12}))
    message = json.loads(result.body)["error"]["message"]
    assert result.status_code == 400
    assert "manifest_id" in message and "path" in message and "eeg_metadata" in message


def test_health_exposes_broken_knowledge_index(monkeypatch):
    def broken_index():
        raise ValueError("invalid index")
    monkeypatch.setattr(worker_app.knowledge, "index", broken_index)
    result = worker_app.health()
    assert result["status"] == "degraded"
    assert result["knowledge"]["message"] == "invalid index"


def test_missing_optional_dependency_is_reported_as_unavailable(monkeypatch):
    def unavailable(*args):
        raise ModuleNotFoundError("example_optional_package")
    monkeypatch.setattr(worker_app,"run_tool",unavailable)
    result=worker_app.call_tool("clean_artifacts",worker_app.ToolCall())
    assert result.status_code==400
    error=json.loads(result.body)["error"]
    assert error["code"]=="dependency_unavailable" and error["recoverable"]


def test_known_ica_download_has_semantic_chinese_name_and_real_trial(tmp_path, monkeypatch):
    from urllib.parse import unquote
    from eegagent.worker import store
    monkeypatch.setenv("EEGAGENT_STORAGE_DIR", str(tmp_path))
    store.save_manifest({"manifest_id": "sig_fixture", "source_path": "D:/records/s02.dat", "trial_index": 0})
    path = store.artifact_payload_path("art_abcdef", "png")
    path.write_bytes(b"image-payload")
    store.save_artifact({"artifact_id": "art_abcdef", "kind": "plot", "uri": str(path), "media_type": "image/png",
                         "source_manifest_ids": ["sig_fixture"], "summary": {"kind": "clean_ica_iclabel"}})
    response = worker_app.get_artifact_file("art_abcdef")
    assert "ICA成分头皮分布_s02_试次1_版本abcdef.png" in unquote(response.headers["content-disposition"])
    assert response.path == str(path) and path.read_bytes() == b"image-payload"


def test_tool_definitions_expose_declarative_execution_attributes_and_evidence_envelope():
    from pathlib import Path

    schema_path = Path(__file__).resolve().parents[1] / "contracts" / "tool.schema.json"
    schema = json.loads(schema_path.read_text(encoding="utf-8"))
    allowed_props = set(schema["properties"].keys())
    required_props = set(schema["required"])
    allowed_modes = set(schema["properties"]["execution_mode"]["enum"])
    assert "readonly_parallel" in allowed_modes
    assert {"streams_progress", "partial_result_on_error"} <= allowed_props

    defs = {t["name"]: t for t in worker_app.tools()}
    for t in defs.values():
        assert required_props <= set(t.keys())
        assert set(t.keys()) <= allowed_props
        assert t["execution_mode"] in allowed_modes
        if "streams_progress" in t:
            assert isinstance(t["streams_progress"], bool)
        if "partial_result_on_error" in t:
            assert isinstance(t["partial_result_on_error"], bool)

    expected_ro_par = {
        "search_knowledge", "knowledge_graph", "read_document", "read_file",
        "read_artifact", "list_files", "list_models", "device_lookup",
    }
    actual_ro_par = {name for name, t in defs.items() if t["execution_mode"] == "readonly_parallel"}
    assert actual_ro_par == expected_ro_par

    expected_streaming = {
        "run_model", "recognize_emotion", "workspace_quality",
        "analyze_signal", "run_python", "clean_artifacts",
    }
    actual_streaming = {name for name, t in defs.items() if t.get("streams_progress") is True}
    assert actual_streaming == expected_streaming
    assert {name for name, t in defs.items() if t.get("partial_result_on_error") is True} == {"run_python"}

    ok_res = worker_app.call_tool("device_lookup", worker_app.ToolCall(args={"vendor": "OpenBCI", "n_channels": 8}))
    assert ok_res["status"] == "ok"
    ev_ok = ok_res["execution_evidence"]
    assert ev_ok["tool"] == "device_lookup" and ev_ok["succeeded"] is True
    assert set(ev_ok.keys()) == {"tool", "succeeded", "lineage", "coverage", "channels", "effective_params", "integrity"}

    err_res = worker_app.call_tool("preprocess", worker_app.ToolCall(args={"source_id": "sig_missing123"}))
    assert err_res.status_code == 400
    err_body = json.loads(err_res.body)
    ev_err = err_body["execution_evidence"]
    assert ev_err["tool"] == "preprocess" and ev_err["succeeded"] is False
    assert ev_err["lineage"]["input_manifest_ids"] == ["sig_missing123"]
    assert ev_err["integrity"]["all_finite"] is True
