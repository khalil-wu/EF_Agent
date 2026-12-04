"""Small, real-SDK harness pilot; not the Chapter 5 benchmark runner.

Use the same inputs and user requests as the initial EFAgent smoke. Native
framework loops are retained. Shared domain tools are HTTP adapters, not agents.
"""

from __future__ import annotations

import argparse
from dataclasses import replace
import json
import os
import shutil
import signal
import subprocess
import sys
import time
import traceback
import urllib.request
import uuid
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
REMOTE = Path("/hdd3_data/wjw_trail")
ROOT = Path(os.environ.get("EEGAGENT_PILOT_ROOT", str(REMOTE / "qwen35_harness_pilot")))
WORKER_PYTHON = REMOTE / "envs/efbench/bin/python"
TASKS = {
    "metadata": ("homebrew_8ch.npy", None, "算一下左右额叶 alpha 不对称"),
    "preprocess": (
        "openbci_8ch.npy", "Fp1,Fp2,C3,C4,P7,P8,O1,O2",
        "对上传的完整60秒、250 Hz八通道EEG，按顺序执行50 Hz陷波(Q=30)、"
        "1–40 Hz四阶零相位Butterworth带通、resample_poly重采样至125 Hz。"
        "保存处理后的信号产物，报告采样率、通道数和样本数；不要做情绪推理，不需要画图。"),
    "psd": ("openbci_8ch.npy", "Fp1,Fp2,C3,C4,P7,P8,O1,O2",
            "这段 EEG 的主要节律是什么？画一下功率谱"),
}


def http(url: str, body: dict | None = None) -> dict | list:
    request = urllib.request.Request(
        url, data=json.dumps(body).encode() if body is not None else None,
        headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=180) as response:
        return json.load(response)


def append(path: Path, value: dict) -> None:
    with path.open("a", encoding="utf-8") as output:
        output.write(json.dumps(value, ensure_ascii=False, default=str) + "\n")


class Bridge:
    def __init__(self, url: str, directory: Path):
        self.url = url
        self.directory = directory
        self.definitions = http(url + "/tools")
        # Match the scientific tool surface exposed in the initial EFAgent run.
        previous = REMOTE / "qwen35_cpu_pilot/storage/sessions/ses_5aae64c65558.json"
        visible = set(json.loads(previous.read_text())["usage"][0]["visible_tools"])
        self.definitions = [d for d in self.definitions if d["name"] in visible]
        self.definitions.append({
            "name": "read_skill", "description": "Read a supplied EEG domain skill or its reference.",
            "input_schema": {"type": "object", "properties": {
                "name": {"type": "string"}, "reference": {"type": "string"}},
                "required": ["name"]},
        })

    def function(self, name: str):
        def invoke(**kwargs):
            start = time.monotonic()
            try:
                if name == "read_skill":
                    root = (REPO / "skills").resolve()
                    path = root / kwargs["name"]
                    path = path / ("references/" + kwargs["reference"] if kwargs.get("reference") else "SKILL.md")
                    path = path.resolve()
                    path.relative_to(root)
                    result = {"name": kwargs["name"], "content": path.read_text(encoding="utf-8")}
                else:
                    result = http(self.url + "/tools/" + name, {"args": kwargs})
            except Exception as error:
                result = {"status": "error", "error": str(error)}
            append(self.directory / "tools.jsonl", {
                "name": name, "args": kwargs, "result": result,
                "seconds": round(time.monotonic() - start, 3)})
            return json.dumps(result, ensure_ascii=False)
        invoke.__name__ = name
        invoke.__doc__ = "Execute the supplied domain tool and return its JSON result."
        return invoke

    def prompt(self, manifest: dict) -> str:
        index = []
        for path in sorted((REPO / "skills").glob("*/SKILL.md")):
            lines = path.read_text(encoding="utf-8").splitlines()
            description = next((x[12:] for x in lines if x.startswith("description:")), "")
            index.append(f"- {path.parent.name}: {description}")
        return (
            "You are a scientific EEG analysis assistant. Use the supplied tools and actual file facts "
            "to complete the user's request. Do not invent missing acquisition metadata or computation "
            "results. Reuse returned artifact IDs for subsequent operations and cite the delivered "
            "artifacts. Dataset and physical units are unknown unless explicitly evidenced. "
            "Domain skills and knowledge tools are available to you.\n"
            "Skills (read_skill):\n" + "\n".join(index) +
            "\nUploaded EEG manifest:\n" + json.dumps(manifest, ensure_ascii=False))


def run_deepagents(bridge: Bridge, prompt: str, request: str, endpoint: str) -> dict:
    from deepagents import create_deep_agent
    from deepagents.backends import FilesystemBackend
    from langchain.agents.middleware import ModelCallLimitMiddleware
    from langchain_core.tools import StructuredTool
    from langchain_openai import ChatOpenAI

    tools = []
    for definition in bridge.definitions:
        name = definition["name"]
        # Keep both scientific file access and Deep Agents' native filesystem tool.
        alias = "eeg_read_file" if name == "read_file" else name
        tools.append(StructuredTool.from_function(
            func=bridge.function(name), name=alias, description=definition["description"],
            args_schema=definition["input_schema"], infer_schema=False))
    filesystem = bridge.directory / "filesystem"
    filesystem.mkdir(exist_ok=True)
    shutil.copytree(REPO / "skills", filesystem / "skills", dirs_exist_ok=True)
    model = ChatOpenAI(
        model="Qwen/Qwen3.5-35B-A3B", api_key="local-pilot",
        base_url=endpoint, temperature=0.2, max_tokens=8192, timeout=150, max_retries=0)
    agent = create_deep_agent(
        model=model, tools=tools, system_prompt=prompt,
        backend=FilesystemBackend(root_dir=filesystem, virtual_mode=True),
        skills=["/skills/"],
        middleware=[ModelCallLimitMiddleware(run_limit=12, exit_behavior="error")])
    result = agent.invoke({"messages": [{"role": "user", "content": request}]},
                          config={"recursion_limit": 60})
    (bridge.directory / "messages.json").write_text(json.dumps(
        [m.model_dump(mode="json") for m in result["messages"]],
        ensure_ascii=False, indent=2), encoding="utf-8")
    return {"answer": result["messages"][-1].content}


def run_camel(bridge: Bridge, prompt: str, request: str, endpoint: str) -> dict:
    from camel.agents import ChatAgent
    from camel.models import ModelFactory
    from camel.toolkits import FunctionTool
    from camel.types import ModelPlatformType

    tools = [FunctionTool(bridge.function(d["name"]), openai_tool_schema={
        "type": "function", "function": {
            "name": d["name"], "description": d["description"],
            "parameters": d["input_schema"]}}) for d in bridge.definitions]
    model = ModelFactory.create(
        model_platform=ModelPlatformType.OPENAI_COMPATIBLE_MODEL,
        model_type="Qwen/Qwen3.5-35B-A3B", api_key="local-pilot", url=endpoint,
        model_config_dict={"temperature": 0.2, "max_tokens": 8192},
        timeout=150, max_retries=0)
    agent = ChatAgent(system_message=prompt, model=model, tools=tools,
                      max_iteration=12, token_limit=128000, retry_attempts=1,
                      step_timeout=300)
    response = agent.step(request)
    serialized = {"info": response.info, "terminated": response.terminated,
                  "messages": [m.to_dict() for m in response.msgs]}
    (bridge.directory / "response.json").write_text(
        json.dumps(serialized, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    return {"answer": "\n".join(m.content for m in response.msgs), "terminated": response.terminated}


def run_codeact(directory: Path, source: Path, manifest: dict, request: str, endpoint: str) -> dict:
    from brainbench.agent import build_agent_query
    from brainbench.codeact.process import run_codeact_case_isolated
    from brainbench.codeact.sandbox import (
        CodeActSandboxConfig, create_run_root, prepare_case_context,
    )

    config = CodeActSandboxConfig(
        image="efagent-codeact-cpu:pilot", runs_root=directory / "runs",
        memory_limit="8g", cpu_count=2, execution_timeout_sec=90,
        case_timeout_sec=300, max_iterations=12, max_completion_tokens=8192,
        allowed_input_roots=(directory.resolve(),))
    run_root = create_run_root(config)
    source_info = {key: manifest.get(key) for key in (
        "sample_rate_hz", "channel_names", "channel_types", "duration_s", "unit", "metadata_evidence")}
    instruction = request + "\n\nDeclared file metadata:\n" + json.dumps(source_info, ensure_ascii=False)
    context, agent_input = prepare_case_context(
        config=config, run_root=run_root, workspace_root=directory,
        instance_id=directory.name, agent_input={"data_path": str(source), "instruction": instruction})
    # ZeroMQ IPC paths must fit the Unix-domain socket path-length limit.
    runtime_dir = REMOTE / "ipc" / uuid.uuid4().hex[:8]
    runtime_dir.mkdir(parents=True)
    context = replace(context, runtime_dir=runtime_dir)
    try:
        answer, tokens = run_codeact_case_isolated(
            query=build_agent_query(agent_input), api_key="local-pilot",
            base_url=endpoint, llm_model="Qwen/Qwen3.5-35B-A3B",
            request_timeout_sec=150, run_context=context, sandbox_config=config)
        return {"answer": answer, "tokens": tokens, "workspace": str(context.host_workspace)}
    finally:
        (directory / "audit.json").write_text(
            json.dumps(context.audit, ensure_ascii=False, indent=2, default=str), encoding="utf-8")


def run_efagent(bridge: Bridge, request: str, endpoint: str, task: str,
                environment: dict, *, fixture_name: str | None = None) -> dict:
    from evals.run import run_one

    config = dict(environment)
    config.update(
        EEGAGENT_WORKER_URL=bridge.url, EEGAGENT_ADDR="127.0.0.1:18090",
        EEGAGENT_LLM_BASE_URL=endpoint, EEGAGENT_LLM_API_KEY="local-pilot",
        EEGAGENT_LLM_MODEL="Qwen/Qwen3.5-35B-A3B",
        EEGAGENT_LLM_MAX_TOKENS="8192", EEGAGENT_MAX_TURNS="12",
        EEGAGENT_RUN_TIMEOUT_MINUTES="5", EEGAGENT_LLM_PROXY="direct")
    fixture = fixture_name or ("homebrew_8ch" if task == "metadata" else "openbci_8ch")
    expected = {"feasibility": None}
    if task == "psd":
        expected["numeric"] = {"kind": "relative_bandpower", "dominant": "alpha"}
    record = {"id": task, "level": "pilot", "fixture": fixture,
              "utterances": [request], "expect": expected}
    fixtures = bridge.directory / "fixtures"
    fixtures.mkdir()
    with (bridge.directory / "gateway.log").open("w") as log:
        gateway = subprocess.Popen(
            [os.environ.get("PILOT_GATEWAY_BIN", str(REPO / "storage/bin/gateway-linux"))], cwd=REPO / "gateway",
            env=config, stdout=log, stderr=subprocess.STDOUT)
        try:
            wait_worker("http://127.0.0.1:18090", gateway)
            row = run_one("http://127.0.0.1:18090", record, 0, fixtures)
            (bridge.directory / "native_result.json").write_text(
                json.dumps(row, ensure_ascii=False, indent=2), encoding="utf-8")
            return {"answer": row["answer"], "native_error": row["error"],
                    "session": row["session"]}
        finally:
            gateway.terminate()
            gateway.wait(timeout=15)


def wait_worker(url: str, process: subprocess.Popen) -> None:
    for _ in range(60):
        if process.poll() is not None:
            raise RuntimeError("Worker startup failed; inspect worker.log")
        try:
            http(url + "/health")
            return
        except OSError:
            time.sleep(0.5)
    raise TimeoutError("Worker startup timed out")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--framework", choices=["deepagents", "camel", "codeact", "efagent"], required=True)
    parser.add_argument("--task", choices=list(TASKS), required=True)
    parser.add_argument("--port", type=int, default=18120)
    parser.add_argument("--attempt", type=int, default=1)
    args = parser.parse_args()
    suffix = f"-attempt{args.attempt}" if args.attempt > 1 else ""
    directory = ROOT / f"{args.framework}-{args.task}{suffix}"
    directory.mkdir(parents=True, exist_ok=False)
    original, names, request = TASKS[args.task]
    source = directory / "input.npy"
    shutil.copy2(REMOTE / "qwen35_cpu_pilot/results/run1/fixtures" / original, source)
    storage = directory / "storage"
    environment = {k: v for k, v in os.environ.items() if "API_KEY" not in k}
    environment.update(
        CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="2", OPENBLAS_NUM_THREADS="2",
        MKL_NUM_THREADS="2", MPLBACKEND="Agg", PYTHONDONTWRITEBYTECODE="1",
        TMPDIR=str(REMOTE / "envs/tmp"),
        EEGAGENT_STORAGE_DIR=str(storage), EEGAGENT_DATA_DIRS=str(directory),
        EEGAGENT_MODEL_REGISTRY=str(REPO / "configs/model_registry.yaml"),
        EEGAGENT_KNOWLEDGE_DIR=str(REPO / "knowledge"), EEGAGENT_SOURCE_ROOT=str(REPO))
    url = f"http://127.0.0.1:{args.port}"
    endpoint = f"http://127.0.0.1:18200/{directory.name}/v1"
    started = time.monotonic()
    def deadline(_signal, _frame):
        raise TimeoutError("Pilot wall-clock budget exhausted (300 seconds)")
    signal.signal(signal.SIGALRM, deadline)
    signal.alarm(300)
    result = {"framework": args.framework, "task": args.task, "user_request": request,
              "endpoint": endpoint, "status": "error"}
    with (directory / "worker.log").open("w") as log:
        worker = subprocess.Popen(
            [str(WORKER_PYTHON), "-m", "uvicorn", "eegagent.worker.app:app",
             "--host", "127.0.0.1", "--port", str(args.port)],
            cwd=REPO, env=environment, stdout=log, stderr=subprocess.STDOUT)
        try:
            wait_worker(url, worker)
            metadata = {"path": str(source), "sample_rate_hz": 250}
            if names:
                metadata["channel_names"] = names.split(",")
            inspected = http(url + "/tools/inspect_record", {"args": metadata})
            manifest = inspected["manifest"]
            (directory / "input_manifest.json").write_text(
                json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
            if args.framework == "codeact":
                result.update(run_codeact(directory, source, manifest, request, endpoint))
            else:
                bridge = Bridge(url, directory)
                (directory / "tools_exposed.json").write_text(
                    json.dumps(bridge.definitions, ensure_ascii=False, indent=2), encoding="utf-8")
                prompt = bridge.prompt(manifest)
                (directory / "system_prompt.txt").write_text(prompt, encoding="utf-8")
                if args.framework == "efagent":
                    result.update(run_efagent(bridge, request, endpoint, args.task, environment))
                else:
                    runner = run_deepagents if args.framework == "deepagents" else run_camel
                    result.update(runner(bridge, prompt, request, endpoint))
            result["status"] = "error" if result.get("native_error") else "completed"
        except Exception as error:
            result["error"] = f"{type(error).__name__}: {error}"
            (directory / "error.txt").write_text(traceback.format_exc(), encoding="utf-8")
        finally:
            signal.alarm(0)
            worker.terminate()
            try:
                worker.wait(timeout=10)
            except subprocess.TimeoutExpired:
                worker.kill()
                worker.wait()
    result["seconds"] = round(time.monotonic() - started, 2)
    (directory / "result.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, default=str), flush=True)


if __name__ == "__main__":
    main()
