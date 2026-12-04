"""Tool definitions served to the gateway (GET /tools) and dispatch (POST /tools/{name}).

Definitions follow contracts/tool.schema.json. Only tools listed here are callable.
``requires`` is enforced by the gateway's before_tool hook. The gateway injects ``_session_id`` into every
call; tools that need it (scratch dir, read_file roots) receive it, the rest ignore it.
"""

from __future__ import annotations

from importlib.util import find_spec
from typing import Any, Callable

from eegagent.worker.cleaning import clean_artifacts
from eegagent.worker.attachments import read_document, register_attachment, register_upload
from eegagent.worker.devices import device_lookup
from eegagent.worker.emotion import save_emotion_assessment
from eegagent.worker.emotion_pipeline import recognize_emotion
from eegagent.worker.files import edit_file, list_files, read_file, save_to_workspace, write_file
from eegagent.worker.inspect_record import inspect_record
from eegagent.worker.knowledge import knowledge_graph, search_knowledge
from eegagent.worker.outputs import export, plot, read_artifact
from eegagent.worker.processing import extract_features, preprocess, segment_signal
from eegagent.worker.registry import check_model_compat
from eegagent.worker.models import list_models, route_model
from eegagent.worker.remote_model import run_model
from eegagent.worker.metadata import update_record_metadata
from eegagent.worker.measurements import quality_summary, detect_transients
from eegagent.worker.sandbox import run_python
from eegagent.worker.store import load_manifest, save_manifest
from eegagent.worker.workspaces import workspace_files, quality as workspace_quality
from eegagent.worker.local_analysis import analyze_signal

_SRC = {"type": "string", "description": "manifest id（sig_…）或 normalized_signal 产物 id（art_…）"}
_RO = {"runtime": "python_worker", "async": False, "execution_mode": "sequential", "permission_mode_min": "readonly", "estimated_cost": "1", "requires": {}}
_RO_PAR = {**_RO, "execution_mode": "readonly_parallel"}
CLEANING_DEPS = {"bad_channels": ("pyprep",), "asr": ("asrpy",), "ica_iclabel": ("mne_icalabel", "picard")}
CLEANING_MISSING = {method: [module for module in modules if find_spec(module) is None]
                    for method, modules in CLEANING_DEPS.items()}
CLEANING_METHODS = [method for method, missing in CLEANING_MISSING.items() if not missing]
RECORD_METADATA_PROPERTIES = {
    "sample_rate_hz": {"type": "number", "exclusiveMinimum": 0},
    "channel_names": {"type": "array", "items": {"type": "string"}},
    "unit": {"type": "string", "enum": ["V", "mV", "uV", "dataset_native", "a.u."]},
    "dataset": {"type": "string", "description": "用户声明的数据集名称"},
    "reference": {"type": "string", "enum": ["referential", "bipolar", "average", "mastoids", "unknown"]},
    "baseline_duration_s": {"type": "number", "minimum": 0, "description": "用户确认的开头基线时长；登记不执行去基线"},
    "label_names": {"type": "array", "items": {"type": "string"}, "description": "文件标签列的实际含义，长度需与 labels.values 一致"},
    "task_mode": {"type": "string", "enum": ["speaking", "listening", "unknown"], "description": "用户或采集说明确认的 EAV 任务模式；speaking 权重不能用于 listening"},
    "preprocessing": {"anyOf": [{"type": "string", "enum": ["deap_official_preprocessed", "eav_raw"]},
        {"type": "object", "properties": {"highpass_hz": {"type": "number", "minimum": 0},
            "lowpass_hz": {"type": "number", "exclusiveMinimum": 0},
            "bandpass_hz": {"type": "array", "items": {"type": "number", "minimum": 0}, "minItems": 2, "maxItems": 2},
            "notch_hz": {"type": "array", "items": {"type": "number", "exclusiveMinimum": 0}},
            "reference": {"type": "string", "enum": ["referential", "bipolar", "average", "mastoids", "unknown"]}}, "additionalProperties": False}],
        "description": "登记已有处理事实，不执行处理。仅当用户明确声明为 DEAP 官方预处理版或 EAV 数据集原始记录时才用契约名 deap_official_preprocessed/eav_raw（普通未知来源原始信号省略此字段，切勿填 eav_raw）；一般记录用明确的 highpass_hz/lowpass_hz 等对象。"},
    "video_role": {"type": "string", "enum": ["face", "stimulus", "other"]},
    "sync_offset_s": {"type": "number", "description": "视频0秒在原始EEG轴的位置；单trial视频对齐该trial的原始起点"},
}

TOOL_DEFINITIONS: list[dict[str, Any]] = [
    {"name":"analyze_signal","version":"1.0","description":"一次完成所选 EEG 记录/试次的本地质量、波形、PSD、逐窗特征和 CSV。没有适用分类模型而用户需要情绪分析时设 emotion_review=true，同时保存测量审阅；不运行分类模型。eeg_metadata 只传消息或采集说明已有的事实，已登记字段省略。", "input_schema":{"type":"object","properties":{"manifest_id":{"type":"string","description":"已上传或已登记记录的 manifest_id（file_context 中的 sig_...）；与 path 二选一"},"path":{"type":"string","description":"工作区中尚未登记的 EEG 文件路径；与 manifest_id 二选一"},"trial_index":{"type":"integer"},"start_s":{"type":"number"},"end_s":{"type":"number"},"window_s":{"type":"number","default":4},"stride_s":{"type":"number","default":2},"features":{"type":"array","items":{"type":"string"}},"emotion_review":{"type":"boolean","default":False},"eeg_metadata":{"type":"object","additionalProperties":False,"properties":{key:value for key,value in RECORD_METADATA_PROPERTIES.items() if key not in ("video_role","sync_offset_s","label_names")}}}},"output_schema":{"type":"object"}, **dict(_RO, streams_progress=True)},
    {"name":"workspace_quality","version":"1.0","description":"一次检查当前工作区中全部未排除 EEG 文件及其全部试次的完整质量，保存逐文件/试次 CSV。不会调用情绪分类模型，不删除或自动排除文件。已有采样率可一次传入；文件自带参数优先采用。", "input_schema":{"type":"object","properties":{"pattern":{"type":"string"},"path":{"type":"string"},"sample_rate_hz":{"type":"number","exclusiveMinimum":0}}},"output_schema":{"type":"object"}, **dict(_RO, streams_progress=True)},
    {"name": "workspace_files", "version": "1.0", "description": "管理当前挂接的本地工作区。list 查看目录，inspect 登记 EEG/视频/文档结构并返回实际 manifest_id；exclude/include 控制批量分析范围，不删除文件；mkdir/rename/move 整理原文件；trash 移到可恢复的回收区，restore 恢复。仅按用户的文件管理目标操作。",
     "input_schema": {"type":"object","properties":{"action":{"type":"string","enum":["list","inspect","exclude","include","mkdir","rename","move","trash","restore"]},"path":{"type":"string"},"paths":{"type":"array","items":{"type":"string"}},"destination":{"type":"string"},"trash_id":{"type":"string"}},"required":["action"]},"output_schema":{"type":"object"}, **_RO},
    # ------------------------------------------------------------ files
    {
        "name": "list_files", "version": "1.0",
        "description": "在允许的数据目录中查找 EEG、视频或说明文件。返回路径供 inspect_record/read_file 使用。",
        "input_schema": {"type": "object", "properties": {
            "pattern": {"type": "string", "description": "文件名通配，如 *.edf 或 s01*"},
            "kind": {"type": "string", "enum": ["eeg", "video", "any", "all"], "default": "eeg"},
            "root": {"type": "string", "description": "只在某个允许的目录下找（可选）"},
            "limit": {"type": "integer", "default": 50}, "offset": {"type": "integer", "default": 0}}},
        "output_schema": {"type": "object"}, **_RO_PAR,
    },
    {
        "name": "read_file", "version": "1.2",
        "description": "按行读取文本、CSV 表头、脚本或 scratch 输出。相对路径基于当前工作区。二进制数据用 inspect_record，文档正文用 read_document。",
        "input_schema": {"type": "object", "properties": {
            "path": {"type": "string"}, "offset": {"type": "integer", "default": 1, "description": "起始行，从 1 起"},
            "limit": {"type": "integer", "default": 200},
            "char_offset": {"type": "integer", "default": 0, "description": "超长行的行内字符位置；续读采用返回的 next_offset 和 next_char_offset"}}, "required": ["path"]},
        "output_schema": {"type": "object"}, **_RO_PAR,
    },
    {
        "name": "write_file", "version": "1.0",
        "description": "在当前工作区写入协议、配置、Python脚本或报告等文本文件。path为包含文件名的相对路径，自动创建父目录；现存文件只有overwrite=true才覆盖。返回真实文件路径，可打开预览。",
        "input_schema": {"type": "object", "properties": {
            "path": {"type": "string"}, "content": {"type": "string"},
            "overwrite": {"type": "boolean", "default": False}}, "required": ["path", "content"]},
        "output_schema": {"type": "object"}, **_RO,
    },
    {
        "name": "edit_file", "version": "1.0",
        "description": "精确修改当前工作区的文本文件，将old_text替换为new_text。默认old_text须唯一匹配，replace_all=true替换全部匹配。相对路径；保留未修改部分和原有换行。",
        "input_schema": {"type": "object", "properties": {
            "path": {"type": "string"}, "old_text": {"type": "string", "minLength": 1}, "new_text": {"type": "string"},
            "replace_all": {"type": "boolean", "default": False}}, "required": ["path", "old_text", "new_text"]},
        "output_schema": {"type": "object"}, **_RO,
    },
    {
        "name": "save_to_workspace", "version": "1.1",
        "description": "将真实分析产物复制到当前工作区的指定相对文件路径，保留原产物及来源记录。path须包含文件名；自动创建父目录，现存目标只有overwrite=true才覆盖。图表产物可通过 format 指定 png/svg/pdf。",
        "input_schema": {"type": "object", "properties": {
            "artifact_id": {"type": "string"}, "path": {"type": "string"},
            "format": {"type": "string", "description": "可选表示格式（如图表的 png/svg/pdf）"},
            "overwrite": {"type": "boolean", "default": False}}, "required": ["artifact_id", "path"]},
        "output_schema": {"type": "object"}, **_RO,
    },
    {
        "name": "read_document", "version": "1.1",
        "description": "按页读取已登记的上传文档（manifest_id）或内置领域知识库完整文档（doc_id，如 dataset_deap、dataset_amigos、methods_de）。返回正文、chunk_id 与 next_offset；长文按 has_more 与 offset 继续。",
        "input_schema": {"type": "object", "properties": {
            "manifest_id": {"type": "string", "description": "上传文档 manifest_id 或知识库文档 doc_id"},
            "doc_id": {"type": "string", "description": "知识库文档 doc_id（与 manifest_id 等价，二选一即可）"},
            "page": {"type": "integer", "default": 1},
            "limit": {"type": "integer", "default": 3}, "offset": {"type": "integer", "minimum": 0, "default": 0}}},
        "output_schema": {"type": "object"}, **_RO_PAR,
    },
    # ------------------------------------------------------------ data
    {
        "name": "recognize_emotion", "version": "1.0",
        "description": "一次完成情绪识别：登记消息或采集说明中已给出的EEG元数据及配对录像用途/同步，自动选择适用的已登记模型，执行分类并默认导出CSV。用户无需指定模型名。eeg_metadata只填用户或采集说明明确给出的事实；已登记字段可省略。返回全部类别计数、实际时间覆盖、逐窗预览、得分差距最小的窗口（decision_margin）与结果产物，可直接据此回答，不必再route/run/read/export。缺项或输入不符时返回具体原因，不执行推理。",
        "input_schema": {"type": "object", "properties": {
            "manifest_id": {"type": "string"}, "video_manifest_id": {"type": "string"},
            "eeg_metadata": {"type": "object", "description": "仅用户或采集说明明确提供的EEG采集与处理事实；不从形状猜测，不填模型默认值。", "additionalProperties": False,
                             "properties": {key: value for key, value in RECORD_METADATA_PROPERTIES.items()
                                            if key not in ("video_role", "sync_offset_s")}},
            "video_role": {"type": "string", "enum": ["face", "stimulus", "unknown"], "default": "unknown"},
            "sync_offset_s": RECORD_METADATA_PROPERTIES["sync_offset_s"],
            "start_s": {"type": "number", "minimum": 0}, "end_s": {"type": "number", "minimum": 0},
            "max_trials": {"type": "integer", "minimum": 1},
            "export_formats": {"type": "array", "items": {"type": "string", "enum": ["csv", "json"]}, "uniqueItems": True, "default": ["csv"], "description": "按需下载格式；空数组表示不导出"},
            "timeout_s": {"type": "number", "minimum": 1, "maximum": 900, "default": 300}},
            "required": ["manifest_id"], "additionalProperties": False},
        "output_schema": {"type": "object"}, **dict(_RO, estimated_cost="complete_trials * remote_model", streams_progress=True),
    },
    {
        "name": "inspect_record", "version": "1.4",
        "description": "读取 EEG 元数据与质量。已有记录传 manifest_id，工作区新文件传 path。quality_scope=full 检查完整记录（默认 eeg_only=true 仅测 EEG 通道，排除 EOG/EMG 外周干扰，返回逐通道 RMS、峰峰值、平坦道、50/60 Hz 工频占比与 top_line_noise_channels）；传 start_s/end_s/channels 时在 range_quality 返回子范围结果而不覆盖原记录质量；默认 initial 仅做开头初筛。include_labels=true 用于标签对照。",
        "input_schema": {"type": "object", "properties": {
            "path": {"type": "string"},
            "manifest_id": {"type": "string", "description": "已有记录的 id；读取该记录，不按路径重新创建记录"},
            "quality_scope": {"type": "string", "enum": ["initial", "full"], "default": "initial"},
            "eeg_only": {"type": "boolean", "default": True, "description": "未指定 channels 时默认仅统计 EEG 通道（排除 EOG/ECG/EMG 外周干扰）；设为 false 包含全部电压通道"},
            "start_s": {"type": "number", "minimum": 0}, "end_s": {"type": "number", "minimum": 0},
            "channels": {"type": "array", "items": {"type": "string"}},
            "sample_rate_hz": {"type": "number", "description": "文件不含采样率时由用户提供"},
            "channel_names": {"type": "array", "items": {"type": "string"}, "description": "用户提供的通道名，长度需等于通道数"},
            "trial_index": {"type": "integer", "description": "数据集文件（如 DEAP .dat）中的 trial 序号，从 0 起"},
            "include_labels": {"type": "boolean", "default": False, "description": "仅用户明确要求读自评标签或预测后对照时开启"}},
            "anyOf": [{"required": ["path"]}, {"required": ["manifest_id"]}]},
        "output_schema": {"type": "object", "properties": {"status": {"type": "string"}, "manifest": {"type": "object"}}}, **_RO,
    },
    {
        "name": "check_model_compat", "version": "1.0",
        "description": "对一个 manifest 重新计算 registry 中每个模型的兼容性（compatible / mappable / incompatible）。上传时已自动执行；用户补充通道名、采样率或设备信息后才需要重跑。",
        "input_schema": {"type": "object", "properties": {"manifest_id": {"type": "string"}}, "required": ["manifest_id"]},
        "output_schema": {"type": "object"}, **_RO,
    },
    {
        "name": "device_lookup", "version": "1.0",
        "description": "按厂商、型号、通道数查询设备默认电极布局、采样率与单位。已有采集说明或用户信息优先；需要采用设备默认配置时确认后登记。",
        "input_schema": {"type": "object", "properties": {
            "vendor": {"type": "string"}, "model": {"type": "string"}, "n_channels": {"type": "integer"}, "sampling_rate_hz": {"type": "number"}}},
        "output_schema": {"type": "object"}, **_RO_PAR,
    },
    {
        "name": "list_models", "version": "1.0",
        "description": "查看实际登记的模型、任务、输入要求、标签顺序、权重与执行器接入状态。识别模型与对话 LLM 是不同的模型。未接入的模型不能执行分类。",
        "input_schema": {"type": "object", "properties": {"task": {"type": "string", "enum": ["emotion", "sleep_stage", "embedding"]}}},
        "output_schema": {"type": "object"}, **_RO_PAR,
    },
    {
        "name": "route_model", "version": "1.0",
        "description": "为指定模型任务选择可执行的识别模型，返回输入要求与待补参数。面部输入使用 video_role=face，sync_offset_s 使用记录或用户提供的同步偏移。没有可执行模型时继续完成可用的信号分析。",
        "input_schema": {"type": "object", "properties": {
            "task": {"type": "string", "enum": ["emotion", "sleep_stage", "embedding"]},
            "manifest_id": {"type": "string"}, "model_id": {"type": "string"},
            "video_manifest_id": {"type": "string"},
            "video_role": {"type": "string", "enum": ["face", "stimulus", "unknown"], "default": "unknown"},
            "sync_offset_s": {"type": "number"},
            "start_s": {"type": "number", "minimum": 0}, "end_s": {"type": "number", "minimum": 0},
            "max_trials": {"type": "integer", "minimum": 1}}, "required": ["task", "manifest_id"]},
        "output_schema": {"type": "object"}, **_RO,
    },
    {
        "name": "run_model", "version": "1.0",
        "description": "按登记模型执行情绪识别，保存prediction和输入张量；常规识别用recognize_emotion一步完成，本工具用于指定模型或分步核对。配对录像传video_manifest_id，沿用确认的用途与同步偏移；video time=original EEG time-offset。EAV路线准备整20秒、输出5秒窗；DEAP路线准备63秒官方预处理波形，3秒基线不预测、刺激期逐1秒输出，start/end只选择预测时段、仍用整trial准备上下文。max_trials限制trial数量。专属处理在服务器执行，不重复通用滤波。score_kind标明得分类型，decision_margin给出各窗第一、二类得分差。",
        "input_schema": {"type": "object", "properties": {
            "source_id": _SRC, "model_id": {"type": "string"},
            "video_manifest_id": {"type": "string"},
            "video_role": {"type": "string", "enum": ["face", "stimulus", "unknown"], "default": "unknown"},
            "sync_offset_s": {"type": "number", "description": "视频0秒在原始EEG时间轴的位置，video_time=original_eeg_time-offset"},
            "start_s": {"type": "number", "minimum": 0}, "end_s": {"type": "number", "minimum": 0},
            "max_trials": {"type": "integer", "minimum": 1},
            "timeout_s": {"type": "number", "minimum": 1, "maximum": 900, "default": 300}},
            "required": ["source_id", "model_id"]},
        "output_schema": {"type": "object"}, **dict(_RO, estimated_cost="complete_trials * remote_model", streams_progress=True),
    },
    {
        "name": "update_record_metadata", "version": "1.0",
        "description": "登记用户或采集说明提供的采样率、通道、单位、参考、基线、标签含义与同步信息。普通消息和首条消息中的说明也要登记；后续分析使用返回的新 manifest_id。原记录与产物保留。",
        "input_schema": {"type": "object", "properties": {
            "manifest_id": {"type": "string"}, **RECORD_METADATA_PROPERTIES}, "required": ["manifest_id"]},
        "output_schema": {"type": "object"}, **_RO,
    },
    # ------------------------------------------------------------ processing
    {
        "name": "preprocess", "version": "1.5",
        "description": "按 steps 顺序处理 EEG，返回信号及实际 processing_settings。crop 纯截取 [start_s, end_s] 时间段而不减基线均值；remove_baseline 减前段基线均值并可选裁掉基线。bandpass/highpass/lowpass 默认 method=iir：Butterworth + sosfiltfilt，已是零相位；method=fir 是另一种窗函数算法，不能替代指定的 Butterworth。滤波、重采样与基线处理在连续段或 epoch 内独立执行，保留原始时间及事件坐标。",
        "input_schema": {"type": "object", "properties": {
            "source_id": _SRC,
            "steps": {"type": "array", "items": {"type": "object", "properties": {
                "op": {"type": "string", "enum": ["pick_eeg", "pick_channels", "crop", "rereference", "notch", "bandpass", "highpass", "lowpass", "resample", "remove_baseline", "normalize"]},
                "channels": {"type": "array", "items": {"type": "string"}}, "channel": {"type": "string"},
                "start_s": {"type": "number", "minimum": 0, "description": "仅 crop：截取起始时间（秒，相对源信号起点，不减基线均值）"},
                "end_s": {"type": "number", "exclusiveMinimum": 0, "description": "仅 crop：截取结束时间（秒，省略时到信号末尾）"},
                "freq": {"type": "number", "description": "notch 中心频率 Hz，或 highpass/lowpass 截止频率 Hz"}, "q": {"type": "number", "description": "仅 notch：无量纲品质因数 Q，不是滤波阶数"},
                "low": {"type": "number", "description": "带通下限或高通截止频率 Hz"}, "high": {"type": "number", "description": "带通上限或低通截止频率 Hz"},
                "order": {"type": "integer", "minimum": 1, "description": "仅 bandpass/highpass/lowpass(iir) 的 Butterworth 滤波器阶数，默认 4；不是步骤序号，操作顺序由 steps 数组位置表示；fir 不接受此参数"},
                "method": {"type": "string", "description": "参考 car（平均参考，也可写 average）/channel；bandpass 的 iir=零相位 Butterworth（默认，sosfiltfilt），fir=自动长度窗函数 FIR（不支持 order）；zero_phase 不是方法名；归一化按方法选"},
                "target_hz": {"type": "number", "description": "仅 resample：输出采样率 Hz"},
                "seconds": {"type": "number", "description": "仅 remove_baseline：基线时长秒"},
                "drop": {"type": "boolean", "description": "仅 remove_baseline：是否裁掉基线样本"}}, "required": ["op"]}},
        },
            "required": ["source_id", "steps"]},
        "output_schema": {"type": "object"}, **dict(_RO, execution_mode="sequential", estimated_cost="n_samples * n_channels"),
    },
    {
        "name": "clean_artifacts", "version": "1.5",
        "description": "使用坏道检测、ASR 或 ICA+ICLabel 处理 EEG 伪迹，返回处理信号与实际修改摘要。ICA 图展示独立成分的空间权重，ASR 图展示局部前后波形；按返回图的真实用途解释。ICLabel 分类采用已确认电压尺度，ASR 的相对改动可用于推断或原生数值尺度。",
        "input_schema": {"type": "object", "properties": {
            "source_id": _SRC,
            "method": {"type": "string", "enum": CLEANING_METHODS},
            "exclude": {"type": "array", "items": {"type": "string"}, "description": "ica_iclabel：要剔除的 ICLabel 类别，默认 eye blink, muscle artifact, heart beat, line noise, channel noise"},
            "threshold": {"type": "number", "default": 0.8, "description": "ica_iclabel：类别概率阈值"},
            "n_components": {"type": "integer", "description": "ica_iclabel：成分数，省略时采用实际拟合数据的有效秩；已有参考、插值或重复通道可能降低秩"},
            "max_fit_s": {"type": "number", "default": 600, "description": "ica_iclabel：用于拟合的最长记录秒数，保留实际复现参数"},
            "cutoff": {"type": "number", "default": 20, "description": "asr：基于校准统计的重构阈值参数，按采集协议和处理前后读数选择"},
            "action": {"type": "string", "enum": ["interpolate", "drop", "mark"], "default": "interpolate", "description": "bad_channels：坏道处理方式"},
            "ransac": {"type": "boolean", "description": "bad_channels：是否运行 RANSAC，默认在通道 ≥16 且都有标准位置时运行"},
            "plot": {"type": "boolean", "default": True}},
            "required": ["source_id", "method"]},
        "output_schema": {"type": "object"}, **dict(_RO, execution_mode="sequential", estimated_cost="ica: n_channels^2 * n_samples", streams_progress=True),
    },
    {
        "name": "segment_signal", "version": "1.3",
        "description": "按指定时间范围、窗长和步长生成窗口表（返回 n_windows、first_window_s、last_window_s），窗口不跨连续段或 epoch 边界。每窗带源时间、原始时间与 epoch 事件相对时间；max_windows 对全部可用窗均匀选取预算。",
        "input_schema": {"type": "object", "properties": {
            "source_id": _SRC, "window_s": {"type": "number"}, "stride_s": {"type": "number", "description": "默认等于 window_s"},
            "partial": {"type": "string", "enum": ["drop", "pad", "keep"], "default": "drop"},
            "max_windows": {"type": "integer", "description": "只限制预算，均匀抽样，不改时间戳"},
            "start_s": {"type": "number"}, "end_s": {"type": "number"}},
            "required": ["source_id", "window_s"]},
        "output_schema": {"type": "object"}, **_RO,
    },
    {
        "name": "extract_features", "version": "1.6",
        "description": "从窗口表计算 EEG 特征（默认全部 EEG 通道，也可传 channels 直接选取目标 EEG 通道子集，无需前置 preprocess）。通道数 ≤8 时直接返回逐通道均值 channel_means，>8 导联全数组保存在 .npz 供 eeg.load_features 精确计算；relative_bandpower 自动以所传频带之和为分母；connectivity 返回带符号上三角均值 mean_connectivity 与 Top-10 通道对 top_connectivity_pairs。bandpower 采用 Welch PSD（支持 Hann/Hamming）梯形积分；DE 公式为 0.5*log(2πe*var)，支持 de_log_base('2'|'e'|'10')、de_ddof(0|1)、de_order 与 de_filter_scope('window'|'continuous')。",
        "input_schema": {"type": "object", "properties": {
            "windows_id": {"type": "string", "description": "segment_signal 产物 id"},
            "features": {"type": "array", "items": {"type": "string", "enum": ["psd", "bandpower", "de", "hjorth", "band_stats", "spectral_entropy", "asymmetry", "connectivity", "rms", "line_length", "zero_crossing_rate"]}},
            "channels": {"type": "array", "items": {"type": "string"}, "description": "可选：直接筛选目标 EEG 通道子集计算特征与均值；省略时使用全部 EEG 通道"},
            "bands": {"type": "string", "enum": ["standard", "camer_5band", "custom", "custom_bands"], "default": "standard", "description": "standard 的 alpha 为 8–13 Hz，camer_5band 为 8–14 Hz；给出 custom_bands 时忽略此字段"},
            "custom_bands": {"type": "object", "additionalProperties": {"type": "array", "items": {"type": "number"}, "minItems": 2, "maxItems": 2},
                             "description": "用户指定频带，如 {\"alpha\": [8, 12], \"beta\": [13, 30]}；两端点都包含，替代 bands 预设，也用于 libeer_filtfilt 的 DE。asymmetry 需要名为 alpha 的频带"},
            "welch": {"type": "object", "additionalProperties": False, "properties": {
                "segment_s": {"type": "number", "exclusiveMinimum": 0, "description": "Welch 子段秒数，不超过窗长"},
                "overlap": {"type": "number", "minimum": 0, "exclusiveMaximum": 1, "description": "相邻子段重叠比例"},
                "nperseg": {"type": "integer", "minimum": 8, "description": "Welch 子段采样点数（自动换算为 segment_s）"},
                "noverlap": {"type": "integer", "minimum": 0, "description": "相邻子段重叠采样点数（自动换算为 overlap）"},
                "window": {"type": "string", "enum": ["hamming", "hann", "blackman", "boxcar"]}},
                "description": "PSD 估计参数；省略时为 2 s（不超过窗长）Hamming 子段、50% 重叠"},
            "de_method": {"type": "string", "enum": ["libeer_filtfilt", "torcheeg_var"], "default": "libeer_filtfilt"},
            "de_log_base": {"type": "string", "enum": ["2", "e", "10"], "default": "2", "description": "DE 对数底：'2' 为 bit（默认），'e' 为自然对数 ln（nat）"},
            "de_ddof": {"type": "integer", "enum": [0, 1], "description": "DE 方差自由度修正 ddof（0 或 1）；省略时 libeer_filtfilt 用 1，torcheeg_var 用 0"},
            "de_order": {"type": "integer", "minimum": 1, "description": "DE 带通 Butterworth 阶数；省略时 libeer_filtfilt 用 3，torcheeg_var 用 5"},
            "de_filter_scope": {"type": "string", "enum": ["window", "continuous"], "default": "window", "description": "'window' 在每个窗口内滤波；'continuous' 先对整段连续源信号带通滤波再按窗口切分算方差"}},
            "required": ["windows_id", "features"]},
        "output_schema": {"type": "object"},
        **dict(_RO, estimated_cost="n_windows * n_channels", requires={"artifact_kind": {"windows_id": "windows"}}),
    },
    {
        "name": "save_emotion_assessment", "version": "1.3",
        "description": "保存基于EEG特征的情绪审阅。只记录测量发现时 assessment_status=unassessed、label=null；给出候选判断时用 hypothesis，label 取自约定 labels，并在 rationale 写支持与冲突的具体读数。它是分析记录，与模型预测分开保存。时间覆盖由实际窗口派生。",
        "input_schema": {"type": "object", "properties": {
            "features_id": {"type": "string", "description": "extract_features 产生的真实 features 产物 id"},
            "assessment_status": {"type": "string", "enum": ["unassessed", "hypothesis"], "description": "unassessed 保存测量发现但不定情绪；hypothesis 是用户明确要求的候选假设"},
            "labels": {"type": "array", "uniqueItems": True, "items": {"type": "string", "minLength": 1}, "description": "约定的标签空间；unassessed 可省略，不自动填四象限"},
            "label": {"type": ["string", "null"], "description": "hypothesis 必须属于 labels；unassessed 省略或为 null"},
            "rationale": {"type": "string", "minLength": 1, "description": "结合已读取特征、时序和通道差异说明判断依据"},
            "predictions": {"type": "array", "description": "可选逐窗或分段判断，时间由窗口表派生", "items": {
                "type": "object", "additionalProperties": False, "properties": {
                    "window_start": {"type": "integer", "minimum": 0, "description": "起始特征窗口行号，从 0 起"},
                    "window_end": {"type": "integer", "minimum": 0, "description": "包含末窗的结束行号，省略时等于 window_start"},
                    "assessment_status": {"type": "string", "enum": ["unassessed", "hypothesis"], "description": "省略时与整段状态一致"},
                    "label": {"type": ["string", "null"]}, "rationale": {"type": "string"}}, "required": ["window_start"]}}},
            "required": ["features_id", "assessment_status", "rationale"], "additionalProperties": False},
        "output_schema": {"type": "object"},
        **dict(_RO, requires={"artifact_kind": {"features_id": "features"}}),
    },
    # ------------------------------------------------------------ outputs
    {
        "name": "plot", "version": "3.5",
        "description": "绘制波形、PSD、频带时间线或 overview 主图，保存 PNG/SVG/PDF。overview 使用 bandpower 的 features，将关键通道波形、PSD、频带趋势合为 a/b/c。profile=publication 使用投稿字号/线宽，width=single/wide 对应 89/183 mm；默认 screen 适合界面查看。指定范围使用 start_s/end_s，时间线仅展示已计算的完整窗。",
        "input_schema": {"type": "object", "properties": {
            "kind": {"type": "string", "enum": ["raw", "psd", "bandpower_timeline", "overview"]}, "source_id": {"type": "string"},
            "profile": {"type": "string", "enum": ["screen", "publication"], "default": "screen"},
            "width": {"type": "string", "enum": ["single", "wide"], "default": "wide"},
            "start_s": {"type": "number", "description": "相对 source 起点的开始秒数，默认完整范围起点"}, "end_s": {"type": "number", "description": "相对 source 起点的结束秒数，默认完整范围终点"},
            "channels": {"type": "array", "items": {"type": "string"}}, "band": {"type": "string"}},
            "required": ["kind", "source_id"]},
        "output_schema": {"type": "object"}, **_RO,
    },
    {
        "name": "detect_transients", "version": "1.1",
        "description": "按峰幅、半峰宽与最小间隔查找瞬态候选，保存候选区间表；候选是信号测量，不直接给疾病类别。min_amplitude 使用当前源信号的幅值单位。需要滤波时先 preprocess；候选表用 read_artifact 分页读取。",
        "input_schema": {"type": "object", "properties": {
            "source_id": _SRC, "start_s": {"type": "number", "minimum": 0}, "end_s": {"type": "number", "minimum": 0},
            "channels": {"type": "array", "items": {"type": "string"}},
            "min_amplitude": {"type": "number", "minimum": 0, "default": 70},
            "min_width_s": {"type": "number", "minimum": 0, "default": 0.02},
            "max_width_s": {"type": "number", "minimum": 0, "default": 0.2},
            "min_distance_s": {"type": "number", "minimum": 0, "default": 0.2},
            "max_candidates_per_channel": {"type": "integer", "minimum": 1, "default": 50}}, "required": ["source_id"]},
        "output_schema": {"type": "object"}, **_RO,
    },
    {
        "name": "export", "version": "3.5",
        "description": "特征、窗口、候选区间或脚本数据表导出CSV/JSON，信号导出NPY/CSV/EDF（signal_npy/signal_csv/signal_edf），图导出PNG/SVG/PDF。kind=python从真实原生处理产物追溯参数并生成可运行.py，以eeg.call复用同版本工具；需要复现脚本时直接导出。特征CSV保存逐窗特征；PSD数组用read_artifact读取。",
        "input_schema": {"type": "object", "properties": {"kind": {"type": "string", "enum": ["csv", "json", "signal_npy", "signal_csv", "signal_edf", "png", "svg", "pdf", "python"]}, "source_id": {"type": "string"}}, "required": ["kind", "source_id"]},
        "output_schema": {"type": "object"}, **_RO,
    },
    {
        "name": "read_artifact", "version": "1.2",
        "description": "分页读取产物及科学上下文。psd_mean/psd_freqs 返回频率轴，bandpower/de/hjorth/rms 等返回时间窗、原始时间和单位。summary 读元数据，segments 读信号连续段/epoch 坐标，windows 读窗口，predictions 读情绪分段，rows 读CSV/JSON数据表及瞬态候选。",
        "input_schema": {"type": "object", "properties": {
            "artifact_id": {"type": "string"}, "part": {"type": "string", "default": "summary"},
            "start": {"type": "integer", "default": 0}, "limit": {"type": "integer", "default": 20}, "channel": {"type": "string"}},
            "required": ["artifact_id"]},
        "output_schema": {"type": "object"}, **_RO_PAR,
    },
    # ------------------------------------------------------------ scripting & knowledge
    {
        "name": "run_python", "version": "1.3",
        "description": "执行自定义 Python 批处理循环、跨试次差值/比值聚合、统计检验或扩展分析（标准预处理/时间截取优先用 preprocess，全段纯 EEG 质量与工频筛查优先用 inspect_record(quality_scope='full')，标准逐窗特征与选通道/连接性排序优先用 segment_signal+extract_features）。预置 eeg 对象核心接口（import eeg 亦兼容）：eeg.load_signal(id)->(data[C,N],sr,names)（第0维通道、第1维采样点，通道名取自返回的 names）；eeg.load_windows(win_id)->(windows,data[C,N],sr,names)；eeg.load_features(feat_id)->{'arrays':{'bandpower':[W,C,B],...},'windows':list,'channel_names':list,'bands':dict,'summary':dict}；eeg.read_artifact(id,part=...)；eeg.to_mne(id)->Raw；eeg.save_table(rows_or_df,summary,name=...)；eeg.save_figure(fig,summary,title=...)；eeg.save_artifact(kind,data,summary)；eeg.call(tool,**kw)。写文件仅用当前工作目录相对路径（如 'out.npy'/'features.csv'），严禁写 /tmp 等外部路径；所有输出文件由沙箱自动执行有限值与非空核验。",
        "input_schema": {"type": "object", "properties": {
            "code": {"type": "string", "description": "完整可运行的 Python 代码；用 print 输出关键核对数值，用 eeg.save_* 或直接写文件保存交付产物"},
            "timeout_s": {"type": "number", "default": 120, "description": "最长 900"},
            "label": {"type": "string", "description": "一句话说明这段脚本做什么（写入脚本文件头）"}},
            "required": ["code"]},
        "output_schema": {"type": "object", "properties": {"status": {"type": "string"}, "stdout": {"type": "string"}, "artifacts": {"type": "array"}, "manifests": {"type": "array"}, "workspace_files": {"type": "array"}, "files": {"type": "array"}}},
        **dict(_RO, execution_mode="sequential", estimated_cost="script", streams_progress=True, partial_result_on_error=True),
    },
    {
        "name": "search_knowledge", "version": "2.1",
        "description": "检索项目知识与会话文档，返回可引用原文与出处。k 是主匹配数量；笔记的已核对来源链接另带最多两个原文片段，图谱另带最多两个支持片段。默认不传 doc_type 即可同时检索方法/数据集指南（note）、论文（paper）与官方文档（documentation）；仅在明确只要单一类型时才填 doc_type。scope=session 查上传文档，project 查领域知识，all 合并；引用写 [k_id]，查看某篇知识库或上传文档完整正文用 read_document(doc_id=...)。",
        "input_schema": {"type": "object", "properties": {
            "query": {"type": "string"}, "k": {"type": "integer", "default": 5},
            "domain": {"type": "string"}, "doc_type": {"type": "string", "enum": ["note", "paper", "documentation", "document"]},
            "scope": {"type": "string", "enum": ["all", "project", "session"], "default": "all"},
            "tasks": {"type": "array", "items": {"type": "string"}},
            "expand_graph": {"type": "boolean", "default": True}},
            "required": ["query"]},
        "output_schema": {"type": "object", "properties": {"status": {"type": "string"}, "chunks": {"type": "array"}, "facts": {"type": "array"}, "entities": {"type": "array"}}}, **_RO_PAR,
    },
    {
        "name": "knowledge_graph", "version": "1.0",
        "description": "查知识图谱：给一个实体（数据集、设备、模型、方法、论文、频带方案、伪迹…的名字或 id）返回它的关系与证据块；或给 path_from/path_to 找两者之间的关系链（如「Emotiv EPOC 的数据能不能喂 CAMER」→ EPOC —recorded_with← AMIGOS ←evaluated_on— CAMER）。list_types=true 列出全部实体。回答里引用事实的 evidence 块 id。",
        "input_schema": {"type": "object", "properties": {
            "entity": {"type": "string"}, "relation": {"type": "string"}, "depth": {"type": "integer", "default": 1},
            "path_from": {"type": "string"}, "path_to": {"type": "string"}, "list_types": {"type": "boolean", "default": False}}},
        "output_schema": {"type": "object"}, **_RO_PAR,
    },
]
if not CLEANING_METHODS:
    TOOL_DEFINITIONS = [definition for definition in TOOL_DEFINITIONS if definition["name"] != "clean_artifacts"]


def _manifest_view(manifest: dict, include_labels: bool = False) -> dict:
    visible = dict(manifest, labels_available=bool(manifest.get("labels")))
    segments = visible.pop("segments", [])
    if manifest.get("signal_kind") == "epochs":
        visible.update(n_segments=len(segments), segments_preview=segments if len(segments) <= 4 else segments[:2] + segments[-2:],
                       time_axis="packed epochs; boundaries are discontinuous",
                       epoch_tmin_range_s=[min(s["epoch_tmin_s"] for s in segments), max(s["epoch_tmin_s"] for s in segments)])
    if not include_labels:
        visible.pop("labels", None)
    return visible


def _compact_range_quality(rq: dict) -> dict:
    out = {}
    for k, v in rq.items():
        if isinstance(v, float):
            out[k] = round(v, 6)
        elif k == "channels" and isinstance(v, list):
            out[k] = [
                {ck: (round(cv, 6) if isinstance(cv, float) else cv) for ck, cv in row.items()}
                for row in v
            ]
        elif k == "top_line_noise_channels" and isinstance(v, list):
            out[k] = [
                {ck: (round(cv, 6) if isinstance(cv, float) else cv) for ck, cv in row.items()}
                for row in v
            ]
        else:
            out[k] = v
    return out


def _run_inspect(a: dict) -> dict:
    if a.get("manifest_id"):
        manifest = load_manifest(a["manifest_id"])
        if a.get("trial_index") is not None and a["trial_index"] != manifest.get("trial_index"):
            manifest = update_record_metadata(manifest["manifest_id"], trial_index=a["trial_index"])["manifest"]
    else:
        manifest = inspect_record(path=a["path"], sample_rate_hz=a.get("sample_rate_hz"),
                                  channel_names=a.get("channel_names"), trial_index=a.get("trial_index"))
    subrange = any(a.get(key) is not None for key in ("start_s", "end_s", "channels"))
    eeg_only = bool(a.get("eeg_only", True))
    if subrange:
        rq = quality_summary(manifest["manifest_id"], a.get("start_s"), a.get("end_s"), a.get("channels"), eeg_only=eeg_only)
        view = _manifest_view(manifest, a.get("include_labels", False))
        prev_scope = (manifest.get("quality") or {}).get("scope", "initial_sample")
        view["quality"] = {"scope": prev_scope, "superseded_by": "range_quality"}
        return {"status": "ok", "range_quality": _compact_range_quality(rq), "manifest": view}
    if a.get("quality_scope") == "full" or ("eeg_only" in a and not eeg_only):
        manifest["quality"] = quality_summary(manifest["manifest_id"], eeg_only=eeg_only)
        save_manifest(manifest)
    return {"status": "ok", "manifest": _manifest_view(manifest, a.get("include_labels", False))}


def _run_upload(a: dict, sid: str | None) -> dict:
    result = register_upload(a["path"], sid, a.get("sample_rate_hz"), a.get("channel_names"), a.get("trial_index"))
    if result["manifest"]["modality"] == "eeg":
        result["manifest"] = _manifest_view(result["manifest"])
    return result


def _run_metadata(a: dict) -> dict:
    result = update_record_metadata(a["manifest_id"], sample_rate_hz=a.get("sample_rate_hz"), channel_names=a.get("channel_names"),
                                    unit=a.get("unit"), video_role=a.get("video_role"), sync_offset_s=a.get("sync_offset_s"),
                                    dataset=a.get("dataset"), reference=a.get("reference"), baseline_duration_s=a.get("baseline_duration_s"),
                                    label_names=a.get("label_names"), task_mode=a.get("task_mode"), preprocessing=a.get("preprocessing"))
    result["manifest"] = _manifest_view(result["manifest"])
    return result


def _run_recognition(a: dict, sid: str | None) -> dict:
    result = recognize_emotion(**a, _session_id=sid)
    result["manifests"] = [_manifest_view(manifest) for manifest in result["manifests"]]
    return result


def _run_compat(a: dict) -> dict:
    m = load_manifest(a["manifest_id"])
    m["compat"] = check_model_compat(m)
    save_manifest(m)
    return {"status": "ok", "compat": m["compat"]}


def _run_clean(a: dict) -> dict:
    if a["method"] not in CLEANING_METHODS:
        raise ImportError(f"{a['method']} 缺少依赖：{', '.join(CLEANING_MISSING.get(a['method'], []))}")
    return clean_artifacts(a["source_id"], a["method"], exclude=a.get("exclude"), threshold=a.get("threshold", 0.8),
                            n_components=a.get("n_components"), max_fit_s=a.get("max_fit_s", 600.0), cutoff=a.get("cutoff", 20.0),
                           action=a.get("action", "interpolate"), ransac=a.get("ransac"), plot=a.get("plot", True))


DISPATCH: dict[str, Callable[..., dict]] = {
    "analyze_signal": lambda a, sid: analyze_signal(a,sid),
    "workspace_quality": lambda a, sid: workspace_quality(a["workspace_id"],sid,a.get("pattern"),a.get("path",""),a.get("sample_rate_hz")),
    "workspace_files": lambda a, sid: workspace_files(a, a.get("workspace_id")),
    "list_files": lambda a, sid: list_files(a.get("pattern"), a.get("kind", "eeg"), a.get("root"), a.get("limit", 50), True, sid),
    "read_file": lambda a, sid: read_file(a["path"], a.get("offset", 1), a.get("limit", 200), sid, a.get("workspace_id"), a.get("char_offset", 0)),
    "write_file": lambda a, sid: write_file(a.get("workspace_id"), a["path"], a["content"], a.get("overwrite", False)),
    "edit_file": lambda a, sid: edit_file(a.get("workspace_id"), a["path"], a["old_text"], a["new_text"], a.get("replace_all", False)),
    "save_to_workspace": lambda a, sid: save_to_workspace(a.get("workspace_id"), a["artifact_id"], a["path"], a.get("overwrite", False), a.get("format")),
    "read_document": lambda a, sid: read_document(a.get("manifest_id") or a.get("doc_id") or "", a.get("page", 1), a.get("limit", 3), a.get("offset", 0), sid),
    "register_attachment": lambda a, sid: register_attachment(a["path"], sid),
    "register_upload": lambda a, sid: _run_upload(a, sid),
    "inspect_record": lambda a, sid: _run_inspect(a),
    "check_model_compat": lambda a, sid: _run_compat(a),
    "update_record_metadata": lambda a, sid: _run_metadata(a),
    "recognize_emotion": lambda a, sid: _run_recognition(a, sid),
    "list_models": lambda a, sid: list_models(a.get("task")),
    "route_model": lambda a, sid: route_model(a["task"], load_manifest(a["manifest_id"]),
                                            load_manifest(a["video_manifest_id"]) if a.get("video_manifest_id") else None,
                                            a.get("video_role", "unknown"), a.get("sync_offset_s"), a.get("model_id"),
                                            start_s=a.get("start_s"), end_s=a.get("end_s"), max_trials=a.get("max_trials")),
    "run_model": lambda a, sid: run_model(a["source_id"], a["model_id"], sid, a.get("start_s"), a.get("end_s"),
                                         a.get("max_trials"), a.get("timeout_s", 300), a.get("video_manifest_id"),
                                         a.get("video_role", "unknown"), a.get("sync_offset_s")),
    "device_lookup": lambda a, sid: device_lookup(a.get("vendor"), a.get("model"), a.get("n_channels"), a.get("sampling_rate_hz")),
    "preprocess": lambda a, sid: preprocess(a["source_id"], a["steps"]),
    "clean_artifacts": lambda a, sid: _run_clean(a),
    "segment_signal": lambda a, sid: segment_signal(a["source_id"], a["window_s"], a.get("stride_s"), a.get("partial", "drop"),
                                                    a.get("max_windows"), a.get("start_s"), a.get("end_s")),
    "extract_features": lambda a, sid: extract_features(a["windows_id"], a["features"], a.get("bands", "standard"), a.get("de_method", "libeer_filtfilt"),
                                                        a.get("custom_bands"), a.get("welch"),
                                                        a.get("de_log_base", "2"), a.get("de_ddof"), a.get("de_order"),
                                                        a.get("de_filter_scope", "window"), a.get("channels")),
    "save_emotion_assessment": lambda a, sid: save_emotion_assessment(a["features_id"], a.get("labels", []), a.get("label"), a["rationale"], a.get("predictions"), a["assessment_status"]),
    "plot": lambda a, sid: plot(a["kind"], a["source_id"], a.get("start_s"), a.get("end_s"), a.get("channels"), a.get("band"), a.get("profile", "screen"), a.get("width", "wide")),
    "detect_transients": lambda a, sid: detect_transients(a["source_id"], a.get("start_s"), a.get("end_s"), a.get("channels"),
                                                       a.get("min_amplitude", 70), a.get("min_width_s", .02), a.get("max_width_s", .2),
                                                       a.get("min_distance_s", .2), a.get("max_candidates_per_channel", 50)),
    "export": lambda a, sid: export(a["kind"], a["source_id"]),
    "read_artifact": lambda a, sid: read_artifact(a["artifact_id"], a.get("part", "summary"), a.get("start", 0), a.get("limit", 20), a.get("channel")),
    "run_python": lambda a, sid: run_python(a["code"], sid, a.get("timeout_s"), a.get("label"), a.get("workspace_id")),
    "search_knowledge": lambda a, sid: search_knowledge(a["query"], a.get("k", 5), a.get("domain"), a.get("tasks"), a.get("doc_type"), a.get("expand_graph", True), sid, a.get("scope", "all")),
    "knowledge_graph": lambda a, sid: knowledge_graph(a.get("entity"), a.get("relation"), a.get("depth", 1), a.get("path_from"), a.get("path_to"), a.get("list_types", False)),
}


def run_tool(name: str, args: dict) -> dict:
    # Gateway registration reads the newly uploaded file before it belongs to the conversation.
    if name in {"register_upload", "register_attachment"}:
        return _run_tool(name, args)
    from eegagent.worker.files import access_scope
    with access_scope(args.get("_session_id"), args.get("_workspace_id")):
        return _run_tool(name, args)


def _uniq_str(items) -> list[str]:
    out: list[str] = []
    seen: set[str] = set()
    for item in items:
        if isinstance(item, str) and item and item not in seen:
            seen.add(item)
            out.append(item)
    return out


def _pair_float(val) -> list[float] | None:
    import math
    if isinstance(val, (list, tuple)) and len(val) == 2:
        try:
            a, b = float(val[0]), float(val[1])
            if math.isfinite(a) and math.isfinite(b):
                return [round(a, 6), round(b, 6)]
        except (TypeError, ValueError):
            return None
    return None


def empty_execution_evidence(name: str, raw_args: dict | None = None) -> dict:
    a = raw_args or {}
    in_manifests: list[str] = []
    in_artifacts: list[str] = []
    for k in ("manifest_id", "eeg_manifest_id", "video_manifest_id"):
        v = a.get(k)
        if isinstance(v, str) and v.startswith("sig_"):
            in_manifests.append(v)
    for k in ("windows_id", "features_id", "artifact_id"):
        v = a.get(k)
        if isinstance(v, str) and v.startswith("art_"):
            in_artifacts.append(v)
    src = a.get("source_id")
    if isinstance(src, str):
        if src.startswith("sig_"):
            in_manifests.append(src)
        elif src.startswith("art_"):
            in_artifacts.append(src)
    return {
        "tool": name,
        "succeeded": False,
        "lineage": {
            "input_manifest_ids": _uniq_str(in_manifests),
            "input_artifact_ids": _uniq_str(in_artifacts),
            "produced_manifest_ids": [],
            "produced_artifact_ids": [],
            "workspace_writes": [],
        },
        "coverage": {
            "scope": "none",
            "observed_time_range_s": None,
            "n_windows": None,
            "first_window_s": None,
            "last_window_s": None,
        },
        "channels": {
            "n_channels": 0,
            "channel_names": [],
            "channel_types": [],
            "includes_non_eeg": False,
        },
        "effective_params": {
            "sample_rate_hz": None,
            "steps": [],
        },
        "integrity": {
            "all_finite": True,
            "empty_payload": False,
            "nan_count": 0,
            "inf_count": 0,
            "null_numeric_count": 0,
            "checked_files": [],
        },
    }


def _safe_load_manifest(manifest_id: str | None) -> dict | None:
    if not manifest_id or not isinstance(manifest_id, str) or not manifest_id.startswith("sig_"):
        return None
    try:
        return load_manifest(manifest_id)
    except Exception:  # noqa: BLE001
        return None


def _safe_load_artifact(artifact_id: str | None) -> dict | None:
    if not artifact_id or not isinstance(artifact_id, str) or not artifact_id.startswith("art_"):
        return None
    try:
        from eegagent.worker.store import load_artifact
        return load_artifact(artifact_id)
    except Exception:  # noqa: BLE001
        return None


def _artifact_checked_entry(record: dict) -> dict | None:
    from pathlib import Path
    from eegagent.worker.sandbox import verify_file_entry
    from eegagent.worker.store import relocate, sha256_of_file
    uri = record.get("uri")
    art_id = str(record.get("artifact_id") or "")
    if not uri:
        return None
    path = Path(relocate(uri))
    if not path.exists() or not path.is_file():
        return None
    summary = record.get("summary") or {}
    insp = summary.get("inspection") if isinstance(summary, dict) else None
    if isinstance(insp, dict) and "finite" in insp:
        try:
            size = int(insp.get("size_bytes", path.stat().st_size))
        except OSError:
            size = 0
        sha = insp.get("sha256") or summary.get("sha256") or ""
        if not sha:
            try:
                sha = sha256_of_file(path)
            except OSError:
                sha = ""
        return {
            "path": str(path),
            "artifact_id": art_id,
            "ext": str(insp.get("ext") or path.suffix.lstrip(".").lower()),
            "size_bytes": size,
            "sha256": str(sha),
            "finite": bool(insp.get("finite", True)),
            "empty_payload": bool(insp.get("empty_payload", size == 0)),
            "nan_count": int(insp.get("nan_count", 0)),
            "inf_count": int(insp.get("inf_count", 0)),
            "null_numeric_count": int(insp.get("null_numeric_count", 0)),
            "non_finite_paths": [str(p) for p in (insp.get("non_finite_paths") or [])][:5],
        }
    return verify_file_entry(path, artifact_id=art_id)


def _build_execution_evidence(name: str, raw_args: dict, result: dict, internal: dict | None = None) -> dict:
    from pathlib import Path
    from eegagent.worker.channels import guess_channel_type
    from eegagent.worker.processing import _norm
    from eegagent.worker.sandbox import verify_file_entry

    internal = internal or {}
    succeeded = (result.get("status") == "ok") and ("error" not in result)
    artifacts = ([result["artifact"]] if isinstance(result.get("artifact"), dict) else []) + [
        r for r in (result.get("artifacts") or []) if isinstance(r, dict)
    ]
    produced_artifact_ids = _uniq_str(r.get("artifact_id") for r in artifacts)
    produced_art_set = set(produced_artifact_ids)

    # ---- 1. Lineage ----
    prod_manifests: list[str] = []
    res_manifest = result.get("manifest") if isinstance(result.get("manifest"), dict) else None
    if name in {"register_upload", "register_attachment"} and res_manifest:
        prod_manifests.append(res_manifest.get("manifest_id", ""))
    elif name == "inspect_record" and res_manifest:
        req_mid = raw_args.get("manifest_id")
        if not req_mid or res_manifest.get("manifest_id") != req_mid:
            prod_manifests.append(res_manifest.get("manifest_id", ""))
    elif name == "update_record_metadata" and res_manifest:
        prev_mid = result.get("previous_manifest_id")
        if prev_mid and res_manifest.get("manifest_id") != prev_mid:
            prod_manifests.append(res_manifest.get("manifest_id", ""))
    elif name == "analyze_signal" and res_manifest and not raw_args.get("manifest_id"):
        prod_manifests.append(res_manifest.get("manifest_id", ""))
    elif name == "recognize_emotion" and not raw_args.get("manifest_id") and not raw_args.get("eeg_manifest_id"):
        for m in result.get("manifests") or []:
            if isinstance(m, dict):
                prod_manifests.append(m.get("manifest_id", ""))
    elif name == "workspace_quality" and artifacts:
        for r in artifacts:
            prod_manifests.extend(r.get("source_manifest_ids") or [])
    elif name == "run_python":
        for m in result.get("manifests") or []:
            if isinstance(m, dict):
                prod_manifests.append(m.get("manifest_id", ""))
    produced_manifest_ids = _uniq_str(prod_manifests)
    newly_minted_manifests = set(produced_manifest_ids) - {
        str(raw_args.get(k)) for k in ("manifest_id", "eeg_manifest_id", "video_manifest_id", "source_id") if raw_args.get(k)
    }

    in_manifests: list[str] = []
    for k in ("manifest_id", "eeg_manifest_id", "video_manifest_id"):
        v = raw_args.get(k)
        if isinstance(v, str) and v.startswith("sig_"):
            in_manifests.append(v)
    src_arg = raw_args.get("source_id")
    if isinstance(src_arg, str) and src_arg.startswith("sig_"):
        in_manifests.append(src_arg)
    if isinstance(result.get("previous_manifest_id"), str):
        in_manifests.append(result["previous_manifest_id"])
    in_manifests.extend(internal.get("source_manifest_ids") or [])
    for sub in internal.get("sub_evidences") or []:
        in_manifests.extend(((sub.get("lineage") or {}).get("input_manifest_ids") or []))
    if name not in {"register_upload", "register_attachment", "workspace_quality"}:
        for r in artifacts:
            for mid in r.get("source_manifest_ids") or []:
                if mid not in newly_minted_manifests:
                    in_manifests.append(mid)
    if name == "save_to_workspace" and isinstance(raw_args.get("artifact_id"), str):
        src_art = _safe_load_artifact(raw_args["artifact_id"])
        if src_art:
            in_manifests.extend(src_art.get("source_manifest_ids") or [])
    input_manifest_ids = _uniq_str(m for m in in_manifests if m not in newly_minted_manifests)

    in_artifacts: list[str] = []
    for k in ("windows_id", "features_id", "artifact_id"):
        v = raw_args.get(k)
        if isinstance(v, str) and v.startswith("art_"):
            in_artifacts.append(v)
    if isinstance(src_arg, str) and src_arg.startswith("art_"):
        in_artifacts.append(src_arg)
    for pid in internal.get("parent_artifact_ids") or []:
        if pid not in produced_art_set:
            in_artifacts.append(pid)
    for sub in internal.get("sub_evidences") or []:
        for pid in ((sub.get("lineage") or {}).get("input_artifact_ids") or []):
            if pid not in produced_art_set:
                in_artifacts.append(pid)
    for r in artifacts:
        for pid in r.get("parent_artifact_ids") or []:
            if pid not in produced_art_set:
                in_artifacts.append(pid)
    input_artifact_ids = _uniq_str(in_artifacts)

    ws_writes: list[str] = []
    wf = result.get("workspace_file")
    if isinstance(wf, dict) and wf.get("path"):
        ws_writes.append(str(wf["path"]))
    for item in result.get("workspace_files") or []:
        if isinstance(item, dict) and item.get("path"):
            ws_writes.append(str(item["path"]))
    if name == "workspace_files" and raw_args.get("action") == "mkdir" and raw_args.get("destination"):
        ws_writes.append(str(raw_args["destination"]))
    workspace_writes = _uniq_str(ws_writes)

    # Resolve reference EEG manifest for duration / channel type lookup
    ref_manifest: dict | None = None
    if res_manifest and res_manifest.get("modality") == "eeg":
        ref_manifest = res_manifest
    if ref_manifest is None:
        for mid in [*input_manifest_ids, *produced_manifest_ids]:
            cand = _safe_load_manifest(mid)
            if cand and cand.get("modality") == "eeg":
                ref_manifest = cand
                break
    src_dur = float(ref_manifest["duration_s"]) if (ref_manifest and ref_manifest.get("duration_s") is not None) else None

    # ---- 2. Effective Params (sample_rate_hz & steps) ----
    summary = result.get("summary") if isinstance(result.get("summary"), dict) else {}
    primary_art = result.get("artifact") if isinstance(result.get("artifact"), dict) else (artifacts[0] if artifacts else {})
    sr_val = (
        summary.get("sample_rate_hz")
        or ((primary_art.get("signal") or {}).get("sample_rate_hz") if isinstance(primary_art, dict) else None)
        or ((primary_art.get("summary") or {}).get("sample_rate_hz") if isinstance(primary_art, dict) else None)
        or (res_manifest.get("sample_rate_hz") if res_manifest else None)
    )
    observations = internal.get("observations") or []
    sub_evidences = internal.get("sub_evidences") or []
    if sr_val is None:
        for obs in reversed(observations):
            if obs.get("sample_rate_hz"):
                sr_val = obs["sample_rate_hz"]
                break
    if sr_val is None:
        for sub in reversed(sub_evidences):
            sub_sr = (sub.get("effective_params") or {}).get("sample_rate_hz")
            if sub_sr:
                sr_val = sub_sr
                break
    if sr_val is None and ref_manifest and ref_manifest.get("sample_rate_hz"):
        sr_val = ref_manifest["sample_rate_hz"]
    sample_rate_hz = float(sr_val) if sr_val is not None else None

    step_tokens: list[str] = []
    for r in artifacts:
        prov = r.get("provenance") or {}
        for st in prov.get("steps") or []:
            if isinstance(st, str):
                step_tokens.append(st)
    for sub in sub_evidences:
        for st in ((sub.get("effective_params") or {}).get("steps") or []):
            if isinstance(st, str):
                step_tokens.append(st)

    # ---- 3. Coverage ----
    scope = "none"
    observed_tr: list[float] | None = None
    n_windows: int | None = None
    first_win: list[float] | None = None
    last_win: list[float] | None = None
    tol = max(0.05, (2.0 / sample_rate_hz) if (sample_rate_hz and sample_rate_hz > 0) else 0.05)

    def _analysis_original_span(art: dict | None) -> list[float] | None:
        if not isinstance(art, dict):
            return None
        an = art.get("analysis") if isinstance(art.get("analysis"), dict) else {}
        direct = _pair_float(an.get("original_recording_time_range_s"))
        if direct:
            return direct
        ranges = an.get("original_time_ranges_s") or an.get("original_time_ranges_s_preview") or []
        if isinstance(ranges, list) and ranges:
            r0 = _pair_float(ranges[0].get("original_time_range_s")) if isinstance(ranges[0], dict) else None
            r1 = _pair_float(ranges[-1].get("original_time_range_s")) if isinstance(ranges[-1], dict) else None
            if r0 and r1:
                return [r0[0], r1[1]]
        cov = an.get("coverage") if isinstance(an.get("coverage"), dict) else {}
        return _pair_float(cov.get("span_s")) or _pair_float(art.get("time_range_s"))

    def _span_is_full(tr: list[float] | None) -> bool:
        if not tr or src_dur is None:
            return True
        return tr[0] <= tol and (src_dur - tr[1]) <= tol

    def _source_art_is_subrange(art_id: str | None) -> bool:
        art = _safe_load_artifact(art_id)
        if not art:
            return False
        span = _analysis_original_span(art)
        if span and src_dur is not None:
            if span[0] > tol or (src_dur - span[1]) > tol:
                return True
        ws = ((art.get("summary") or {}).get("window_support") or {})
        if ws.get("truncated_by_max_windows"):
            return True
        p = ((art.get("provenance") or {}).get("params") or {})
        if p.get("start_s") is not None and float(p["start_s"]) > tol:
            return True
        if p.get("end_s") is not None and src_dur is not None and float(p["end_s"]) < src_dur - tol:
            return True
        return False

    if name in {"inspect_record", "register_upload"}:
        if isinstance(result.get("range_quality"), dict):
            rq = result["range_quality"]
            observed_tr = _pair_float(rq.get("sample_time_range_s"))
            scope = "full_record" if rq.get("scope") == "full_record" else "selected_range"
            step_tokens.append("quality_range")
        elif res_manifest and isinstance(res_manifest.get("quality"), dict):
            q = res_manifest["quality"]
            observed_tr = _pair_float(q.get("sample_time_range_s"))
            qs = q.get("scope")
            if qs == "selected_signal_range":
                qs = "selected_range"
            if qs == "full":
                qs = "full_record"
            if qs in ("initial_sample", "selected_range", "full_record"):
                scope = qs
                step_tokens.append(f"quality_{qs}")
            elif raw_args.get("quality_scope") == "full" and observed_tr is not None:
                scope = "full_record"
                step_tokens.append("quality_full_record")
    elif name == "segment_signal":
        n_windows = int(summary["n_windows"]) if summary.get("n_windows") is not None else None
        first_win = _pair_float(summary.get("first_window_s"))
        last_win = _pair_float(summary.get("last_window_s"))
        observed_tr = _pair_float(summary.get("actual_covered_s")) or _pair_float(primary_art.get("time_range_s"))
        ws = summary.get("window_support") or {}
        req_sub = (
            bool(ws.get("truncated_by_max_windows"))
            or (raw_args.get("start_s") is not None and float(raw_args["start_s"]) > tol)
            or (raw_args.get("end_s") is not None and src_dur is not None and float(raw_args["end_s"]) < src_dur - tol)
            or (isinstance(src_arg, str) and src_arg.startswith("art_") and _source_art_is_subrange(src_arg))
        )
        scope = "selected_range" if req_sub else "full_record"
    elif name == "extract_features":
        n_windows = int(summary["n_windows"]) if summary.get("n_windows") is not None else None
        first_win = _pair_float(summary.get("first_window_s"))
        last_win = _pair_float(summary.get("last_window_s"))
        observed_tr = (
            [first_win[0], last_win[1]] if (first_win and last_win)
            else _pair_float(primary_art.get("time_range_s"))
        )
        win_id = raw_args.get("windows_id")
        scope = "selected_range" if _source_art_is_subrange(win_id) else "full_record"
    elif name in {"preprocess", "clean_artifacts"}:
        observed_tr = _analysis_original_span(primary_art)
        has_crop = any(isinstance(st, dict) and st.get("op") == "crop" for st in (raw_args.get("steps") or []))
        if observed_tr is not None:
            if has_crop or not _span_is_full(observed_tr):
                scope = "selected_range"
            else:
                scope = "full_record"
    elif name == "analyze_signal":
        observed_tr = _pair_float(summary.get("time_range_s"))
        n_windows = int(summary["n_windows"]) if summary.get("n_windows") is not None else None
        for r in artifacts:
            rs = r.get("summary") or {}
            if first_win is None and rs.get("first_window_s"):
                first_win = _pair_float(rs.get("first_window_s"))
            if last_win is None and rs.get("last_window_s"):
                last_win = _pair_float(rs.get("last_window_s"))
        if observed_tr is not None:
            req_sub = (raw_args.get("start_s") is not None or raw_args.get("end_s") is not None) and not _span_is_full(observed_tr)
            scope = "selected_range" if req_sub else "full_record"
    elif name in {"plot", "detect_transients", "run_model", "recognize_emotion", "export", "save_emotion_assessment"}:
        observed_tr = _pair_float(summary.get("time_range_s")) or _pair_float(primary_art.get("time_range_s"))
        if summary.get("n_windows") is not None:
            n_windows = int(summary["n_windows"])
        first_win = _pair_float(summary.get("first_window_s"))
        last_win = _pair_float(summary.get("last_window_s"))
        if observed_tr is None:
            for r in artifacts:
                if r.get("time_range_s"):
                    observed_tr = _pair_float(r.get("time_range_s"))
                rs = r.get("summary") or {}
                if n_windows is None and rs.get("n_windows") is not None:
                    n_windows = int(rs["n_windows"])
                if first_win is None and rs.get("first_window_s"):
                    first_win = _pair_float(rs.get("first_window_s"))
                if last_win is None and rs.get("last_window_s"):
                    last_win = _pair_float(rs.get("last_window_s"))
        if observed_tr is None and name in {"export", "save_emotion_assessment"}:
            parent_id = raw_args.get("source_id") or raw_args.get("features_id")
            parent_art = _safe_load_artifact(parent_id)
            if parent_art:
                ps = parent_art.get("summary") or {}
                first_win = first_win or _pair_float(ps.get("first_window_s"))
                last_win = last_win or _pair_float(ps.get("last_window_s"))
                if n_windows is None and ps.get("n_windows") is not None:
                    n_windows = int(ps["n_windows"])
                observed_tr = (
                    [first_win[0], last_win[1]] if (first_win and last_win)
                    else _pair_float(ps.get("actual_covered_s")) or _pair_float(parent_art.get("time_range_s"))
                )
        if observed_tr is not None:
            parent_ref = raw_args.get("source_id") or raw_args.get("features_id")
            sub_req = (
                (raw_args.get("start_s") is not None and float(raw_args["start_s"]) > tol)
                or (raw_args.get("end_s") is not None and src_dur is not None and float(raw_args["end_s"]) < src_dur - tol)
                or (raw_args.get("max_trials") is not None)
                or (isinstance(parent_ref, str) and parent_ref.startswith("art_") and _source_art_is_subrange(parent_ref))
                or (not _span_is_full(observed_tr) and name in {"plot", "detect_transients"})
            )
            scope = "selected_range" if sub_req else "full_record"
    elif name == "workspace_quality":
        if int(summary.get("measured", 0) or 0) > 0:
            scope = "full_record"
    elif name == "run_python":
        spans: list[list[float]] = []
        scopes_seen: set[str] = set()
        for obs in observations:
            if obs.get("scope") in ("full_record", "selected_range", "initial_sample"):
                scopes_seen.add(obs["scope"])
            tr = _pair_float(obs.get("time_range_s"))
            if tr:
                spans.append(tr)
            if obs.get("n_windows") is not None:
                n_windows = int(obs["n_windows"])
            if obs.get("first_window_s") and first_win is None:
                first_win = _pair_float(obs.get("first_window_s"))
            if obs.get("last_window_s"):
                last_win = _pair_float(obs.get("last_window_s"))
        for sub in sub_evidences:
            sc = (sub.get("coverage") or {})
            if sc.get("scope") in ("full_record", "selected_range", "initial_sample"):
                scopes_seen.add(sc["scope"])
            tr = _pair_float(sc.get("observed_time_range_s"))
            if tr:
                spans.append(tr)
            if sc.get("n_windows") is not None:
                n_windows = int(sc["n_windows"])
            if sc.get("first_window_s") and first_win is None:
                first_win = _pair_float(sc.get("first_window_s"))
            if sc.get("last_window_s"):
                last_win = _pair_float(sc.get("last_window_s"))
        for r in artifacts:
            tr = _pair_float(r.get("time_range_s"))
            if tr:
                spans.append(tr)
        if spans:
            observed_tr = [min(s[0] for s in spans), max(s[1] for s in spans)]
        if "full_record" in scopes_seen:
            scope = "full_record"
        elif "selected_range" in scopes_seen:
            scope = "selected_range"
        elif "initial_sample" in scopes_seen:
            scope = "initial_sample"
        elif observed_tr is not None:
            scope = "full_record" if _span_is_full(observed_tr) else "selected_range"

    # ---- 4. Channels ----
    ch_names: list[str] = []
    ch_types: list[str] = []
    if name == "inspect_record" and isinstance(result.get("range_quality"), dict) and raw_args.get("channels"):
        ch_names = [str(c) for c in (result["range_quality"].get("channels") or [])]
    elif name in {"preprocess", "clean_artifacts"} and isinstance(primary_art.get("signal"), dict):
        sig = primary_art["signal"]
        ch_names = [str(c) for c in (sig.get("channel_names") or [])]
        ch_types = [str(t).lower() for t in (sig.get("channel_types") or [])]
    elif name in {"segment_signal", "extract_features", "plot", "detect_transients", "run_model"}:
        raw_chs = summary.get("channel_names") or summary.get("channels") or []
        ch_names = [str(c) for c in raw_chs]
    elif name == "analyze_signal":
        fb = summary.get("features") if isinstance(summary.get("features"), dict) else {}
        raw_chs = fb.get("channel_names") or (res_manifest.get("channel_names") if res_manifest else []) or []
        ch_names = [str(c) for c in raw_chs]
    elif name == "run_python":
        for r in reversed(artifacts):
            sig = r.get("signal") or {}
            rs = r.get("summary") or {}
            if sig.get("channel_names"):
                ch_names = [str(c) for c in sig["channel_names"]]
                ch_types = [str(t).lower() for t in (sig.get("channel_types") or [])]
                break
            if rs.get("channel_names"):
                ch_names = [str(c) for c in rs["channel_names"]]
                break
        if not ch_names:
            for obs in reversed(observations):
                if obs.get("channel_names"):
                    ch_names = [str(c) for c in obs["channel_names"]]
                    ch_types = [str(t).lower() for t in (obs.get("channel_types") or [])]
                    break
        if not ch_names:
            for sub in reversed(sub_evidences):
                sc = sub.get("channels") or {}
                if sc.get("channel_names"):
                    ch_names = [str(c) for c in sc["channel_names"]]
                    ch_types = [str(t).lower() for t in (sc.get("channel_types") or [])]
                    break
    elif name in {"inspect_record", "register_upload", "update_record_metadata", "check_model_compat", "route_model"} and ref_manifest:
        ch_names = [str(c) for c in (ref_manifest.get("channel_names") or [])]
        ch_types = [str(t).lower() for t in (ref_manifest.get("channel_types") or [])]

    if ch_names and len(ch_types) != len(ch_names):
        type_map: dict[str, str] = {}
        norm_map: dict[str, str] = {}
        if ref_manifest and ref_manifest.get("channel_names") and ref_manifest.get("channel_types"):
            for cn, ct in zip(ref_manifest["channel_names"], ref_manifest["channel_types"]):
                type_map[str(cn)] = str(ct).lower()
                norm_map[_norm(str(cn))] = str(ct).lower()
        ch_types = []
        for cn in ch_names:
            mapped = type_map.get(cn) or norm_map.get(_norm(cn))
            if mapped:
                ch_types.append(mapped)
            else:
                ch_types.append(str(guess_channel_type(cn)).lower())

    includes_non_eeg = any(t != "eeg" for t in ch_types)

    # ---- 5. Integrity ----
    checked_files: list[dict] = []
    seen_paths: set[str] = set()
    for r in artifacts:
        entry = _artifact_checked_entry(r)
        if entry is not None:
            checked_files.append(entry)
            seen_paths.add(entry["path"])
    if name in {"write_file", "edit_file", "save_to_workspace"} and isinstance(result.get("path"), str):
        wp = Path(result["path"])
        if str(wp) not in seen_paths and wp.exists() and wp.is_file():
            entry = verify_file_entry(wp, artifact_id=str(result.get("artifact_id") or ""))
            if entry is not None:
                checked_files.append(entry)
                seen_paths.add(entry["path"])
    if name == "run_python" and result.get("workspace_files") and raw_args.get("workspace_id"):
        try:
            from eegagent.worker.workspaces import load as load_ws, resolve as resolve_ws
            ws_rec = load_ws(raw_args["workspace_id"])
            for item in result.get("workspace_files") or []:
                if isinstance(item, dict) and item.get("path"):
                    wp = resolve_ws(ws_rec, item["path"])
                    if str(wp) not in seen_paths and wp.exists() and wp.is_file():
                        entry = verify_file_entry(wp, artifact_id=str(item.get("artifact_id") or ""))
                        if entry is not None:
                            checked_files.append(entry)
                            seen_paths.add(entry["path"])
        except Exception:  # noqa: BLE001
            pass

    nan_count = sum(int(f["nan_count"]) for f in checked_files)
    inf_count = sum(int(f["inf_count"]) for f in checked_files)
    null_numeric_count = sum(int(f["null_numeric_count"]) for f in checked_files)
    empty_payload = any(bool(f["empty_payload"]) for f in checked_files)
    all_finite = all(bool(f["finite"]) for f in checked_files)
    if summary.get("finite") is False:
        all_finite = False

    return {
        "tool": name,
        "succeeded": succeeded,
        "lineage": {
            "input_manifest_ids": input_manifest_ids,
            "input_artifact_ids": input_artifact_ids,
            "produced_manifest_ids": produced_manifest_ids,
            "produced_artifact_ids": produced_artifact_ids,
            "workspace_writes": workspace_writes,
        },
        "coverage": {
            "scope": scope,
            "observed_time_range_s": observed_tr,
            "n_windows": n_windows,
            "first_window_s": first_win,
            "last_window_s": last_win,
        },
        "channels": {
            "n_channels": len(ch_names),
            "channel_names": ch_names,
            "channel_types": ch_types,
            "includes_non_eeg": includes_non_eeg,
        },
        "effective_params": {
            "sample_rate_hz": sample_rate_hz,
            "steps": _uniq_str(step_tokens),
        },
        "integrity": {
            "all_finite": all_finite,
            "empty_payload": empty_payload,
            "nan_count": nan_count,
            "inf_count": inf_count,
            "null_numeric_count": null_numeric_count,
            "checked_files": checked_files,
        },
    }


def _run_tool(name: str, args: dict) -> dict:
    if name not in DISPATCH:
        raise KeyError(f"unknown tool: {name}")
    args = dict(args or {})
    session_id = args.pop("_session_id", None)
    workspace_id = args.pop("_workspace_id", None)
    if name in {"read_file", "write_file", "edit_file", "save_to_workspace", "run_python"}:
        args["workspace_id"] = workspace_id
    if workspace_id and name in ["inspect_record", "analyze_signal"] and args.get("path"):
        from eegagent.worker.workspaces import load as load_workspace, resolve as resolve_workspace, excluded
        workspace = load_workspace(workspace_id)
        source = resolve_workspace(workspace,args["path"])
        if excluded(workspace,source):
            raise ValueError("此记录已排除分析；先在工作区恢复参与")
        args["path"] = str(source)
    if name == "workspace_quality":
        result = workspace_quality(workspace_id,session_id,args.get("pattern"),args.get("path",""),args.get("sample_rate_hz"))
    elif name == "workspace_files":
        result = workspace_files(args, workspace_id,session_id)
    elif name == "list_files":
        result = list_files(args.get("pattern"), args.get("kind", "eeg"), args.get("root"), args.get("limit", 50), True, session_id, workspace_id, args.get("offset",0))
    else:
        result = DISPATCH[name](args, session_id)
    result = dict(result)
    internal = {
        "source_manifest_ids": result.pop("_source_manifest_ids", None),
        "parent_artifact_ids": result.pop("_parent_artifact_ids", None),
        "observations": result.pop("_observations", None),
        "sub_evidences": result.pop("_sub_evidences", None),
    }
    artifacts = ([result["artifact"]] if "artifact" in result else []) + result.get("artifacts", [])
    if artifacts:
        result["result_links"] = [
            {
                "artifact_id": record["artifact_id"],
                "kind": record["kind"],
                "subkind": (record.get("summary") or {}).get("kind"),
                "title": (record.get("summary") or {}).get("title"),
                "description": (record.get("summary") or {}).get("description"),
                "format": (record.get("summary") or {}).get("format"),
                "time_range_s": record.get("time_range_s"),
                "uri": "artifact://" + record["artifact_id"],
                "download_url": "/artifacts/" + record["artifact_id"] + "/file",
            }
            for record in artifacts
        ]
    result["execution_evidence"] = _build_execution_evidence(name, args, result, internal)
    return result
