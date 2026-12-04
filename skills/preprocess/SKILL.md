---
name: preprocess
description: 根据分析目标与采集协议选择并执行 EEG 滤波、参考、重采样、基线或归一化，保存可继续分析的处理信号。适用于独立清理和批量预处理。
modalities: [eeg]
allowed-tools: [inspect_record, preprocess, clean_artifacts, read_artifact, plot, export, run_python, save_to_workspace]
---

# 预处理

## 精确指令优先原则（最高优先级）

- **当用户明确指定了处理步骤、先后顺序或“仅做/不增加其他处理”时**：严格且仅执行用户点名的操作，**严禁套用下方开放式参考链擅自追加平均重参考（CAR）、50/60 Hz 陷波、去基线或归一化**。
- **当用户要求的滤波器类型/窗函数、自定义重采样抗混叠参数或仅对 EEG 子集做重参考同时保留外周通道原值超出了原生 `preprocess` 表达范围时**：直接使用 `run_python`（`eeg.load_signal` + SciPy/MNE）精确实现并用 `eeg.save_raw` / `eeg.save_artifact` 保存结果，绝不用近似默认参数代替。

## 开放式清洗参考链（仅在用户未限定具体步骤时按需选用）

先看源记录的既有处理链（provenance.steps、采集说明与 hazard 提示），再决定还需要什么：

1. `pick_eeg`：去掉 EOG、EMG、触发等非 EEG 通道（它们保留在原记录里）。
2. 陷波：源带宽包含且 PSD 存在工频峰时处理对应 50 或 60 Hz；已有充分限带或已陷波的记录按实际谱决定。
3. 带通：频谱与特征分析常用 0.5–45 Hz（或 1–40 Hz）；ERP 常用 0.1–30 Hz；要分析 γ 时上限放到 Nyquist 以下并确认工频已处理。
4. 坏道处理后重参考：覆盖全头、空间分布合适时可用平均参考（method=car，也可写 average），记录实际参与的 EEG 通道；局部覆盖时保留原参考或采用协议指定的参考。适用性取决于覆盖与目标，16 道不是统一门槛。
5. 按下游采样率重采样，降采样由合适的抗混叠算法处理；额外分析低通按目标频段与过渡带选择。查看实际工具返回的抗混叠与滤波记录。
6. 去基线用已确认的基线时段；归一化只在下游方法需要时做，并说明它改变了幅值、功率和 DE 的物理含义。

何时偏离：已做过 4–45 Hz 带通和平均参考的发行数据（DEAP、AMIGOS 预处理版）不再重复滤波和重参考；已高通过的数据无法恢复低频；用户或采集协议指定的参数优先。

## 指定算法与错误恢复

- 零相位 Butterworth 对应 `{"op":"bandpass","low":1,"high":40,"method":"iir","order":4}`，内部已用 `butter` 与 `sosfiltfilt`；不要把 `zero_phase` 写成 method。
- `method=fir` 是自动长度的窗函数 FIR，不是 Butterworth 的等价实现，也不接受 `order`。参数报错时修正参数表达，不更换用户明确指定的算法。
- 返回后核对 `summary.processing_settings` 中的实际方法、阶数、相位、截止频率与执行顺序，再声称完成。无法满足指定设置时说明未完成，而不是只按尺寸或采样率判断成功。
- EFAgent 原生 `preprocess` 使用单份计划：`user_quote` 原样引用当前要求，`operations` 按顺序列操作。根层科学参数仅填写用户明确要求，自主选择放 `chosen`；每个参数只写一次，不重复列参数名。频带用 `bandpass_low_hz`/`bandpass_high_hz`，算法用 `bandpass_kind=butterworth/fir`；`bandpass_iir_order` 是滤波阶数，自选阶数也可放 `chosen_iir_order`。`full_record` 必答。完整指定流水线时 `exact_operations=true`；部分指定时为 false，并在 `user_operations` 列明确要求的操作。代码编译成 worker 的 steps 与固定约束。
- 此单份计划是网关接口；Python 的 `eeg.call("preprocess", source_id=..., steps=[...])` 仍使用原科学工具接口。原生简单计划中同种操作只出现一次；复杂重复处理用科学脚本实现并独立验收。
- 系统按真实存盘记录返回 `preprocess_verification`；`verified_intermediate` 仍需完成剩余步骤，`verified` 才是该来源的约束与保存状态通过，不是独立数值金标准验证。该闭环目前覆盖直接 `preprocess` 调用，脚本批量、复合工具仍按其真实产物另行验收。

## 模型输入不走通用预处理

登记模型（CAMER、EEGNet 等）的专属准备在 `run_model` / `recognize_emotion` 里按训练配方执行，直接给它原始 manifest。用户另外要求清洗的数据链与模型输入链分开保存。具体配方按需 read_skill(name=emotion_recognition, reference=contracts.md)。

## 衔接与批量

- 每一步返回的 artifact.artifact_id 作为下一步的 source_id；去伪迹用 `clean_artifacts`，方法选择见 artifact_quality。
- 批量任务按设备和采集协议分组复用同一方案，用 run_python 的 `eeg.call` 循环已有工具，每个输出保留文件、trial、参数和来源；失败项记录文件、步骤和原始报错，其余继续。
- 用户要写回工作区时先 export 成目标格式，再 `save_to_workspace`。复现已有原生处理链用 `export(kind=python, source_id=...)` 导出纯 Python，执行和核对按 scripting 的交付流程。

## 交付

处理后信号、实际步骤与参数、同范围的前后对比（PSD 或质量指标），以及被修改的通道、成分或时段。
