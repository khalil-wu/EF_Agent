---
name: scripting
description: 编写并运行已有工具未直接覆盖的 EEG 统计、图表、批量处理与报告脚本；在脚本中组合现有工具并汇总真实产物。
modalities: [eeg, document]
allowed-tools: [run_python, read_artifact, read_file, workspace_files, write_file, edit_file, export, save_to_workspace]
---

# Python 精确计算与批处理

## 核心工作流与内联 API 速查（无需额外调用 read_skill 读二级文档即可直接使用）

沙盒已预加载 `eeg` 对象，且当前目录写出的 `.csv/.tsv/.json/.npy/.npz/.md/.png/.svg/.pdf` 会自动登记为产物并附带 `inspection`（文件哈希、行数/数组维度、空表检测、`NaN`/`Inf`/空值有限性检验）：

```python
# 1. 读取信号、窗口与特征（注意返回元组长度，自动保留单位与溯源）
data, sr, ch_names = eeg.load_signal("sig_xxx")            # 3 元组：data [n_channels, n_samples], sr, ch_names
wins, data, sr, ch_names = eeg.load_windows("art_xxx")     # 4 元组：wins 为窗口字典列表，data 为完整信号 [n_channels, n_samples]
meta = eeg.manifest("sig_xxx")                             # 完整记录元数据（含 channel_types, metadata_evidence）
raw = eeg.to_mne("sig_xxx")                                # MNE Raw 对象（单位已自动转为 V）
feat = eeg.load_features("art_xxx")                        # {'arrays': {...}, 'summary': {...}, 'windows': [...], 'channel_names': [...]}

# 2. 保存结构化产物（返回真实 art_id 供正文引用）
tbl_id = eeg.save_table(df_or_rows, {"n_windows": len(df_or_rows)}, name="alpha_windows")
fig_id = eeg.save_figure(fig, {"peak_hz": 10.0}, title="O1/O2 功率谱")
arr_id = eeg.save_artifact("features", {"alpha_power": arr}, {"unit": "uV^2"}, name="custom_features")
```

- **单记录选通道逐窗特征一律直接调内置工具（严禁手写 `butter`/`welch`）**：凡单记录选通道逐窗特征计算（含 `channels=[...]` 子集、`custom_bands`、Hann/Hamming `welch={"segment_s": ..., "overlap": ..., "window": "hann"|"hamming"}`、自动以所传频带之和为分母的 `relative_bandpower`、3 阶零相位 DE `de_method="libeer_filtfilt", de_order=3, de_ddof=1, de_log_base="2"|"e"`、Hjorth、连接度），**一律直接调用 `segment_signal -> extract_features(channels=...) -> export("csv")`**，严禁手写易错的 `scipy.signal.butter` / `welch`！（若扩展算法确需直接调 `scipy.signal.butter`，**必须显式传 `fs=sr`**，例如 `sps.butter(3, [lo, hi], btype="bandpass", fs=sr, output="sos")`，漏传 `fs` 会报归一化频率错误）。
- **何时使用 `run_python`（含多导联比值/差值/Top-K 严禁手算）**：用于 ① **跨试次 / 跨前后时段全导联频带比值（如 `Beta/Alpha`）与差值 Top-K 排序**（当通道数 `> 8` 时 `extract_features` 将全导联精确数组保存在 `.npz`，提取特征后必须调用 `run_python` 通过 `eeg.load_features(art_id)` 向量化计算比值、差值与排序，严禁心算多通道浮点除法！）；② **多文件 / 多试次批量循环编排**（单次 `run_python` 中用 `eeg.call(...)` 遍历全部目标文件或 `trial_index` 并汇总全集表）；③ **统计检验与扩展算法**（配对 t/Wilcoxon/置换检验、连续超阈值区间合并、仅对 EEG 子集做自定义参考同时保留外周通道、FOOOF 等）。落盘前**必须执行 `assert np.isfinite(arr).all()` 自检**！

数据读取使用已有 manifest/artifact ID 或当前允许的工作区路径。脚本写 scratch，通过 eeg.save_* 保存图、表、信号与报告；用户要求落到工作区时用 save_to_workspace。用户要求保存或修改协议、脚本、文本结果时用 write_file/edit_file，写入内容围绕已授权目标。

复现已有原生处理/特征结果时，优先 export(kind=python, source_id=实际产物ID)，保存纯源码到工作区；自定义脚本复用实际实现和精确参数。交付前原样运行已保存源码，在代表数据上核对数值和文件；环境、用法和近似方法差异放独立 README/报告。

批量执行在文件/试次边界记录实际成功结果；某项失败时保存对应文件、trial、步骤和原始错误，继续独立可执行项，最终汇总完成/失败集合。中断后按已保存清单判断哪些尚需处理，不把会话恢复等同于已实现的逐文件自动断点。

保持单位、参考、时间和处理链一致。统计单位来自实验设计，相关窗口按相关观测处理。核对算法依据时读取对应版本实现或方法规范，数值实验用于检验具体假设。

stdout 打印简短摘要，大数组保存在产物。绘图前按需 read_skill(name=scripting, reference=figures.md)，使用 eeg.figure 与 eeg.save_figure。交付前实际列出目标目录，对照用户所需的脚本、信号、表和报告补齐缺项，读取代表结果核对内容。完成状态以本次执行后真实存在的文件与产物为准，正文直接给结果入口。
