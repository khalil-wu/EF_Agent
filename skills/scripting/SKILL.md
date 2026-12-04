---
name: scripting
description: 编写并运行已有工具未直接覆盖的 EEG 统计、图表、批量处理与报告脚本；在脚本中组合现有工具并汇总真实产物。
modalities: [eeg, document]
allowed-tools: [run_python, read_artifact, read_file, workspace_files, write_file, edit_file, export, save_to_workspace]
---

# Python 精确计算与批处理

## 核心工作流与内联 API 速查（无需额外调用 read_skill 读二级文档即可直接使用）

沙盒已预加载 `eeg` 对象，且当前目录写出的 `.csv/.tsv/.json/.md/.png` 会自动登记为产物并附带 `inspection`（行数、列名、有限值检验）：

```python
# 1. 读取信号与元数据（自动保留单位与溯源）
data, sr, ch_names = eeg.load_signal("sig_xxx")      # data: ndarray [n_channels, n_samples], float
meta = eeg.manifest("sig_xxx")                       # 完整记录元数据（含 channel_types, metadata_evidence）
raw = eeg.to_mne("sig_xxx")                          # MNE Raw 对象（单位已自动转为 V）
feat = eeg.load_features("art_xxx")                  # {'arrays': {...}, 'summary': {...}, 'windows': [...]}

# 2. 保存结构化产物（返回真实 art_id 供正文引用）
tbl_id = eeg.save_table(df_or_rows, {"n_windows": len(df_or_rows)}, name="alpha_windows")
fig_id = eeg.save_figure(fig, {"peak_hz": 10.0}, title="O1/O2 功率谱")
arr_id = eeg.save_artifact("features", {"alpha_power": arr}, {"unit": "uV^2"}, name="custom_features")
```

- **何时直接写 SciPy/MNE/NumPy 计算**：凡是用户指定了精确数学公式（如特定对数底/自由度的特征、自定义滤波器/重采样参数、保留外周通道原值仅对 EEG 通道做平均参考、特定 FFT 栅格、跨通道相关性 Top-K 排序、连续超阈值区间合并、定制列名的 CSV 表格），**直接在脚本中用 NumPy/SciPy/MNE 编写透明精确代码**，并用 `assert np.isfinite(out).all()` 与 `print(out.shape)` 当场自检！
- **多文件 / 多试次批量任务**：在单次 `run_python` 中循环遍历全部目标文件或 `trial_index`（可通过 `eeg.call("inspect_record", manifest_id=..., trial_index=i)` 或直接读取源容器），某项异常时记录文件名与错误并继续其余项，一次生成完整汇总表与统计图，避免在对话轮次间逐个试次往返。

数据读取使用已有 manifest/artifact ID 或当前允许的工作区路径。脚本写 scratch，通过 eeg.save_* 保存图、表、信号与报告；用户要求落到工作区时用 save_to_workspace。用户要求保存或修改协议、脚本、文本结果时用 write_file/edit_file，写入内容围绕已授权目标。

复现已有原生处理/特征结果时，优先 export(kind=python, source_id=实际产物ID)，保存纯源码到工作区；自定义脚本复用实际实现和精确参数。交付前原样运行已保存源码，在代表数据上核对数值和文件；环境、用法和近似方法差异放独立 README/报告。

批量执行在文件/试次边界记录实际成功结果；某项失败时保存对应文件、trial、步骤和原始错误，继续独立可执行项，最终汇总完成/失败集合。中断后按已保存清单判断哪些尚需处理，不把会话恢复等同于已实现的逐文件自动断点。

保持单位、参考、时间和处理链一致。统计单位来自实验设计，相关窗口按相关观测处理。核对算法依据时读取对应版本实现或方法规范，数值实验用于检验具体假设。

stdout 打印简短摘要，大数组保存在产物。绘图前按需 read_skill(name=scripting, reference=figures.md)，使用 eeg.figure 与 eeg.save_figure。交付前实际列出目标目录，对照用户所需的脚本、信号、表和报告补齐缺项，读取代表结果核对内容。完成状态以本次执行后真实存在的文件与产物为准，正文直接给结果入口。
