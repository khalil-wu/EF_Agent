---
name: feature_extraction
description: 提取并导出窗口级 EEG 特征与多文件特征总表。适用于频带功率、差分熵、Hjorth、谱熵、不对称及明确的时域或连接性特征需求。
modalities: [eeg]
allowed-tools: [segment_signal, extract_features, read_artifact, export, run_python, save_to_workspace]
---

# 特征提取

## 默认做法

1. `segment_signal`：频谱类特征 4 s 窗、2 s 步长；情绪模型风格的 DE 用 1 s 不重叠窗；尾部不足一窗默认丢弃（partial=drop）。清洗后用处理结果的 artifact_id 作为 source_id。
2. `extract_features`：按问题选择 bandpower、de、hjorth、spectral_entropy、asymmetry、rms、line_length 等；只汇总 EEG 通道。用户给出频带或 PSD 设置时原值传入：`custom_bands={"alpha":[8,12]}`、`welch={"segment_s":1,"overlap":0.5,"window":"hann"}`；产物的 bands、band_definition 与 measurement_settings.welch 记录实际取值。
3. `export(kind=csv)` 得到逐窗表；多文件合并用 run_python + `eeg.call`，总表保留文件、被试/试次、通道、窗口起止时间、单位和处理版本。写回工作区用 `save_to_workspace`。

## 各特征的口径与精确参数控制

- 频带功率：Welch PSD 在频带内梯形积分（两端点包含），单位为振幅单位的平方（µV²）；相对功率的分母见 `relative_bandpower_basis`。若用户指定了 `extract_features.welch` 之外的特殊参数（如自定义 `nfft`、线性去趋势或指定归一化分母频段），直接用 `run_python` 调用 `scipy.signal.welch` 精确计算。
- 差分熵（DE）：公式为 $0.5 \log(2\pi e \sigma^2)$。`extract_features` 支持显式传入：
  - `de_log_base`：`"2"`（单位 bit，默认）或 `"e"`（自然对数 $\ln$，单位 nat，常见于标准解析定义）；
  - `de_filter_scope`：`"window"`（在每个切分窗口内滤波，默认）或 `"continuous"`（**先对整段连续源信号做带通滤波，再按窗口切片算方差**，无短窗边缘伪迹，对应 SEED 等标准连续域协议）；
  - `de_ddof`：`0` 或 `1`（方差自由度修正）；`de_order`：Butterworth 阶数。
  - 用户给出了对数底、`ddof`、滤波阶数或“先带通滤波后分窗”要求时，必须显式传入对应参数或在 `run_python` 中精确实现，不得盲目使用默认 `log2` 窗内预设。
- Hjorth：用逐采样差分计算，activity 单位为振幅平方，mobility 为每采样，complexity 无量纲。
- 不对称：FAA = ln(右 α) − ln(左 α)，只有确认空间映射的 F3/F4、F7/F8、AF3/AF4 算额叶不对称；其他左右对是相应脑区的半球差。
- connectivity 是逐窗 Pearson 通道相关；若要求输出相关性最高的 Top-K 通道对及并列处理，在 `run_python` 中直接从上三角矩阵精确排序导出。wPLI、PPC 等相位类指标用 eeg_toolboxes。
- 时域：RMS 去均值；line_length 为每采样间隔的平均绝对差；zero_crossing_rate 为每秒次数。

## 交付

逐窗特征表（含时间与单位）、必要的汇总，以及来源映射。保留实际 n_windows、尾部丢弃/补齐策略与未覆盖时长；partial=drop 的尾部不写成已被逐窗特征覆盖。大数组留在产物里，按需 `read_artifact` 读取相关部分。单个特征是测量值；情绪判断转 emotion_recognition，条件比较按独立实验单位聚合。
