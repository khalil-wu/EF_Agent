# 知识库（knowledge/）

`search_knowledge` 与 `knowledge_graph` 工具的数据源。三层：

```text
knowledge/
├── <domain>/*.md          精选笔记：带出处的分析决策与解释
├── papers/                论文/报告正文：按 PDF 物理页或原网页章节生成 Markdown
│   └── PAPERS.md          已入库与待取得资料、版本和doc_id约定
├── references/            版本化官方文档正文
├── sources/               下载目录清单、版权/版本记录、按原文件 hash 绑定的公式转写
└── graph/
    ├── seed.yaml          精选图谱：实体（数据集/设备/方法/模型/论文/频带方案/伪迹/构念/协议/软件）与带证据的关系
    └── extracted/*.jsonl  LLM 从论文抽取的提议，人工审核后 status=accepted 才参与检索
```

设计依据见 `docs/11_知识库与知识图谱设计.md`（LightRAG 式双层检索、Contextual Retrieval、RRF、schema 受限抽取）。

## 与 agent 各层的分工

- Prompt 定义助手的任务责任、信息使用和表达原则；skill 按需提供方法选择、适用条件与交付要求。
- Tools 与实际执行器定义当前可运行能力、输入参数与计算实现，返回本次真实测量和产物；模型合同采用 registry 与实际结果中的 recipe/标签/版本。
- 本库保存方法原理、论文与官方资料、数据集规范和有出处的决策参考。公开 recipe 与已部署权重合同分别描述；笔记不维护“当前已接入/未接入”的能力清单。
- 当前采集批次的设备、单位、通道、事件、同步与质量标准来自工作区协议和用户信息，保存时注明来源。harness 负责执行、权限、状态和产物，知识检索提供相关依据。


## 检索

- 块：按 `## ` 分块，块文本前拼「文档标题 › 节标题」；BM25（中英混合分词）+ 可选稠密向量（RRF 融合）+ 可选 cross-encoder 重排。
- 图：查询里的实体（别名匹配）作为种子，取 1 跳关系作为「事实」，每条事实附证据块 id。块内实体目前用于标注。
- 引用：块 `[k_xxxxxxxx]`；事实引用其 evidence 里的块 id。
- 笔记节内链接到经核对的 `../papers/<doc>.md#章节` 或 `../references/<doc>.md#章节`，检索会在命中笔记前交付最多两个相应原文片段（source_support），保留原文、物理页/章节及原件入口。图谱另有支持预算；不能将笔记链接本身当原文已经交付或句子得到验证。
- 长页或长章节可用标准文本定位片段 `#章节:~:text=经核对的原句` 指定所需段落，空格与括号等用URL编码；句子未定位时不取无关段落代替。来源按问题与引用标签的相关性选择，按具体片段去重；同一页/节的不同相关段落可以共同支持不同主张。
- 证据角色：项目笔记为 `reference/project_note`，论文片段为 `reference/paper_excerpt`，官方文档为 `reference/official_documentation`，上传文档为 `document_claim/user_upload`。文本解析成功只说明取得文字；检索分数是相关性，图谱 accepted 是审核状态，均不验证当前 EEG 的官方来源或个体状态。
- 图谱抽取引文必须完整定位到原文；未定位关系不以整篇文档作兜底证据，也不能通过 accept-all 自动升级为 accepted。扫描页/OCR缺失不参与已取得证据的表述。

## 命令

```powershell
python -m eegagent.knowledge stats                      # 块数、实体/关系数、未解析证据警告
python -m eegagent.knowledge search "CAMER 需要什么输入"  # 看检索结果与事实
python -m eegagent.knowledge graph CAMER                # 实体邻域
python -m eegagent.knowledge graph --path "Emotiv EPOC" CAMER
python -m eegagent.knowledge ingest papers/pdf/x.pdf --doc-id paper_x --title "…" --year 2020
python -m eegagent.knowledge extract paper_x            # 需要 EEGAGENT_LLM_*
python -m eegagent.knowledge review paper_x --accept-all
python -m eegagent.knowledge build                      # 预热向量缓存（需要 EEGAGENT_EMBED_*）
python -m eegagent.knowledge eval evals/knowledge_qa.yaml
```

## 嵌入与重排（可选）

| 环境变量 | 说明 |
| --- | --- |
| `EEGAGENT_EMBED_PROVIDER` | `sentence_transformers` 或 `openai`；未设时按其它变量自动判断 |
| `EEGAGENT_EMBED_MODEL` | 本地模型目录（如 bge-m3 权重）或端点的模型名 |
| `EEGAGENT_EMBED_BASE_URL` / `EEGAGENT_EMBED_API_KEY` | OpenAI 兼容 embeddings 端点 |
| `EEGAGENT_RERANK_MODEL` | cross-encoder（如 bge-reranker-v2-m3） |
| `EEGAGENT_GRAPH_INCLUDE_PROPOSED` | `1` 时未审核关系也参与检索（置信度上限 0.6） |

向量缓存在 `storage/knowledge_index/`，按块内容哈希增量更新。

## 添加内容

- 笔记：每个 `## ` 节围绕一项方法或决策，注明具体人群/任务/划分、来源和适用范围。科学结果、发行规范、软件默认与项目策略分别写；已核对的原文加相对章节链接。无法取得依据的精确数值标未核实，不据书目或方法名推断自有权重的训练配置。
- 图谱：在 `graph/seed.yaml` 加实体（`refs` 指向 `doc_id#节标题`）和关系（`evidence` 必填）；`python -m eegagent.knowledge stats` 会报出解析不到的证据。
- 论文：见 `papers/PAPERS.md`。

## 首批原始资料（2026-10-03）

2026-10-03 首批取得 16 份论文/研究报告正文（13 个 PDF、3 个 PMC 网页）和 4 份官方文档。当前语料随修订变化，以 stats 为准；数量不作为质量指标。2026-10-12 按原论文与官方实现修正知识事实、图谱及来源使用，记录见 output/knowledge-quality-20261012/。

覆盖差分熵原方法、FAA、DEAP/AMIGOS/EAV/SEED、PREP/ICA/ICLabel/ASR/Autoreject、EEGNet/EEGPT、概率校准、EEG-BIDS、COBIDAS MEEG 和 MNE 参考/滤波/ICA。

- 来源和状态：[sources/collection_2026-10-03.json](sources/collection_2026-10-03.json)。未取得的全文与只取得元数据的条目单独记录。
- 下载清单：[sources/first_batch_catalog.json](sources/first_batch_catalog.json)。公开原文件可用 `python scripts/collect_knowledge_sources.py knowledge/sources/first_batch_catalog.json --output output/knowledge-collection-2026-10-03/downloads.json` 重新取得。
- PDF 入库保留物理页、原文件快照和参考文献；网页正文使用指定内容区域。引用卡可打开原始 PDF 的相应页，网页快照作为下载附件。
- 自动解析未转写的公式有明确标记；Duan/Shi 两篇原论文第 2 页已按原 PDF 核对转写 8 个公式区域。图像及复杂表格数值按原文件核对。
- 原文件和机器生成全文保存在本地缓存目录，来源清单、项目摘要及公式核对记录用于复现。
- Worker 的项目索引在内存中缓存；CLI 入库完成后须重新加载/重启 worker。更新引用界面的网关代码后须重新启动网关。

详细记录见 `docs/21_首批原始资料入库与验收记录.md`。

## 质量核对

`evals/knowledge_qa.yaml` 的 doc_hit/MRR 只衡量主匹配文档定位。`evals/knowledge_evidence.yaml` 另检查本次实际返回的原文是否包含经人工核对的文档、页/章节和原句；保留未命中清单。它不自动判断生成报告的科学结论，不代表全库已审查通过，也不证明情绪模型性能提升。

## 版权

笔记是对公开论文与厂商文档的摘要与转述，附出处；IFCN 词汇表条目为转述（原文 CC BY-NC-ND 4.0）。论文 PDF 不入库仓库，只保留转换后的分节文本，且只注入片段。


## 2026-10-12 原文补齐与专业扩充

本轮补齐并入库24份论文/官方资料，包含IFCN2019勘误、ACNS2016两份指南、MAHNOB论文和手册、DEAP/AMIGOS官方历史readme、Welch原文、ASR/ICA作者全文重印及模型论文。原件、HTTP状态、版本、哈希与解析路径见 [backfill清单](sources/backfill_2026-10-12.json)；旧2026-10-03状态为历史记录，当前状态按本轮清单与实际文件读取。

- [连接性选择与解释](methods/connectivity_selection_and_interpretation.md)：零滞后、样本偏差、平方指标与参考的边界。
- [周期与非周期谱](methods/periodic_aperiodic_spectral_analysis.md)：线性PSD输入、参数定义、拟合与版本口径。
- [模型选型与输入准备](models/foundation_model_selection_and_inputs.md)：幅值缩放、导联、patch/window与下游任务。
- [评估与不确定性](methods/evaluation_protocol_and_uncertainty.md)：真实分组、模型选择、标签任务、评分单位与目标域校准。

同时修订数据集、节律标准、PSD/Hjorth、ICA/ASR、模型卡及图谱。全文保留解析未覆盖的公式/图像标记，MAHNOB Table1数值有独立目视核对转写记录。PDF排版连字仅在来源定位匹配时作Unicode规范化，原文与文件快照不改写。

统一验收用 `evals/knowledge_backfill.yaml`，检索命中与原文交付分开记录；详见 `output/paper-backfill-20261012/`。这些检查不验证生成答案的全部科学结论，不代表EEG情绪模型性能。
