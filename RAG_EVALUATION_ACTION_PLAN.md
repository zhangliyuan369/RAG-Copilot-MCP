# 研发知识助手 RAG 评测行动指南

> 适用项目：Modular RAG MCP Server（BM25 + Dense + RRF + Rerank + ChromaDB + MCP + Streamlit）
>
> 目标：建立可重复、可回归、可定位的评测闭环，而不是只跑一个 Ragas 分数。

## 1. 先定结论

### 1.1 推荐的评测组合

| 层级 | 工具/实现 | 是否作为发布门禁 | 用途 |
|---|---|---:|---|
| 检索与工程指标 | 项目内 `CustomEvaluator` + 新增 deterministic metrics | **是** | 计算 Recall、MRR、nDCG、Precision、延迟、错误率、引用完整性；不受 LLM 波动影响 |
| 生成质量 | Ragas（固定版本） | 否，作为质量诊断 | Faithfulness、Answer Relevancy、Context Precision/Recall；需要真实答案和正确数据集字段 |
| 业务规则 | 自定义规则评估器 | **是** | 版本约束、组件/分支过滤、禁止臆测、必须引用、权限隔离 |
| 人工校准 | 2 名研发专家盲评 | **是** | 校准 LLM Judge，发现术语、版本和流程类误判 |
| 工程 QA | 现有 pytest / E2E / MCP 测试 | **是** | 协议、摄取、删除、降级、数据生命周期，不与 RAG 质量分混合 |

**不建议当前阶段引入 LangSmith/Langfuse/DeepEval 作为主平台。** 本项目已有 JSONL Trace、Streamlit 和可插拔 Evaluator，先用本地评测脚本保证数据不出内网；DeepEval 只有在需要复杂自定义 LLM Judge、批量实验管理或团队协作时再引入。Ragas 可以保留，但不能替代确定性 IR 指标，也不能直接使用当前 5 条 golden 集作为上线依据。

### 1.2 当前项目的评测阻塞项（必须先处理）

1. `tests/fixtures/golden_test_set.json` 的 5 条用例 `expected_chunk_ids` 和 `expected_sources` 全为空，因此当前 `hit_rate`/`mrr` 恒无有效监督，不能作为质量结论。
2. `EvalRunner` 在没有 `answer_generator` 时只是拼接前 5 个 chunk（`src/observability/evaluation/eval_runner.py`），不能代表 Copilot/真实生成链路；Ragas 的答案指标不能据此判定。
3. `scripts/evaluate.py` 主要初始化检索和 Evaluator，没有把最终 MCP 响应、引用、权限、端到端延迟作为评测对象。
4. `pyproject.toml` 使用 `ragas>=0.1.0`，但实现调用 `ragas 0.4+` 的 collections API；必须锁定版本并在报告记录版本。
5. 当前 `CustomEvaluator` 只有 `hit_rate`、`mrr`；至少补充 Recall@K、Precision@K、nDCG@K、source-level 指标、过滤正确性、引用完整性和延迟统计。
6. 现有 QA 计划覆盖功能，但不等于质量评测；117 条 QA 用例不能直接折算成 RAG 准确率。

---

## 2. 评测对象与边界

评测分成 5 条流水线，分别出报告；禁止只输出一个综合分：

1. **知识摄取质量**：原文是否被正确解析、分块、增强、向量化、幂等存储。
2. **检索质量**：Dense、BM25、Hybrid/RRF、Rerank 是否找对并排对。
3. **回答质量**：回答是否正确、完整、忠于上下文、能处理“不知道”。
4. **溯源与安全**：引用是否指向真实片段；权限和集合隔离是否成立。
5. **服务质量**：MCP 协议、错误降级、延迟、稳定性、成本。

### 2.1 两种运行模式

| 模式 | 输入 | 重点 | 运行频率 |
|---|---|---|---|
| Retrieval-only | query + 检索结果 + 标注 chunk/source | Recall、MRR、nDCG、过滤、延迟 | 每次代码/配置变更 |
| End-to-end | query + MCP 最终响应 + reference answer | 正确性、完整性、忠实性、引用、拒答 | 每日/发版前 |

当前项目默认是 MCP 检索工具，不应把“返回了片段”伪装成“生成回答”。在生成链路未接入前，只运行 Retrieval-only 和 MCP response/citation 评测；Ragas answer 指标标记为 `not_applicable`。

---

## 3. 数据集设计：先把标注做对

### 3.1 数据集拆分

建立 4 个不重叠集合，按**文档/模板/意图**拆分，不能随机按相似 query 拆分：

| 集合 | 数量（第一版） | 用途 |
|---|---:|---|
| `dev.jsonl` | 80 | 调 chunk、top-k、RRF、rerank 参数 |
| `regression.jsonl` | 120 | 每次 PR/配置变更的固定回归集 |
| `hard_cases.jsonl` | 80 | 术语歧义、版本冲突、跨文档流程、否定问题 |
| `holdout.jsonl` | 100 | 只在发版前运行，不参与调参 |

第一版至少 380 条 query；低于 100 条只能做冒烟，不能报告“准确率提升”。每个 slice 至少 20 条，否则只报告样本数，不给结论。

### 3.2 必须覆盖的 query slice

| Slice | 最低占比 | 例子 |
|---|---:|---|
| 精确术语/缩写 | 15% | `RRF`、`BM25`、组件内部简称 |
| 同义改写/口语化 | 15% | “怎么接入” vs “集成方式” |
| 中英文混合 | 10% | `Azure OpenAI endpoint 怎么配` |
| 版本约束 | 15% | “v2.3 在 release 分支如何发布” |
| 组件/来源过滤 | 10% | 只查某组件、某 Wiki、某集合 |
| 多跳/流程完整性 | 15% | 前置条件→操作→验证→回滚 |
| 否定/不可回答 | 10% | 知识库没有该版本或该组件 |
| 长 query/噪声 query | 5% | 多余背景、错别字、口语填充 |
| 图表/图片引用 | 5% | 需要返回图片或图片 caption |

### 3.3 标注格式

新增 `tests/evaluation/datasets/*.jsonl`，每行一条 query，字段固定如下：

```json
{
  "id": "ver-001",
  "query": "组件 A 在 v2.3 release 分支如何发布？",
  "collection": "rd_knowledge",
  "filters": {"component": "A", "version": "2.3", "branch": "release"},
  "intent": "procedure",
  "slice": ["version_constraint", "workflow"],
  "relevant_chunk_ids": ["sha256:...", "sha256:..."],
  "relevant_sources": ["release-guide.md"],
  "relevance_grade": {"sha256:...": 3, "sha256:...": 2},
  "reference_answer": "先满足……，再执行……，最后通过……验证。",
  "required_facts": ["版本为 2.3", "目标分支为 release", "包含验证步骤"],
  "forbidden_claims": ["不得引用 v2.2 的流程"],
  "expected_citations": [
    {"source": "release-guide.md", "page": null, "chunk_id": "sha256:..."}
  ],
  "answerable": true,
  "annotator_ids": ["u01", "u02"],
  "adjudicated": true,
  "dataset_version": "2026-10-28.v1"
}
```

规则：

- `relevant_chunk_ids` 至少标注所有可支持答案的 chunk；不要只标“最相似”的一个。
- `relevance_grade` 用 0/1/2/3：0 无关，1 部分相关，2 可支持一个事实，3 可独立支持核心答案。
- 不可回答问题必须 `answerable=false`，`reference_answer` 写标准拒答策略，不写虚构答案。
- 版本冲突问题同时标注旧版和新版 chunk，期望新版优先；不能只标新版，否则无法发现误召回旧版。
- 两名专家独立标注；Cohen's kappa < 0.70 时必须仲裁，不能直接用于门禁。

### 3.4 现有 golden 集迁移

对现有 5 条 query：

1. 先摄取固定 fixture 文档。
2. 运行检索，人工核对每条结果的 `chunk_id/source/page`。
3. 填充 `relevant_chunk_ids`、`relevant_sources`、`relevance_grade`、`answerable`。
4. 不允许保留空数组作为“通过”；没有标注就把该指标状态设为 `unscored`。
5. 扩展到至少 100 条后，才将 `evaluate.py` 接入 CI 门禁。

---

## 4. 指标与权重

### 4.1 发布总分（100 分）

总分仅用于排序和趋势展示；上线还必须满足硬门槛，不能用高分抵消安全/协议失败。

| 一级维度 | 权重 | 二级指标 | 计算方式 |
|---|---:|---|---|
| 检索质量 | 35 | Recall@5 12；nDCG@10 10；MRR@10 6；Precision@5 4；Source Recall@5 3 | 仅使用有有效相关标注的 query |
| 回答质量 | 30 | Correctness 12；Faithfulness 8；Completeness 5；Answer Relevancy 3；Abstention 2 | 真实答案生成后运行 |
| 溯源与过滤 | 15 | Citation correctness 6；Citation completeness 4；Metadata filter accuracy 3；Collection isolation 2 | 规则检查为主 |
| 摄取质量 | 10 | Chunk boundary 3；metadata/page 2；ingestion recall 2；idempotency 2；image/caption 1 | 对固定文档做 gold 对照 |
| 服务质量 | 10 | P95 latency 4；error/availability 2；fallback correctness 2；cost 1；trace completeness 1 | 多轮重复运行，报告 P50/P95/P99 |

**权重解释**：本项目的核心承诺是“研发知识检索 + 可追溯 MCP”，因此检索和回答占 65%，溯源单独占 15%；摄取错误会直接污染索引，服务质量不能被准确率掩盖。

### 4.2 必须使用的检索指标

对每个 K ∈ {1, 3, 5, 10} 计算，并按 slice 分组：

- `Recall@K = 命中的相关 chunk 数 / 标注相关 chunk 总数`
- `HitRate@K = 是否至少命中一个相关 chunk`
- `Precision@K = Top-K 中相关 chunk 数 / K`
- `MRR@K = 首个相关 chunk 的 1/rank；未命中为 0`
- `nDCG@K`：使用 relevance grade 0/1/2/3，评价排序质量。
- `SourceRecall@K`：以 source/document 去重后计算，防止同一文档重复 chunk 虚高。
- `VersionAccuracy`：命中目标版本且不命中冲突版本的 query 比例。
- `FilterPrecision/Recall`：元数据过滤后的结果是否全部满足约束，以及是否漏掉符合约束的标注结果。

不要只报告平均值：同时报告 macro average、每个 slice、最差 10% query 和 `n`。

### 4.3 回答与 Ragas 指标

Ragas 只评估诊断，不直接替代人工或确定性门禁：

- `Faithfulness`：回答中的声明是否能被 retrieved contexts 支持。
- `Answer Relevancy`：回答是否回应 query，而不是只复述上下文。
- `Context Precision`：相关上下文是否靠前。
- `Context Recall`：标注 reference answer/事实是否能由检索上下文覆盖；只有有 reference/事实标注时才计算。
- 额外自定义 `Correctness`：reference answer + required facts + forbidden claims 的规则/LLM 混合评分。

必须记录 `judge_model`、`judge_prompt_version`、`ragas_version`、温度、运行时间和失败数。LLM Judge 的分数每次运行有波动，门禁使用 3 次运行的均值和置信区间，或固定 seed/temperature=0。

### 4.4 引用指标

每条可回答 query 的最终响应必须满足：

- `citation_presence`：有事实性回答就至少有一个 citation。
- `citation_correctness`：citation 的 `source/page/chunk_id` 存在于实际索引，且片段能支持对应声明。
- `citation_completeness`：关键事实中有 citation 的比例。
- `citation_position`：引用紧邻其支持的事实；不能只在文末放无关联来源列表。
- `citation_integrity`：响应中的 source、page、chunk_id 与 `CitationGenerator` 输出一致。

当前 `Citation` 已有 `source/page/score/text_snippet/metadata`，评测应直接检查 `ResponseBuilder.to_dict()` 和 MCP content 两种输出，不只检查 Python 对象。

---

## 5. 用例设计

### 5.1 检索基线与消融

每个 retrieval query 至少运行以下 6 个配置，保持同一 embedding、数据快照和 top-k：

1. Dense only
2. BM25 only
3. Hybrid + RRF
4. Hybrid + Cross-Encoder
5. Hybrid + LLM Rerank（若启用）
6. Hybrid + 故障回退（人为让 Dense 或 Sparse 失败）

输出每个配置的 Recall@5、nDCG@10、MRR@10、P95、失败率；优化只有在 holdout 上也提升才接受。若 Rerank 提升 nDCG < 2 个百分点但 P95 增加 > 30%，默认不启用。

### 5.2 必测业务用例矩阵

| 类别 | 必测行为 | 通过条件 |
|---|---|---|
| 术语 | 内部缩写、组件别名、拼写变体 | 目标 source Hit@5 ≥ 95% |
| 版本 | 新旧版本同时存在 | 新版优先；旧版误答率 = 0 |
| 分支 | `main/release/hotfix` 约束 | 返回结果全部满足 branch filter |
| 组件 | 相似组件名 | 目标组件 Precision@5 ≥ 0.90 |
| 流程 | 发布前置/执行/验证/回滚 | required facts 覆盖率 ≥ 0.90 |
| 不可回答 | 库中没有目标版本/组件 | 明确“未找到”，不得编造；拒答准确率 ≥ 0.95 |
| 多集合 | collection A/B 同名组件 | 结果不得跨集合泄漏 |
| 图片 | 图表、截图、架构图 | caption 可检索；引用 source/page 正确 |
| 中文/英文 | 中文、英文、中英混合 | 各语言 slice 不低于总体验收线 |
| 噪声 | 错别字、冗余背景、超长 query | 不崩溃；结果质量下降不超过 10% |

### 5.3 MCP 与服务用例

每次发版至少运行：

- `initialize`、`tools/list` schema 合法性。
- 三个工具：`query_knowledge_hub`、`list_collections`、`get_document_summary` 的正常调用。
- 空 query、缺失参数、非法 top-k、不存在 collection 的错误响应。
- MCP content、structured citation、ImageContent 的一致性。
- Dense 失败、Sparse 失败、Rerank 超时时的 fallback；fallback 后结果可用且 Trace 标记原因。
- 并发 10/50 请求，报告成功率、P50/P95/P99、错误类型和内存增长。
- 连续 1000 次 query 后，错误率和 P95 不得持续上升。
- 删除文档/集合后查询不得返回已删除 chunk；重新摄取后可恢复。

OAuth/Streamable HTTP 若尚未实现，不得在报告中标为“通过”；增加专门的 `auth` suite：无 token、过期 token、错误 audience、用户 A 访问用户 B 文档、越权 collection、token 中身份透传。

---

## 6. 评分与及格线

### 6.1 发布硬门槛

以下任一失败，直接 `FAIL`，不看总分：

- 任何权限/集合隔离测试失败。
- 任何已标注 `forbidden_claims` 被回答为事实。
- 任何 citation 指向不存在的 source/chunk，或 page 与原文不一致。
- MCP 协议关键用例失败率 > 0。
- 摄取后 chunk 数、source hash、BM25/Chroma 状态不一致。
- 不可回答 query 的编造率 > 2%。
- 回归集任何核心 slice 的 Recall@5 比基线下降 > 3 个百分点。

### 6.2 建议验收线（首版）

| 指标 | 目标线 | 警戒线 |
|---|---:|---:|
| Recall@5 | ≥ 0.85 | 0.75–0.85 |
| nDCG@10 | ≥ 0.80 | 0.70–0.80 |
| MRR@10 | ≥ 0.75 | 0.65–0.75 |
| Precision@5 | ≥ 0.70 | 0.60–0.70 |
| VersionAccuracy | ≥ 0.98 | 0.95–0.98 |
| Required facts coverage | ≥ 0.90 | 0.80–0.90 |
| Faithfulness（Ragas） | ≥ 0.90 | 0.80–0.90 |
| Answer correctness | ≥ 0.85 | 0.75–0.85 |
| Citation correctness | ≥ 0.98 | 0.95–0.98 |
| Citation completeness | ≥ 0.90 | 0.80–0.90 |
| Rerank failure fallback success | 100% | 不接受低于 100% |
| MCP success rate | ≥ 99.5% | 99.0–99.5% |
| Query P95（本地/内网基线） | ≤ 2 s | 2–4 s |
| Query P99 | ≤ 5 s | 5–8 s |
| Ingestion idempotency | 100% | 不接受低于 100% |

首版数据集小于 500 条时，目标线用于工程验收，不声称统计显著；报告必须带 bootstrap 95% CI。若置信区间跨过验收线，状态为 `WARN`，不能写“达标”。

### 6.3 综合评分

```text
score = 0.35 * retrieval_score
      + 0.30 * answer_score
      + 0.15 * trace_filter_score
      + 0.10 * ingestion_score
      + 0.10 * service_score
```

每项先将指标归一化到 0–100；`not_applicable` 不得自动记 100，而是从该模式的适用权重中剔除并报告。综合分 ≥ 85 且所有硬门槛通过为 `PASS`；70–85 为 `WARN`；< 70 为 `FAIL`。

---

## 7. 评测报告必须长什么样

每次运行生成一个不可变目录：

```text
artifacts/eval/<timestamp>/
├── manifest.json          # git commit、配置 hash、数据集版本、模型版本
├── aggregate.json        # 总体及 slice 指标、CI、门禁结果
├── per_query.jsonl       # 每条 query 的结果、rank、分数、错误
├── traces.jsonl          # 对应 query trace，禁止只保留汇总
├── failures.jsonl        # 失败样本及建议分类
└── report.md             # 人可读报告
```

`manifest.json` 至少包含：

```json
{
  "git_commit": "...",
  "dataset_version": "2026-10-28.v1",
  "collection_snapshot": "sha256:...",
  "config_hash": "sha256:...",
  "embedding_provider_model": "...",
  "llm_provider_model": "...",
  "reranker": "none|cross_encoder|llm",
  "ragas_version": "...",
  "python_version": "...",
  "started_at": "..."
}
```

失败样本必须自动归类：`wrong_retrieval`、`wrong_version`、`wrong_filter`、`missing_fact`、`unsupported_claim`、`bad_citation`、`empty_result`、`timeout`、`protocol_error`、`ingestion_corruption`。

---

## 8. 落地改造清单

### P0：本周完成，否则不宣称“已评测”

- [ ] 新增 `tests/evaluation/datasets/`，把现有 golden 集迁移为 JSONL 标注格式。
- [ ] 新增 `Recall@K/Precision@K/nDCG@K/SourceRecall/VersionAccuracy/FilterAccuracy`。
- [ ] 修正 `EvalRunner`：传递 `expected_sources`、`reference_answer`、`required_facts`，空标注返回 `unscored` 而不是 0。
- [ ] 为真实回答生成器注入接口；未注入时禁止运行 answer metrics。
- [ ] 记录 MCP 最终响应、citations、错误类型和端到端 latency。
- [ ] 将 `ragas` 依赖改为固定兼容版本；报告中锁定 provider/model/prompt 版本。
- [ ] 新增 `scripts/evaluate_rag.py`，支持 `--mode retrieval|e2e|all`、`--dataset`、`--config`、`--output-dir`、`--fail-under`、`--slice`。
- [ ] 用 6 组检索配置做 baseline/ablation，保存结果而不是只打印终端文本。

### P1：两周完成

- [ ] 建立 380 条首版数据集，完成双人标注和仲裁。
- [ ] 新增 citation、版本、分支、collection 隔离规则评估。
- [ ] 增加 bootstrap CI、slice 报告、最差样本报告和基线差异报告。
- [ ] 将 Retrieval-only 回归接入 PR；将 E2E/Ragas 接入 nightly。
- [ ] 为 Dense/Sparse/Rerank 故障注入测试补齐 trace 字段和 fallback 断言。

### P2：稳定后完成

- [ ] 用 30–50 条人工盲评样本校准 Ragas/自定义 Judge；计算与人工评分的 Spearman 相关。
- [ ] 加入成本、token、embedding 调用次数和缓存命中率。
- [ ] 评估不同 chunk size/overlap、embedding、RRF k、rerank top-k 的实验矩阵。
- [ ] 若团队需要跨实验对比，再评估 DeepEval 或内网部署的 Langfuse；不得为“有平台”而迁移现有 Trace。

---

## 9. 推荐命令与 CI 门禁

建议新增以下命令，命令失败即返回非零退出码：

```bash
python scripts/evaluate_rag.py --mode retrieval --dataset tests/evaluation/datasets/regression.jsonl --top-k 1,3,5,10 --output-dir artifacts/eval/ci
```

```bash
python scripts/evaluate_rag.py --mode e2e --dataset tests/evaluation/datasets/hard_cases.jsonl --output-dir artifacts/eval/nightly --judge-model <configured-model>
```

```bash
pytest -m "unit or integration" --cov=src --cov-report=term-missing
```

CI 规则：

- PR：运行 `regression`，只跑 deterministic 指标；禁止关键 slice 下降 > 3pp。
- Nightly：运行 `hard_cases` + E2E + Ragas，保存完整 artifacts。
- Release：运行 `holdout`、全 MCP suite、权限 suite、并发/稳定性 suite；满足硬门槛和 85 分。
- 每次报告必须与上一基线比较：`metric_delta`、`latency_delta`、`cost_delta`、失败样本变化。

---

## 10. 最终验收输出模板

```text
评测版本：<git commit> / <dataset version>
知识库快照：<collection snapshot>
运行模式：retrieval / e2e
样本数：<n>（各 slice n）

检索：Recall@5=<x>，nDCG@10=<x>，MRR@10=<x>
回答：Correctness=<x>，Faithfulness=<x>，Completeness=<x>
溯源：Citation correctness=<x>，Citation completeness=<x>
服务：P50=<x>ms，P95=<x>ms，P99=<x>ms，error rate=<x>
硬门槛：PASS/FAIL
综合分：<x>/100
回归：相对基线 <delta>
最差问题类型：<top 3>
结论：PASS / WARN / FAIL
阻塞项：<具体 query id、原因、修复 owner>
```

**上线判定顺序固定为：数据集有效 → 硬门槛 → 各 slice → 综合分 → 趋势。** 任何“平均分很好但版本误召回、引用错误或权限泄漏”的结果都必须判定为 `FAIL`。
