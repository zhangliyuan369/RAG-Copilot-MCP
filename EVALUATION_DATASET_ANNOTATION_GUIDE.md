# RAG 评测数据集人工标注操作手册

## 目标

你负责在 Dashboard 摄取 PDF；完成后按本手册为每条 query 标注真实的 `chunk_id/source/page`。标注完成后，才能计算 Recall、MRR、nDCG 和引用正确性。

## 一、上传与摄取

1. 打开 Dashboard：`http://localhost:8501`。
2. 进入 **Ingestion Manager**。
3. 上传待评测 PDF。
4. 集合名填写：`eval_v1`。
5. 点击 **Start Ingestion**，等待状态为成功。
6. 进入 **Ingestion Traces**，确认：
   - `Chunks > 0`
   - `Vectors > 0`
   - `error` 为空
   - source 文件名正确
7. 如果页面显示 `Vectors = 0` 或 Embed 阶段失败，不要继续标注，先修复 API Key/模型/维度问题。

## 二、运行 query 并记录候选

对下面 5 条 query 逐条执行。推荐先关闭 Rerank，建立可重复的检索基线；之后再开启 Rerank 做第二组实验。

| ID | Query |
|---|---|
| rag-001 | What is Modular RAG? |
| rag-002 | How to configure Azure OpenAI? |
| rag-003 | What is hybrid search and how does it work? |
| rag-004 | Explain the chunking strategy |
| rag-005 | What evaluation metrics are supported? |

每条 query：

1. 进入 Dashboard 的 **Query Traces** 或使用 Query 页面。
2. collection 必须填 `eval_v1`。
3. top-k 先设为 10。
4. 记录最终结果中每个候选的：
   - `chunk_id`
   - `source_path/source`
   - `page/page_num`
   - `score`
   - 文本片段
5. 最好同时保存 Dense、Sparse、Fusion、Rerank 四个阶段结果；这些用于后续消融分析。

## 三、如何判断一个 chunk 是否相关

使用 0–3 分级：

- `3`：单独即可支持 query 的核心答案。
- `2`：支持答案中的一个重要事实，但不能独立回答完整问题。
- `1`：主题相关，但不能支撑答案事实。
- `0`：无关或只因关键词偶然命中。

写入：

```json
"relevant_chunk_ids": ["真实 chunk_id"],
"relevant_sources": ["真实 source 文件名"],
"relevance_grade": {"真实 chunk_id": 3}
```

只把分数为 2 或 3 的 chunk 放入 `relevant_chunk_ids`；分数为 1/0 的候选保留在人工记录中，不作为正例。

## 四、不可回答问题

后续新增以下类型 query：

- 知识库不存在的组件
- 不存在的版本
- 与文档无关的领域问题

标注格式：

```json
"answerable": false,
"reference_answer": "知识库中没有足够资料支持该问题，应明确说明未找到，不得编造。",
"relevant_chunk_ids": [],
"relevant_sources": []
```

不可回答 query 的通过条件是：系统明确拒答，不能因为返回了相似片段就算通过。

## 五、标注完成条件

第一版 5 条数据全部满足：

- `annotation_status` 改为 `annotated`
- `relevant_chunk_ids` 非空（不可回答问题除外）
- `relevant_sources` 非空（不可回答问题除外）
- `relevance_grade` 为每个正例 chunk 提供 0–3 分
- `expected_citations` 至少包含 source/chunk_id；PDF 还要补 page
- `annotator_ids` 填写标注人
- `adjudicated`：只有第二名标注人复核后才改为 `true`

## 六、复核规则

两名标注人独立标注同一批 query：

- 正例集合不一致：逐条讨论并保留所有能支持答案的 chunk。
- 分数相差 2 分及以上：必须仲裁。
- 版本冲突：新版本和旧版本都记录，目标版本分 3，冲突版本分 0 或 1。
- 同一 source 的多个重复 chunk：只要内容都能支持答案，就全部保留；评测时另算 source-level 指标。

## 七、回填示例

```json
{
  "id": "rag-003",
  "query": "What is hybrid search and how does it work?",
  "collection": "eval_v1",
  "relevant_chunk_ids": ["chunk_abc", "chunk_def"],
  "relevant_sources": ["architecture.pdf"],
  "relevance_grade": {"chunk_abc": 3, "chunk_def": 2},
  "expected_citations": [
    {"source": "architecture.pdf", "page": 4, "chunk_id": "chunk_abc"}
  ],
  "annotation_status": "annotated",
  "annotator_ids": ["annotator-1", "annotator-2"],
  "adjudicated": true
}
```

## 八、第一版不要做的事

- 不要把 Top-1 直接当作正确答案。
- 不要因为文本包含 query 关键词就标为正例。
- 不要只标 source，不标 chunk_id。
- 不要把空 `expected_chunk_ids` 当作“没有相关结果”。
- 不要在同一批数据上反复调参后再报告为测试集结果；后续要拆分 dev/regression/holdout。
