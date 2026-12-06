# RAG 评测回填清单

完成 Dashboard 摄取和 Query Traces 后，按以下顺序处理：

- [ ] `eval_v1` 集合摄取成功
- [ ] Chroma 向量数大于 0
- [ ] BM25 索引文件已生成
- [ ] rag-001 已记录 Top-10 候选
- [ ] rag-002 已记录 Top-10 候选
- [ ] rag-003 已记录 Top-10 候选
- [ ] rag-004 已记录 Top-10 候选
- [ ] rag-005 已记录 Top-10 候选
- [ ] 每条 query 已填写相关 chunk_id
- [ ] 每条 query 已填写 source/page
- [ ] 每条 query 已填写 relevance_grade
- [ ] 第二名标注人已复核
- [ ] `annotation_status` 已改为 `annotated`
- [ ] `adjudicated` 已改为 `true`

## 回填文件

- 主数据集：[regression.jsonl](tests/evaluation/datasets/regression.jsonl)
- 字段说明：[EVALUATION_DATASET_ANNOTATION_GUIDE.md](EVALUATION_DATASET_ANNOTATION_GUIDE.md)

## 交给评测脚本前的最低条件

```text
有效 query 数 >= 5
answerable=true 且 relevant_chunk_ids 非空的 query 数 = 5
每个正例 chunk 都有 relevance_grade
每个正例 source 都能在 Dashboard Data Browser 中找到
```

未满足条件时，报告只能标记为 `unscored`，不能输出“Recall 达标”。
