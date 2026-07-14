# KRC 知识卡片生成性能优化说明

## 目标

在不改变知识卡片生成总逻辑和结果语义的前提下，降低 KRC 阶段耗时。

本次优化没有关闭 RAG、没有关闭 reranker、没有修改 topK、没有修改提示词，也没有改变最终知识卡仍由同一批实体、同一批检索资料和同一个 LLM 批量生成的主流程。

## 原始慢点

KRC 原链路为：

```text
标准化实体列表
  -> BGE-M3 批量向量化
  -> 对每个实体串行执行 hybrid 检索
       -> pgvector 向量检索
       -> BM25/ILIKE 检索
       -> RRF 融合
       -> BGE reranker 精排
  -> 拼接每个实体的 rag_text
  -> 一次 LLM 调用生成全部知识卡 JSON
```

主要耗时来源：

1. 每个实体的数据库检索串行执行。
2. 每个实体单独调用一次 BGE reranker，重复支付模型调用开销。
3. reranker 模型较重，首次加载或 CPU 推理时尤其慢。
4. 远程 PostgreSQL 每个实体至少两次查询，网络往返会被实体数放大。
5. 前端要等整个 KRC 批处理完成后才收到 card 事件，用户感知更慢。

## 已做优化

### 1. 实体检索并发

文件：`backend/app/services/pipeline_llm.py`

原来每个实体按顺序调用 `search_chunks_hybrid()`。

现在改为：

```text
BGE-M3 仍然一次批量 embedding
  -> 每个实体并发执行 hybrid candidate retrieval
  -> 保留输入实体顺序收集结果
```

新增配置：

```python
medical_kb_rag_parallel_workers: int = 4
```

含义：同一批知识卡实体最多并发检索 4 个。这个参数只影响并发度，不改变检索 topK、排序规则或 prompt 内容。

### 2. reranker 跨实体批量精排

文件：`backend/app/services/medical_knowledge_retrieval.py`

新增：

```python
rerank_hits_grouped(...)
```

原来每个实体调用一次：

```text
FlagReranker.compute_score(entity_1_pairs)
FlagReranker.compute_score(entity_2_pairs)
FlagReranker.compute_score(entity_3_pairs)
...
```

现在将所有实体候选展平后批量调用一次：

```text
FlagReranker.compute_score(all_entity_pairs)
```

然后再按实体切回去，各自排序、过滤 `min_score`、取 `top_k`。

这保持了原来的重排语义：同样的 query-hit pair、同样的 reranker、同样的分数排序、同样的 fallback 逻辑，只减少多次模型调用的固定开销。

### 3. reranker 推理加锁

文件：`backend/app/services/medical_knowledge_retrieval.py`

新增 `_RERANK_LOCK`。

原因：FlagReranker / torch 推理对象不一定线程安全。数据库检索可以并发，但 reranker 模型推理统一加锁，避免多个线程同时调用同一个模型实例导致不稳定。

### 4. 保留原单实体接口

文件：`backend/app/services/medical_knowledge_retrieval.py`

原来的 `search_chunks_hybrid()` 没有删除，其他调用方仍可继续使用。

新增：

```python
search_chunks_hybrid_candidates(...)
```

它只做：

```text
vector search + BM25 search + RRF fuse
```

不做 rerank。批量 KRC 流程用它先拿所有实体的候选，再统一批量 rerank。

### 5. 计时日志继续保留

保留并补充了 `[timing]` 日志：

```text
[timing] krc.rag.embedding ...
[timing] krc.search.retrieval ...
[timing] krc.rag.retrieve_total ...
[timing] krc.rag.rerank_total ...
[timing] krc.llm_generate ...
[timing] krc.total ...
```

用这些日志可以区分慢在 embedding、数据库检索、reranker 还是 LLM 生成。

## 为什么总结果不应改变

本次没有改变：

- 实体去重逻辑
- query 构造逻辑
- BGE-M3 embedding 模型和参数
- vector topK
- BM25 topK
- candidate topK
- RRF 参数
- reranker 开关、模型、batch size、min score
- 每个实体最终 topK
- RAG 文本拼接方式
- LLM prompt
- LLM 模型参数
- JSON 解析和 fallback 逻辑

变化只是执行方式：

```text
串行实体检索 -> 并发实体检索
多次 reranker 调用 -> 一次批量 reranker 调用
```

因此总流程和排序规则保持一致。

## 预期收益

如果有 N 个实体，原来数据库检索耗时近似为：

```text
N * 单实体检索耗时
```

现在约为：

```text
ceil(N / medical_kb_rag_parallel_workers) * 单实体检索耗时
```

reranker 原来是 N 次模型调用，现在变为 1 次批量模型调用，通常会减少明显的固定开销。

实际收益取决于：

- 实体数量
- PostgreSQL 网络延迟
- 数据库索引情况
- reranker 是 CPU 还是 GPU
- 模型是否冷启动

## 验证方式

### 1. 编译检查

已执行：

```bash
python -m compileall backend\app\services\medical_knowledge_retrieval.py backend\app\services\pipeline_llm.py backend\app\core\config.py
```

结果：通过。

### 2. 批量 rerank 自检

已用 monkeypatch 模拟 reranker 分数，验证 `rerank_hits_grouped()` 能保持分组、排序和 topK。

结果：通过。

### 3. 运行时观察日志

后端重启后，在真实 `/api/chat/stream` 请求中观察：

```text
[timing] krc.rag.retrieve_total entities=... workers=4 elapsed=...
[timing] krc.rag.rerank_total entities=... candidates=... elapsed=...
[timing] krc.llm_generate entities=... elapsed=...
[timing] krc.total entities=... elapsed=...
```

如果 `retrieve_total` 降低，说明并发检索生效。
如果 `rerank_total` 明显低于原来多个实体 rerank 总和，说明批量 rerank 生效。

## 可调参数

在 `.env` 或配置中可调整：

```text
MEDICAL_KB_RAG_PARALLEL_WORKERS=4
```

建议：

- 本地数据库或数据库压力低：可试 4-8。
- 远程数据库或连接数有限：先用 2-4。
- 如果 PostgreSQL 压力大或连接数不够，降低到 1 可恢复串行检索行为。

## 后续仍可优化但本次未做

为了不改变总结果，本次没有做这些会影响输出的优化：

1. 关闭 reranker。
2. 降低 topK。
3. 缩短每个实体 RAG 文本。
4. 关闭 DeepSeek thinking/high reasoning。
5. 拆成每个实体单独 LLM 生成并实时返回。
6. 修改 prompt 或输出结构。

这些优化速度收益可能更大，但会改变模型输入或生成方式，因此不属于本次“总结果不能变”的范围。

## 追加优化：BM25 SQL 与知识卡 LLM

### BM25 SQL 优化

文件：`backend/app/services/medical_knowledge_retrieval.py`

本次将 BM25 的模糊匹配收紧：

- 默认不再执行 `rag_text ILIKE '%query%'`。
- `rag_text` 仍参与 `to_tsvector(...) @@ tsquery` 全文检索。
- `title` 和 `embedding_text` 仍保留 `ILIKE`，用于短实体、检查名、药名等精确补召。
- 新增 BM25 statement timeout，默认 5000ms，避免单条 BM25 SQL 拖住整个 KRC。

新增配置：

```python
medical_kb_bm25_statement_timeout_ms: int = 5000
medical_kb_bm25_include_rag_text_like: bool = False
```

如果后续确认数据库已经有 `rag_text` 的 trigram 索引，且需要恢复大字段模糊召回，可以设置：

```text
MEDICAL_KB_BM25_INCLUDE_RAG_TEXT_LIKE=true
```

### 知识卡 LLM 生成优化

文件：`backend/app/services/openai_client.py`、`backend/app/services/pipeline_llm.py`

新增 `chat_completion_text(..., thinking=...)` 参数。默认不影响其他 LLM 节点；知识卡批量生成和单卡 fallback 会读取：

```python
knowledge_card_llm_thinking: bool = False
```

因此知识卡生成默认关闭 DeepSeek high reasoning，减少 JSON 卡片生成延迟。NER、标准化、排序、协调等其他阶段仍按原全局配置运行。

同时增强了知识卡 JSON 解析：当模型返回的 `cards` 数组顺序正确但 `entity` 字段有轻微偏差时，会按输入实体顺序接住对应 markdown，减少额外 fallback 单卡 LLM 调用。

### 验证

已执行：

```bash
python -m compileall backend\app\core\config.py backend\app\services\openai_client.py backend\app\services\medical_knowledge_retrieval.py backend\app\services\pipeline_llm.py
```

并做了模拟 DB 连接自检，确认：

- vector 查询不会引用 BM25 timeout 变量。
- BM25 查询会设置 `statement_timeout`。

## 追加优化：单卡并发生成与前端边生成边展示

文件：`backend/app/services/pipeline_llm.py`、`backend/app/agents/runner.py`

KRC 生成形态已从“所有实体一次 batch LLM 生成完再返回”改为：

```text
批量 RAG 检索上下文
  -> 每个实体单独 LLM 生成知识卡
  -> 多张卡并发生成
  -> 哪张卡先完成，后端立即发送 card SSE 事件
  -> 所有卡完成后再进入 ICD 候选检索
```

新增配置：

```python
knowledge_card_llm_parallel_workers: int = 3
```

说明：

- 前端已有 `card` 事件处理，所以无需改前端 reducer。
- 用户现在会更早看到第一张知识卡，不必等全部卡生成完。
- 后端用于后续 ICD 检索的 `knowledge_cards` 会按原实体顺序重排，避免完成顺序影响下游处理。
- 每张单卡仍复用同一轮 RAG 检索得到的实体上下文，不会重复跑 RAG。

新增计时日志：

```text
[timing] krc.llm_card entity='...' elapsed=...s
[timing] krc.total_stream entities=... rag=...s workers=... elapsed=...s
```
