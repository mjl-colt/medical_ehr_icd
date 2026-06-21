# RAG 知识卡片增强交接文档

本文档交接的是项目中“RAG 增强知识卡片生成”这一块，不是 ICD 候选召回的 FAISS RAG。

这条链路的目标是：在系统从 EHR 中抽取并标准化医学实体后，为每个实体生成一张更可靠的知识卡片。生成知识卡片前，系统会先用实体名去医学知识库中检索相关资料，再把检索到的 `rag_text` 拼进大模型提示词，让大模型基于“病历上下文 + 检索资料”写卡片，减少空泛和幻觉。

## 1. 总体流程

主流程位置：

- `backend/app/agents/runner.py`
- `backend/app/agents/nodes.py`
- `backend/app/services/pipeline_llm.py`
- `backend/app/services/medical_knowledge_retrieval.py`
- `backend/app/services/embedding_bge_m3.py`

流程如下：

```text
用户输入 EHR
  -> NER/RR 抽取医学实体
  -> LLM 标准化实体名称
  -> kcr_step 进入知识卡片生成
  -> 对每个标准化实体构造 RAG 查询
  -> BGE-M3 生成查询向量
  -> pgvector 向量召回
  -> PostgreSQL 全文/BM25 召回
  -> RRF 融合两路候选
  -> 可选 BGE reranker 精排
  -> 拼接命中的 rag_text
  -> LLM 批量生成知识卡片 JSON
  -> SSE 返回 card 事件给前端
```

入口函数是 `backend/app/agents/nodes.py` 中的 `kcr_step()`：

```python
cards = await pipeline_llm.knowledge_cards_batch(state["ehr_text"], unique)
```

核心生成函数是 `backend/app/services/pipeline_llm.py` 中的：

```python
async def knowledge_cards_batch(ehr: str, entity_keys: list[str]) -> dict[str, str]
```

## 2. 这块用到了哪些模型

### 2.1 大语言模型

用于：

- 实体标准化
- 根据 EHR 和检索资料生成知识卡片
- 后续排序、协调、解释等其他节点

配置项：

```env
LLM_BASE_URL=https://api.deepseek.com
LLM_API_KEY=你的 key
DEEPSEEK_API_KEY=你的 key
LLM_MODEL=deepseek-v4-pro
LLM_JSON_USE_STREAM=true
```

`LLM_API_KEY` 和 `DEEPSEEK_API_KEY` 二选一即可。代码里优先使用 `LLM_API_KEY`，如果为空再用 `DEEPSEEK_API_KEY`。

相关代码：

- `backend/app/core/config.py`
- `backend/app/services/openai_client.py`
- `backend/app/services/pipeline_llm.py`

### 2.2 BGE-M3 向量模型

用于把每个实体查询转成稠密向量，然后去 `medical_knowledge_chunks.embedding` 字段做 pgvector 相似度检索。

默认配置：

```env
BGE_M3_MODEL_NAME=D:/models/bge-m3
BGE_M3_USE_FP16=false
BGE_M3_MAX_LENGTH=512
```

代码中默认值也写在 `backend/app/core/config.py`：

```python
bge_m3_model_name: str = "D:/models/bge-m3"
bge_m3_use_fp16: bool = False
bge_m3_max_length: int = 512
```

如果本机没有 `D:/models/bge-m3`，可以改成 HuggingFace 模型名：

```env
BGE_M3_MODEL_NAME=BAAI/bge-m3
```

但第一次运行需要能联网下载模型。服务器环境建议提前把模型下载到本地路径，再配置成本地路径。

相关代码：

- `backend/app/services/embedding_bge_m3.py`

### 2.3 BGE reranker 精排模型

用于在向量召回和 BM25 召回融合后，对候选知识片段再排序。

默认配置：

```env
MEDICAL_KB_RERANK_ENABLED=true
MEDICAL_KB_RERANK_MODEL_NAME=D:/models/bge-reranker-v2-m3
MEDICAL_KB_RERANK_MIN_SCORE=0.0
MEDICAL_KB_RERANK_BATCH_SIZE=12
```

如果本机没有 reranker 模型，可以先关闭精排：

```env
MEDICAL_KB_RERANK_ENABLED=false
```

关闭后系统会直接使用 RRF 融合结果，不影响知识卡片生成，只是召回质量可能略差。

相关代码：

- `backend/app/services/medical_knowledge_retrieval.py`

## 3. 数据库要求

知识卡片 RAG 使用 PostgreSQL + pgvector。数据库连接由下面变量控制：

```env
MEDICAL_KB_PG_URL=postgresql://postgres:123@127.0.0.1:5432/medical_rag
```

如果这个变量为空，或者 `MEDICAL_KB_TOP_K <= 0`，知识卡片不会走向量检索，会使用占位提示：

```text
（无向量检索命中；请仅依据 EHR 与术语撰写，勿编造检索内容。）
```

### 3.1 表结构

代码要求数据库里存在表：

```text
medical_knowledge_chunks
```

检索代码读取的字段包括：

```text
source
concept_id
chunk_id
language
title
disease_group
chunk_type
metadata
embedding_text
rag_text
embedding
```

其中最关键的是：

- `embedding`：BGE-M3 生成的向量，必须和线上查询使用同一个 BGE-M3 模型生成。
- `embedding_text`：用于检索的文本。
- `rag_text`：真正拼给大模型作为参考资料的文本。
- `title`：用于全文检索和模糊匹配。
- `source`、`disease_group`：可选过滤字段。

注意：离线入库时的向量模型必须和运行时 `BGE_M3_MODEL_NAME` 保持一致，否则向量空间不一致，召回会变差。

### 3.2 索引

项目提供了索引 SQL：

```text
backend/scripts/medical_kb_indexes.sql
```

在 PostgreSQL 中执行：

```bash
psql "postgresql://postgres:123@127.0.0.1:5432/medical_rag" -f backend/scripts/medical_kb_indexes.sql
```

这个脚本会创建：

- `pg_trgm` 扩展
- 全文检索 GIN 索引
- title 三元组索引
- embedding_text 三元组索引
- source/disease_group 普通索引

pgvector 的向量索引不在这个脚本里，如果数据量大，建议额外为 `embedding` 建 ivfflat 或 hnsw 索引，具体依赖本机 pgvector 版本。

## 4. 环境变量完整说明

这些变量写在 `backend/.env`。

### 4.1 RAG 知识库连接

```env
MEDICAL_KB_PG_URL=postgresql://postgres:123@127.0.0.1:5432/medical_rag
```

说明：

- 指向医学知识库 PostgreSQL。
- 为空则知识卡片不检索数据库。

### 4.2 每个实体最终取几条资料

```env
MEDICAL_KB_TOP_K=2
```

说明：

- 每个实体最终拼给 LLM 的知识片段数量。
- 建议 2 到 3。
- 太小可能资料不够，太大会让提示词变长、噪声变多。

### 4.3 知识库过滤

```env
MEDICAL_KB_SOURCE=
MEDICAL_KB_DISEASE_GROUP=
```

说明：

- 为空表示不过滤。
- 如果只想用某个数据源或疾病分组，可以填具体值。
- 过滤条件会同时作用于向量检索和 BM25 检索。

### 4.4 向量召回数量

```env
MEDICAL_KB_VECTOR_TOP_K=8
```

说明：

- 每个实体先用 BGE-M3 向量召回多少条。
- 召回阶段建议比最终 `MEDICAL_KB_TOP_K` 大。

### 4.5 BM25/全文召回数量

```env
MEDICAL_KB_BM25_TOP_K=8
```

说明：

- 每个实体用 PostgreSQL 全文检索和 ILIKE 模糊匹配召回多少条。
- 对短实体、药品名、检查名比较有帮助。

### 4.6 融合候选数量

```env
MEDICAL_KB_CANDIDATE_TOP_K=12
```

说明：

- 向量召回和 BM25 召回先通过 RRF 融合，保留多少条候选进入 reranker。
- 建议 10 到 20。

### 4.7 RRF 参数

```env
MEDICAL_KB_RRF_K=60
```

说明：

- RRF 是 Reciprocal Rank Fusion，用来融合向量检索和 BM25 排名。
- 默认 60 比较稳，一般不需要改。

### 4.8 reranker 开关和模型

```env
MEDICAL_KB_RERANK_ENABLED=true
MEDICAL_KB_RERANK_MODEL_NAME=D:/models/bge-reranker-v2-m3
MEDICAL_KB_RERANK_MIN_SCORE=0.0
MEDICAL_KB_RERANK_BATCH_SIZE=12
```

说明：

- `MEDICAL_KB_RERANK_ENABLED=true`：启用交叉编码器精排。
- `MEDICAL_KB_RERANK_MODEL_NAME`：本地 reranker 模型路径或 HuggingFace 模型名。
- `MEDICAL_KB_RERANK_MIN_SCORE`：低于这个分数的结果丢弃。
- `MEDICAL_KB_RERANK_BATCH_SIZE`：精排 batch size，显存小就调低。

如果 reranker 加载失败，代码会记录 warning，并在当前进程内自动降级为不使用 reranker。

### 4.9 BGE-M3 向量模型

```env
BGE_M3_MODEL_NAME=D:/models/bge-m3
BGE_M3_USE_FP16=false
BGE_M3_MAX_LENGTH=512
```

说明：

- `BGE_M3_MODEL_NAME`：向量模型路径或模型名。
- `BGE_M3_USE_FP16=true`：适合 GPU 推理，CPU 上建议 false。
- `BGE_M3_MAX_LENGTH=512`：查询文本最大长度。

## 5. 推荐 backend/.env 示例

```env
LLM_BASE_URL=https://api.deepseek.com
LLM_API_KEY=填自己的key
LLM_MODEL=deepseek-v4-pro
LLM_JSON_USE_STREAM=true

MEDICAL_KB_PG_URL=postgresql://postgres:123@127.0.0.1:5432/medical_rag
MEDICAL_KB_TOP_K=2
MEDICAL_KB_SOURCE=
MEDICAL_KB_DISEASE_GROUP=
MEDICAL_KB_VECTOR_TOP_K=8
MEDICAL_KB_BM25_TOP_K=8
MEDICAL_KB_CANDIDATE_TOP_K=12
MEDICAL_KB_RERANK_ENABLED=true
MEDICAL_KB_RERANK_MODEL_NAME=D:/models/bge-reranker-v2-m3
MEDICAL_KB_RERANK_MIN_SCORE=0.0
MEDICAL_KB_RERANK_BATCH_SIZE=12
MEDICAL_KB_RRF_K=60

BGE_M3_MODEL_NAME=D:/models/bge-m3
BGE_M3_USE_FP16=false
BGE_M3_MAX_LENGTH=512
```

如果没有 reranker 模型，先这样跑通：

```env
MEDICAL_KB_RERANK_ENABLED=false
```

## 6. 安装依赖

进入后端目录：

```bash
cd backend
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

知识卡片 RAG 相关依赖主要是：

```text
FlagEmbedding==1.2.10
psycopg[binary]==3.1.18
pgvector==0.2.5
numpy==1.24.4
```

如果要用 GPU，需要根据机器 CUDA 版本单独安装合适的 PyTorch。当前 `requirements.txt` 没有固定 torch 版本，实际部署时要确认 `FlagEmbedding` 能正常 import。

## 7. 启动方式

### 7.1 启动 PostgreSQL

确认数据库可连：

```bash
psql "postgresql://postgres:123@127.0.0.1:5432/medical_rag"
```

确认表存在：

```sql
SELECT count(*) FROM medical_knowledge_chunks;
```

执行索引脚本：

```bash
psql "postgresql://postgres:123@127.0.0.1:5432/medical_rag" -f backend/scripts/medical_kb_indexes.sql
```

### 7.2 启动后端

```bash
cd backend
.venv\Scripts\python.exe -m uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
```

### 7.3 启动前端

```bash
cd frontend
npm install
npm run dev
```

浏览器打开：

```text
http://localhost:5173
```

## 8. 代码级流程说明

### 8.1 进入知识卡片节点

文件：`backend/app/agents/runner.py`

流水线中 `kcr` 节点对应知识卡片：

```python
("kcr", "kcr_node", nodes.kcr_step)
```

当 `kcr` 完成后，会通过 SSE 发给前端：

```python
yield {"event": "card", "data": json.dumps({"entity": ent, "markdown": md}, ensure_ascii=False)}
```

### 8.2 收集实体并批量生成卡片

文件：`backend/app/agents/nodes.py`

`kcr_step()` 会从 `state["normalized"]` 中取标准化实体名，去重后调用：

```python
pipeline_llm.knowledge_cards_batch(state["ehr_text"], unique)
```

### 8.3 批量 RAG 检索

文件：`backend/app/services/pipeline_llm.py`

`knowledge_cards_batch()` 先截取 EHR 前 1200 字：

```python
excerpt = ehr[:1200]
```

然后根据 `MEDICAL_KB_PG_URL` 和 `MEDICAL_KB_TOP_K` 判断是否启用 RAG：

```python
url = (s.medical_kb_pg_url or "").strip()
top_k = max(0, int(s.medical_kb_top_k))
```

如果启用，则在线程池中执行同步检索函数：

```python
_knowledge_cards_batch_sync_rag_blocks(...)
```

这样做是为了避免 BGE 编码和数据库查询阻塞 asyncio 事件循环。

### 8.4 查询构造

文件：`backend/app/services/medical_knowledge_retrieval.py`

当前查询构造很简单：

```python
def build_query_text(entity: str, ehr_excerpt: str) -> str:
    return (entity or "").strip()
```

也就是说，知识卡片 RAG 当前主要用“标准化实体名”去搜知识库，没有把 EHR 摘要拼进查询。

如果后续想增强，可以改成：

```python
return f"{entity}\n病历上下文：{ehr_excerpt[:300]}"
```

但要注意，拼太多 EHR 会引入噪声，尤其是多个疾病混在一段病历里时。

### 8.5 BGE-M3 编码

文件：`backend/app/services/embedding_bge_m3.py`

模型单例加载：

```python
get_embedder_singleton()
```

批量编码：

```python
mat = get_embedder_singleton().encode(queries, batch_size=max(1, len(queries)))
```

返回的是 dense vectors，用于 pgvector 检索。

### 8.6 混合检索

文件：`backend/app/services/medical_knowledge_retrieval.py`

核心函数：

```python
search_chunks_hybrid(...)
```

内部有三步：

1. `search_chunks()`：向量检索。
2. `search_chunks_bm25()`：PostgreSQL 全文检索 + ILIKE 模糊匹配。
3. `rrf_fuse()`：融合两路排名。
4. `rerank_hits()`：可选 reranker 精排。

向量检索 SQL 的关键逻辑：

```sql
1 - (embedding <=> %(embedding)s::vector) AS similarity
ORDER BY embedding <=> %(embedding)s::vector
```

BM25 检索会查：

- `title`
- `embedding_text`
- `rag_text`

### 8.7 拼接检索结果

文件：`backend/app/services/medical_knowledge_retrieval.py`

只把 `rag_text` 拼给大模型：

```python
join_rag_texts_only(hits)
```

多个片段之间用：

```text
---
```

隔开。

每个实体的 RAG 文本会被截断：

```python
per_entity_rag_max_chars = 2400
```

所有实体的上下文 JSON 如果超过 28000 字符，也会整体截断，避免 prompt 过长。

### 8.8 LLM 生成知识卡片

文件：`backend/app/core/prompts.py`

提示词模板：

```python
KNOWLEDGE_CARDS_BATCH_V1
```

输入包括：

- `ehr_excerpt`：EHR 摘要
- `entities_json`：实体列表
- `per_entity_retrieved_context_json`：每个实体对应的检索资料

要求 LLM 输出严格 JSON：

```json
{
  "cards": [
    {
      "entity": "实体名",
      "markdown": "知识卡片正文"
    }
  ]
}
```

解析函数：

```python
_parse_knowledge_cards_batch_llm(raw)
```

如果某个实体没有解析到卡片，会回退调用单卡生成函数 `knowledge_card(ehr, k)`。注意当前文件中单卡函数主体大部分是历史注释，实际维护时要确认该回退路径是否完整可用。

## 9. 如何验证 RAG 是否生效

### 9.1 看后端日志

启动后端后，输入一段 EHR。如果 RAG 正常，会看到 BGE 模型加载、数据库查询等耗时。当前代码里还有调试输出：

```python
print(entity_keys)
```

和：

```python
print(f"cards: {cards}")
```

如果检索失败，`medical_knowledge_retrieval.py` 会记录异常日志：

```text
medical_knowledge_chunks vector search failed
medical_knowledge_chunks bm25 search failed
```

### 9.2 直接用数据库检查

确认表里有数据：

```sql
SELECT source, title, left(rag_text, 80)
FROM medical_knowledge_chunks
LIMIT 5;
```

确认 embedding 不为空：

```sql
SELECT count(*)
FROM medical_knowledge_chunks
WHERE embedding IS NOT NULL;
```

### 9.3 临时关闭 RAG 对比

把：

```env
MEDICAL_KB_PG_URL=
```

或：

```env
MEDICAL_KB_TOP_K=0
```

然后重启后端。此时知识卡片只能依据 EHR 和术语生成。再恢复 RAG 配置，对比卡片是否更具体。

## 10. 常见问题

### 10.1 一启动就卡在加载模型

第一次加载 BGE-M3 或 reranker 会比较慢，尤其是 CPU 环境。确认：

- 模型路径存在。
- 如果填的是 HuggingFace 模型名，机器能联网。
- CPU 环境不要开 `BGE_M3_USE_FP16=true`。

### 10.2 报 rerank model path does not exist

说明：

```env
MEDICAL_KB_RERANK_MODEL_NAME=D:/models/bge-reranker-v2-m3
```

这个路径不存在。

解决方法：

```env
MEDICAL_KB_RERANK_ENABLED=false
```

或者把模型下载到对应路径。

### 10.3 知识卡片内容很空

排查顺序：

1. `MEDICAL_KB_PG_URL` 是否为空。
2. PostgreSQL 是否能连接。
3. `medical_knowledge_chunks` 是否有数据。
4. `embedding` 是否用同一个 BGE-M3 生成。
5. `MEDICAL_KB_SOURCE`、`MEDICAL_KB_DISEASE_GROUP` 是否过滤太严。
6. `MEDICAL_KB_TOP_K` 是否太小。

### 10.4 检索命中不相关

可以尝试：

```env
MEDICAL_KB_TOP_K=2
MEDICAL_KB_VECTOR_TOP_K=12
MEDICAL_KB_BM25_TOP_K=12
MEDICAL_KB_CANDIDATE_TOP_K=20
MEDICAL_KB_RERANK_ENABLED=true
```

如果还不行，优先检查离线入库的 `embedding_text` 和 `rag_text` 质量。

### 10.5 数据库查询慢

处理方式：

1. 执行 `backend/scripts/medical_kb_indexes.sql`。
2. 给 `embedding` 建 pgvector 索引。
3. 减小 `MEDICAL_KB_VECTOR_TOP_K`、`MEDICAL_KB_BM25_TOP_K`、`MEDICAL_KB_CANDIDATE_TOP_K`。
4. 关闭 reranker 或降低 `MEDICAL_KB_RERANK_BATCH_SIZE`。

## 11. 师弟接手时最应该看哪几个文件

建议按这个顺序看：

```text
backend/app/agents/runner.py
backend/app/agents/nodes.py
backend/app/services/pipeline_llm.py
backend/app/services/medical_knowledge_retrieval.py
backend/app/services/embedding_bge_m3.py
backend/app/core/config.py
backend/app/core/prompts.py
backend/scripts/medical_kb_indexes.sql
```

其中最关键的是：

- `nodes.py`：知道知识卡片节点什么时候被调用。
- `pipeline_llm.py`：知道 RAG 资料如何被拼进 prompt。
- `medical_knowledge_retrieval.py`：知道向量检索、BM25、RRF、reranker 怎么跑。
- `config.py`：知道环境变量名和默认值。

## 12. 一句话总结

RAG 知识卡片增强的本质是：对每个标准化医学实体，用 BGE-M3 从 PostgreSQL/pgvector 医学知识库中召回相关 `rag_text`，再把这些资料和 EHR 摘要一起交给大模型，让大模型批量生成更专业、更贴近病历、也更少幻觉的 Markdown 知识卡片。
