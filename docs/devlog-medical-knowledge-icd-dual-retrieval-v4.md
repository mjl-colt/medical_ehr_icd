# 医学知识增强与 ICD 双路召回优化 V4 技术文档

## 1. 文档信息

- 实施状态：代码修改、专项单元测试和模块集成测试已完成；按用户要求暂停剩余全量环境测试。
- 实施目标：将知识卡改造成结构化检索卡，重构 CSV BM25 与 FAISS 两条支线的查询、过滤和去重逻辑，并同步升级粗排、三专家精排和仲裁提示词。
- 外部兼容：`CodingState` 固定输入、各节点固定输出 key、SSE 事件类型及前端接口保持不变。
- 正确命中口径：必须命中完整 ICD 扩展码，例如 `E11.900`。
- 后续精度目标：获得带 gold ICD 的数据后，以完整扩展码 `Recall@36 >= 98%` 为调参约束。

## 2. 变更摘要

本次实现完成了以下数据流调整：

1. 医学知识增强 LLM 不再生成自由 Markdown、修饰查询或排除词，只生成一条 `semantic_query` 和 1～5 条 `keyword_queries`；
2. 兼容前端的 Markdown 由后端根据上述两个字段确定性渲染；
3. CSV 支线只使用 `keep=true` 的 `normalized`、全部知识增强关键词和完整 EHR，不再使用 raw 实体，也不再限制查询数量；
4. 每条 BM25 查询应用查询内相对阈值 `0.5`，过滤后最多取 Top-12；同一 ICD code 跨查询只保留最高相对相似度；
5. FAISS 支线使用全部去重后的 `semantic_query`，每条查询 Top-5、余弦阈值 `0.30`；同一 code 只保留最高余弦相似度；
6. 两路按完整 code 使用等权 RRF 融合，权重均为 1、`k=60`，不使用 `avoid_terms`，不再设置 36 条全局召回池上限；
7. 候选超过 15 条时执行可多轮收敛的平衡分组粗排，目标约 12 条、允许 10～15 条；
8. 三位专家独立读取同一份完整 EHR 和全部粗排候选，对所有候选评分并完整排序；
9. 仲裁专家读取完整 EHR 及三份完整 code/score 排名，候选非空时输出 1～7 条。

## 3. 优化后的全链路

```mermaid
flowchart TD
    EHR["完整 EHR，最多 32000 字符"] --> NER["NER：抽取 dis / sym"]
    NER --> STD["术语标准化"]
    STD --> KEEP["keep=true 的 normalized 实体"]

    EHR --> KLLM["批量知识增强 LLM"]
    KEEP --> KLLM
    KLLM --> SQ["每实体 1 条 semantic_query"]
    KLLM --> KQ["每实体 1～5 条 keyword_queries"]
    SQ --> CARD["后端确定性渲染 Markdown"]
    KQ --> CARD
    CARD --> SSE["现有 card SSE"]

    KEEP --> CSVQ["normalized 查询"]
    KQ --> CSVQ2["keyword 查询"]
    EHR --> CSVQ3["EHR 全文查询"]
    CSVQ --> CSVDEDUP["查询文本去重，无数量上限"]
    CSVQ2 --> CSVDEDUP
    CSVQ3 --> CSVDEDUP
    CSVDEDUP --> BM25["仅索引 CSV 疾病名称的 BM25"]
    BM25 --> BF["每查询 relative >= 0.5，再取 Top-12"]
    BF --> BMAX["同 code 取最高 BM25 相对分"]

    SQ --> SQDEDUP["semantic_query 去重，无数量上限"]
    SQDEDUP --> EMB["批量 GTE 向量化 + L2 归一化"]
    EMB --> FAISS["FAISS 每查询 Top-5，cosine >= 0.30"]
    FAISS --> FMAX["同 code 取最高余弦相似度"]

    BMAX --> RRF["等权 RRF：1 / 1，k=60"]
    FMAX --> RRF
    RRF --> UNION["完整 code 去重后的全部并集，无全局池上限"]
    UNION --> COUNT{"候选数 > 15?"}
    COUNT -- "否" --> FINE["全部候选进入三专家精排"]
    COUNT -- "是" --> COARSE["平衡分组 + 按组配额 LLM 粗排"]
    COARSE --> AGAIN{"本轮输出仍 > 15?"}
    AGAIN -- "是" --> COARSE
    AGAIN -- "否，目标约 12" --> FINE

    FINE --> EXP["ICD 编码员：全量评分排序"]
    FINE --> CLI["住院/全科医生：全量评分排序"]
    FINE --> OUT["门诊医生：全量评分排序"]
    EHR --> EXP
    EHR --> CLI
    EHR --> OUT
    EXP --> COORD["仲裁专家：综合三份 code/score"]
    CLI --> COORD
    OUT --> COORD
    EHR --> COORD
    COORD --> FINAL["候选非空时输出 1～7 条完整 ICD 扩展码"]
```

## 4. 数据契约

### 4.1 标准化实体输入

检索层仍从 `state["normalized"]` 读取，不新增 NER 接口字段。有效实体示例：

```json
{
  "raw": "糖病",
  "normalized": "2型糖尿病",
  "type": "dis",
  "keep": true
}
```

规则：

- 只承接 `dis/disease` 和 `sym/symptom`；
- 生产标准化节点已过滤 `keep=false` 项，CSV 查询构造器再次进行兼容性检查；
- raw 只保留在上游审计数据中，不进入 V4 CSV 检索。

### 4.2 结构化检索卡

LLM 对每个标准化实体输出：

```json
{
  "entity": "2型糖尿病",
  "semantic_query": "门诊病历明确支持2型糖尿病，未提供并发症证据",
  "keyword_queries": ["2型糖尿病", "成人型糖尿病"]
}
```

服务端规范化后的内部结构仅包含：

```json
{
  "semantic_query": "门诊病历明确支持2型糖尿病，未提供并发症证据",
  "keyword_queries": ["2型糖尿病", "成人型糖尿病"],
  "markdown": "由后端确定性生成的兼容展示文本"
}
```

约束：

- `semantic_query` 恰好一条，最多 120 字；缺失时回退为实体名；
- `keyword_queries` 每实体 1～5 条、每条最多 30 字、稳定去重；缺失时回退为实体名；
- LLM 返回的 `markdown`、`modifier_queries`、`avoid_terms` 即使存在也会被忽略；
- `knowledge_card_avoid_terms()` 保留函数名以兼容固定编排，但固定返回空数组。

对应 state 字段保持为：

- `knowledge_cards`：兼容 Markdown；
- `knowledge_card_structured`：结构化卡；
- `knowledge_card_keyword_queries`：CSV 查询词；
- `knowledge_card_semantic_queries`：FAISS 查询句；
- `knowledge_card_avoid_terms`：兼容空映射/空数组，不参与召回。

### 4.3 查询规格

CSV 查询规格示例：

```json
{
  "text": "2型糖尿病",
  "weight": 1.0,
  "source": "normalized",
  "sources": ["normalized", "keyword"],
  "entities": ["2型糖尿病"]
}
```

相同文本只执行一次检索；`sources` 和 `entities` 合并所有来源，供 trace 审计。三类查询均等权：

```text
Q_csv = unique(normalized + keyword_queries + 完整 ehr_text)
Q_faiss = unique(semantic_query)
```

### 4.4 候选接口

固定字段仍为 `code/name/score`，同时增加或保留审计字段。

CSV 候选关键字段：

```json
{
  "code": "E11.900",
  "name": "2型糖尿病",
  "score": 1.0,
  "bm25_raw_score": 87.42,
  "bm25_relative_score": 1.0,
  "match_query": "2型糖尿病",
  "match_query_source": "normalized",
  "all_match_queries": ["2型糖尿病"],
  "all_match_sources": ["normalized", "keyword"],
  "retrieval_source": "csv"
}
```

FAISS 候选关键字段：

```json
{
  "code": "E11.900",
  "name": "2型糖尿病",
  "score": 0.82,
  "rag_similarity": 0.82,
  "match_query": "门诊病历明确支持2型糖尿病",
  "all_match_queries": ["门诊病历明确支持2型糖尿病"],
  "retrieval_source": "rag"
}
```

融合结果继续输出 `score`（归一化 RRF 分），并携带 `rrf_score`、`csv_rank`、`rag_rank`、各路原分和 RRF contribution。

## 5. 医学知识增强实现

### 5.1 批处理与长度预算

`knowledge_cards_batch_structured()`：

1. 对实体名首序去重；
2. 使用完整、最多 32000 字符 EHR；
3. 医学知识库启用时先批量准备每实体上下文；
4. `_knowledge_card_batches()` 按请求字符预算动态拆批，不丢实体；
5. 每批使用 V3 提示词请求严格 JSON；
6. 首次缺项或格式错误时最多短修复 1 次；
7. 仍失败的实体确定性回退为实体名 semantic/keyword；
8. 最后由 `_normalize_card_struct()` 校验并生成 Markdown。

### 5.2 知识卡提示词

新增 `KNOWLEDGE_CARDS_RETRIEVAL_V3`，只接受：

```json
{
  "ehr": "完整EHR",
  "entities": ["标准化实体"],
  "retrieved_context": {"标准化实体": "医学知识库上下文"}
}
```

提示词包含角色、任务、严格 JSON schema、长度约束和一个紧凑 few-shot。医学知识只能辅助术语表达，不能覆盖 EHR 事实或新增诊断。

## 6. CSV BM25 支线

### 6.1 文档与 tokenizer

BM25 文档只索引 ICD CSV 的“疾病名称”列，code 仅作为 metadata。查询和文档使用相同处理：

1. Unicode NFKC；
2. 小写与空白归一；
3. jieba 精确分词；
4. 中文 2-gram、3-gram；
5. 完整中文短语 token；
6. ASCII/数字完整 token。

### 6.2 阈值语义

BM25 原始分无固定上限，因此 `0.5` 被实现为每条查询内部的相对阈值：

```text
relative(q, code) = raw_bm25(q, code) / top1_positive_raw_bm25(q)
保留：raw > 0 且 relative >= 0.5
```

精确疾病名称在极小语料中即使 Okapi IDF 为 0 或负数，也按最强文本命中处理；同名的多个完整扩展码一起保留。

每条查询过滤后最多保留 12 条。注意：Top-12 是单查询安全上限，不是查询数量上限或全局候选池上限。

### 6.3 源内去重

同一完整 code 被不同 normalized、keyword 或 EHR 查询命中时：

```text
CSVScore(code) = max(relative(query, code))
```

不再跨查询累加，不使用 raw/dis/sym/source 权重。最佳命中的稳定决胜顺序是：

1. 相对分更高；
2. 精确疾病名称命中优先；
3. BM25 原始分更高；
4. code 字典序。

全部命中查询和来源仍保存在审计字段中。

## 7. FAISS 支线

`search_weighted_queries()` 的 V4 路径执行：

1. 对全部 semantic query 做大小写无关去重；
2. 一次批量编码全部查询；
3. 向量 L2 归一化；
4. 每条查询执行 FAISS Top-5；
5. 过滤余弦相似度 `< 0.30` 的命中；
6. 同一完整 code 只保留最高余弦相似度：

```text
RAGScore(code) = max(cosine(query, code))
```

多条 semantic query 的分数不相加；最佳 query 放入 `match_query`，其余查询记录在 `all_match_queries`。

## 8. 双路等权 RRF

CSV 与 FAISS 原分量纲不同，因此融合只看各自名次：

```text
RRF(code) = 1 / (60 + csv_rank(code))
          + 1 / (60 + rag_rank(code))
```

实现规则：

- CSV/FAISS 权重严格为 `1.0/1.0`；
- 按完整 code 对两路 union 去重；
- 只在某一路出现时，该路贡献正常保留，另一项为 0；
- `merge_min_score` 和旧异构原分门槛不参与融合；
- `max_total` 参数为旧调用兼容参数，V4 不执行截断；
- 不读取旧 `ICD_RECALL_POOL_SIZE=36` 作为生产召回池；
- 全部融合候选直接进入粗排判断。

对外 `score` 以两路同时 Rank-1 的理论 RRF 上限归一化到 `[0,1]`，原始 `rrf_score` 继续保留用于审计。

## 9. 分层粗排

### 9.1 参数与触发

- `x <= 15`：不调用粗排，全部候选进入精排；
- `x > 15`：启动分层粗排；
- 单组最多 10 条；
- 最终目标 12 条，允许 10～15 条；
- 每请求最多 6 个组并发调用 LLM。

### 9.2 分组与配额

每轮先按 RRF 分降序，再按 score-round-robin 均匀分组：

```text
k = ceil(x / 10)
```

- 当 `k <= 15`，每组先分配 1 个名额，剩余名额循环分配至合计 12；
- 当 `k > 15`，当前轮每组保留 1 条，再对本轮结果继续分组；
- 最多执行 12 轮，并在输出不再缩小时停止。

典型收敛：

| 初始候选 | 第一轮 | 第二轮 | 最终 |
|---:|---:|---:|---:|
| 16 | 2 组，各留 6 | 无 | 12 |
| 36 | 4 组，各留 3 | 无 | 12 |
| 101 | 11 组，配额合计 12 | 无 | 12 |
| 151 | 16 组，各留 1 | 2 组，各留 6 | 12 |
| 900 | 90 组，各留 1 | 9 组，配额合计 12 | 12 |

### 9.3 LLM 与失败回退

新增 `COARSE_RANK_V3`，输入只有完整 EHR、当前组 `code/name` 和本组 `quota`，输出只有 `code/score`。

- 模型只能选择当前组 code；
- 输出数量必须等于 quota；
- 非法、重复或缺失项由当前组原始 RRF 顺序补齐；
- LLM score 仅用于组内选择并记录为 `coarse_score`；
- 跨组合并仍使用原始 RRF `score`，避免比较不同 LLM 请求中的未校准分数；
- 单组异常回退到该组前 quota 条，不中断其他组。

## 10. 三专家精排

V3 生产路径在 `_fine_rank_config()` 中固定为：

```text
mode = independent_parallel
roles = expert, clinician, outpatient
order = expert, clinician, outpatient
```

三位专家都读取同一份完整 EHR 和同一份粗排候选，不使用 cascade，也不读取其他专家结果。输入候选只投影 `code/name`，不传 BM25、FAISS、RRF 或粗排审计分，降低锚定偏差与 prompt 长度。

角色：

- `EXPERT_RANK_V3`：国家临床版 ICD-10 编码员，强调扩展码和编码规则；
- `CLINICIAN_RANK_V3`：住院/全科临床医生，强调主诊断、合并症和临床证据；
- `OUTPATIENT_RANK_V3`：门诊医生，强调主诉、现病史、就诊目的和诊断确定性。

统一输出：

```json
{
  "items": [
    {"code": "E11.900", "score": 0.95}
  ]
}
```

服务端保证：

- 必须覆盖输入的全部候选 code；
- 过滤池外 code 和重复 code；
- score 必须为有限数值并夹在 `[0,1]`；
- 输出按 score 降序，同分保持输入顺序；
- 首次不完整时允许一次短修复；
- 仍缺失时按输入顺序补至完整集合，补项 score 为 0。

## 11. 仲裁专家

`COORDINATOR_CODES_V3` 输入完整 EHR 及三份完整 code/score 列表，不再重复传一份综合候选池：

```json
{
  "ehr": "完整EHR",
  "expert_rank": [{"code": "E11.900", "score": 0.95}],
  "clinician_rank": [{"code": "E11.900", "score": 0.91}],
  "outpatient_rank": [{"code": "E11.900", "score": 0.88}]
}
```

输出：

```json
{
  "codes": [
    {
      "code": "E11.900",
      "confidence": 0.93,
      "evidence": "EHR明确记录2型糖尿病，三位专家均高分支持"
    }
  ]
}
```

规则：

- 候选池非空时至少 1 条、最多 7 条；
- code 必须同时位于专家结果并集和当前 CSV 有效码表；
- `confidence` 夹在 `[0,1]`；
- 后端从候选池恢复 name，将 `evidence` 映射到既有 final code 的 `reason`；
- LLM 空响应或非法 JSON 时，按专家池现有分数确定性回退，最多 7 条；
- 非 LLM 仲裁策略也使用 V4 的 1～7 数量范围。

## 12. 提示词工程规范

四类 V3 提示词均采用“角色—任务—规则—schema—单个 few-shot—本次输入”的紧凑结构：

| 阶段 | 提示词 | 必要输入 | 严格输出 |
|---|---|---|---|
| 知识增强 | `KNOWLEDGE_CARDS_RETRIEVAL_V3` | 完整 EHR、实体、知识上下文 | entity、semantic_query、keyword_queries |
| 粗排 | `COARSE_RANK_V3` | 完整 EHR、quota、组内 code/name | code、score |
| 三专家 | `*_RANK_V3` | 完整 EHR、全部粗排 code/name | 全部 code、score |
| 仲裁 | `COORDINATOR_CODES_V3` | 完整 EHR、三份 code/score | 1～7 个 code/confidence/evidence |

共同策略：

- 完整 EHR 最多使用 API 允许的 32000 字符；
- 候选使用最小字段投影，EHR 在单个 prompt 中只出现一次；
- 只允许单个 JSON 对象，不接受 JSON 外解释；
- 每种提示词只带一个紧凑示例；
- 模型输出必须经过服务端白名单、数量、唯一性和有限分数校验；
- V3 与历史 V1/V2 并存，便于消融和回归。

## 13. 配置项

新增生产配置：

| 字段 | 默认值 | 作用 |
|---|---:|---|
| `ICD_PIPELINE_PROMPT_VARIANT` | `v3` | 启用本次检索/排序提示词与逻辑 |
| `LLM_STRUCTURED_REPAIR_ATTEMPTS_V4` | `1` | 结构化输出最大修复次数 |
| `KNOWLEDGE_CARD_BATCH_MAX_CHARS_V4` | `60000` | 结构化卡动态分批字符预算 |
| `ICD_BM25_QUERY_TOP_K_V4` | `12` | 每条 BM25 查询过滤后的局部上限 |
| `ICD_BM25_RELATIVE_THRESHOLD_V4` | `0.5` | 查询内 BM25 相对阈值 |
| `ICD_RAG_QUERY_TOP_K_V4` | `5` | 每条 semantic query 的 FAISS Top-K |
| `ICD_DUAL_BM25_WEIGHT_V4` | `1.0` | RRF 的 CSV 权重 |
| `ICD_DUAL_RAG_WEIGHT_V4` | `1.0` | RRF 的 FAISS 权重 |
| `COARSE_RANK_THRESHOLD_V4` | `15` | 粗排触发阈值 |
| `COARSE_RANK_TARGET_TOTAL_V4` | `12` | 粗排目标输出 |
| `COARSE_RANK_MIN_OUTPUT_V4` | `10` | 粗排期望下界 |
| `COARSE_RANK_MAX_OUTPUT_V4` | `15` | 粗排上界 |
| `COARSE_RANK_GROUP_SIZE_V4` | `10` | 单组最大候选数 |
| `COARSE_RANK_PARALLEL_WORKERS_V4` | `6` | 单请求粗排 LLM 并发上限 |
| `COORDINATOR_OUTPUT_MIN_V4` | `1` | 非空候选的最小最终码数 |
| `COORDINATOR_OUTPUT_MAX_V4` | `7` | 最大最终码数 |

沿用配置：

- `ICD_DUAL_RRF_K=60`；
- `ICD_RAG_MIN_SIMILARITY=0.30`；
- `EHR_MAX_CHARS=32000`；
- `COARSE_RANK_ENABLED=true`。

V4 生产路径不再把以下旧字段解释为上限或权重：

- `ICD_CSV_QUERY_LIMIT`；
- `ICD_RAG_MAX_WEIGHTED_QUERIES`；
- `ICD_RECALL_POOL_SIZE`；
- raw、dis/sym、关键词来源的旧 BM25 权重；
- `ICD_MERGE_MIN_SCORE`。

旧字段和兼容函数暂时保留，以免破坏历史消融测试和内部调用。

## 14. 前端展示建议

本轮按修改边界不改 `frontend/**`，现有 `card` SSE 继续发送 `{entity, markdown}`。未来建议将知识卡展示升级为三层：

1. **实体标题**：标准化实体名；
2. **语义检索描述**：单段展示 `semantic_query`，作为主要内容；
3. **关键词 chips**：逐个展示 `keyword_queries`，支持换行和复制。

可选调试抽屉再展示：

- 每个关键词命中的 ICD code、BM25 raw/relative 分；
- semantic query 的 FAISS code、余弦相似度；
- 两路 rank 和 RRF contribution；
- 粗排轮次、专家 score 和最终仲裁证据。

主页面不建议直接显示检索分数，避免把技术相似度误解为临床置信度。调试信息应明确区分：BM25 相对分、FAISS 余弦分、RRF 分、专家临床支持分和仲裁 confidence。

## 15. 文件级变更

### 生产代码

- `backend/app/core/config.py`
  - 新增 V4 检索、粗排、修复和仲裁配置及交叉校验。
- `backend/app/core/prompts.py`
  - 新增结构化卡、粗排、三专家和仲裁 V3 提示词；未修改锁定的 NER/标准化/知识卡 V1 提示词。
- `backend/app/services/icd_catalog.py`
  - BM25 查询内相对阈值、每查询 Top-12、同 code 最大分去重及审计字段。
- `backend/app/services/icd_rag_engine.py`
  - semantic query 批量编码、每查询 Top-5、同 code 最大余弦去重。
- `backend/app/services/icd_retrieval.py`
  - V4 查询构造、无数量上限、等权无池上限 RRF、分层粗排规划与检索编排。
- `backend/app/services/pipeline_llm.py`
  - 结构化卡批处理、确定性 Markdown、粗排多轮执行、三专家全量评分和 1～7 仲裁。
- `backend/app/agents/nodes.py`
  - V3 三专家固定独立并行并使用同一候选池；固定输出 key 不变。

### 测试

- 新增 `backend/tests/test_icd_retrieval_v4.py`；
- 新增 `backend/tests/test_pipeline_prompts_v4.py`；
- 更新 BM25 配置、实体查询、RRF、FAISS 和消融测试，使其与 V4 契约一致。

未修改固定编排、API、SSE 和前端文件。

## 16. 测试结果

已完成并通过：

```text
V4 检索/提示词 + 兼容与消融专项：57 passed
V4 提示词/结构化卡 + 配置边界：34 passed
```

覆盖要点：

- normalized/keyword/EHR 查询源、raw 排除和无查询数量上限；
- BM25 相对阈值 0.5、每查询 Top-12、跨查询 max 去重；
- FAISS 无 query count 上限、每查询 Top-5、批量向量化和 max 去重；
- 等权 RRF 与无全局候选池截断；
- x=16/36/101/151/900 的粗排分组和收敛；
- 粗排并发不超过 6；
- 结构化卡完整 EHR、严格字段和确定性 Markdown；
- 三专家接收同一完整候选集并输出全部 score；
- 仲裁读取三份完整 score，输出 1～7 条；
- 固定 candidate shape、retrieve 输出及历史消融模式兼容。

全量测试记录：排除需要运行中 `localhost:8000` 的手工联调脚本后，当前环境为 `197 passed, 4 failed`。4 项失败均发生在 Python 3.8 环境缺少已列入 `requirements.txt` 的 `eval-type-backport`，触发 FastAPI 对 `dict[str, Any]` 注解解析失败；不是本次检索、排序或仲裁断言失败。按用户要求，本阶段不继续处理全量测试环境。

## 17. 运行期风险与后续工作

1. **阈值尚未 gold 标定**：`0.5` 是已确认的查询内启发式阈值。取得新数据后应按完整扩展码 sweep 阈值和 Top-K，并验证 `Recall@36 >= 98%`；
2. **不设全局召回池会增加成本**：检索结果全部进入粗排规划；分层算法和 6 并发限制控制 LLM 压力，但需要在线记录候选规模和轮次；
3. **完整 EHR 增加 token 成本**：四类 LLM 均允许最多 32000 字符，结构化卡已按字符预算拆批，其他阶段依靠候选最小字段投影控制长度；
4. **FAISS 外部依赖**：索引、metadata 和 embedding 模型必须可用；既有 `fallback_csv` 策略保持不变；
5. **分数语义必须区分**：BM25 relative、cosine、RRF、专家 score 和仲裁 confidence 不可互相当作概率；
6. **未来前端**：优先实现 semantic 描述 + keyword chips，检索 trace 放入调试抽屉；
7. **最终环境验收**：安装完整 requirements 或使用项目目标 Python 3.11 后，再运行排除手工 HTTP 脚本的全套 pytest；需要端到端 SSE 验收时，先启动后端服务再单独运行该联调脚本。

## 18. V4.1：排序全阶段疾病描述契约

### 18.1 统一契约

粗排、三专家精排和仲裁三个 LLM 阶段的输入与输出均显式携带完整 ICD code 及其规范疾病描述 name：

```json
{
  "code": "Z41.100x007",
  "name": "眉凹陷整形"
}
```

各阶段 schema：

| 阶段 | 输入候选/排名 | LLM 输出 | 服务端输出 |
|---|---|---|---|
| 粗排 | `code/name` | `code/name/score` | `code/name/score` |
| 三专家 | `code/name` | `code/name/score` | `code/name/score` |
| 仲裁 | 三份 `code/name/score` | `code/name/confidence/evidence` | `code/name/confidence/reason` |

### 18.2 规范名称安全边界

LLM 必须回显 name，以便提示词和中间结构始终可读，但模型输出的 name 不作为可信数据：

1. 粗排按 code 从当前组候选恢复规范 name；
2. 三专家按 code 从共同候选池恢复规范 name；
3. 仲裁按 code 从三专家候选并集恢复规范 name；
4. 即使模型改写、串码或虚构 name，下游收到的仍是该 code 原始候选中的规范描述；
5. 固定 `rank` 和 `final` SSE shape 不变，`evidence` 继续映射为 `reason`。

### 18.3 提示词变化

- `COARSE_RANK_V3` 输出改为 `code/name/score`；
- 三个 `*_RANK_V3` 输出均改为完整的 `code/name/score` 列表；
- `COORDINATOR_CODES_V3` 的三份输入排名均含 `code/name/score`，输出改为 `code/name/confidence/evidence`；
- 所有提示词明确要求 name 原样复制对应 code 的规范疾病描述，不得改写或错配；
- few-shot 同步展示 code/name 组合，其中粗排使用 `Z41.100x007, 眉凹陷整形` 示例。

### 18.4 V4.1 测试结果

```text
疾病描述契约专项：8 passed
粗排、提示词、三专家、仲裁及消融关联回归：72 passed
```

专项测试覆盖：三个阶段输入和输出的 name 字段、错误 LLM name 的规范覆盖、仲裁三份排名中的 name、fallback name 以及固定评分结构兼容。
