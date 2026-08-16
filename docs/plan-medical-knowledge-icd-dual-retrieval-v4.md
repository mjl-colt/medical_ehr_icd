# 医学知识增强与 ICD 双路召回优化执行计划 V4

## 1. 本版需求结论

本版只制定计划，不修改业务代码。目标是在保持现有 API、SSE 和下游精排接口不变的前提下，完成以下调整：

1. 知识增强只生成 `semantic_query` 和 `keyword_queries`；
2. CSV BM25 查询源只保留：`normalized`、`keyword_queries`、`ehr_text`；
3. 不再使用 raw 实体作为 BM25 查询；
4. CSV 和 FAISS 均取消“查询条数上限”；
5. BM25 每条查询应用 `0.5` 的查询内归一化相似度阈值，并在过滤后最多保留 Top-12；
6. FAISS 每条语义查询取 Top-5，继续使用余弦相似度阈值；
7. 两个支线内部均按完整 ICD code 去重，同 code 只保留最高相似度命中；
8. 两路结果按等权 RRF 融合，不使用 `avoid_terms`，不设置全局召回池上限；
9. 融合后的全部候选进入分层粗排，目标输出约 12 条，允许范围 10～15 条；
10. 同步优化结构化检索卡、粗排、三个独立专家和仲裁专家的提示词、JSON schema、few-shot、服务端校验及长度预算；
11. 三个专家分别对全部 10～15 条候选评分并完整排序，仲裁结果在候选非空时输出 1～7 条。

正确命中仍按完整扩展码判断，例如必须命中 `E11.900`，不能只命中 `E11`。

## 2. 不变的外部接口和修改边界

- `retrieve_step(state) -> {"candidates": [...]}` 不变；
- `candidate`、`card`、`rank`、`token`、`final` SSE 类型和数据格式不变；
- candidate 至少保留 `code/name/score`；
- 不修改 `backend/app/agents/runner.py`、`backend/app/api/chat.py`、`frontend/**`、`ner_rr/**`；
- 不修改锁定的 `KNOWLEDGE_CARDS_BATCH_V1`，新增检索专用提示词；
- 不修改标准化函数；BM25 只消费 `keep=true` 后进入 `state.normalized` 的标准化实体；
- 不新增必须由 runner 维护的状态字段，复用当前已有知识卡结构化结果和兼容 Markdown。

## 3. 优化后的输入输出规范

### 3.1 知识增强输出

每个标准化实体只允许生成：

```json
{
  "entity": "2型糖尿病",
  "semantic_query": "患者存在2型糖尿病，当前病历未提供明确并发症证据",
  "keyword_queries": [
    "2型糖尿病",
    "2型糖尿病不伴并发症"
  ]
}
```

约束：

- `entity` 必须来自输入的标准化实体，不得新增诊断；
- `semantic_query` 用于 FAISS 语义检索；
- `keyword_queries` 用于 CSV 疾病名称 BM25 检索；
- 不再生成和使用 `modifier_queries`、`avoid_terms`；
- `semantic_query` 为空时回退为实体名；
- `keyword_queries` 为空时回退为 `[entity]`；
- 每个实体生成 1～5 条 `keyword_queries`，每条不超过 30 个中文字符；这是知识增强输出 schema 的质量约束，不是检索阶段的全局 query count 上限；
- `semantic_query` 每实体严格 1 条，不超过 120 个中文字符；
- 完全相同的关键词文本在进入检索前去重。

### 3.2 前端兼容展示

本轮不能修改前端，因此后端继续发送现有 `{entity, markdown}` 卡片。Markdown 必须只由 `semantic_query` 和 `keyword_queries` 确定性生成：

```markdown
## 2型糖尿病

**语义召回描述**

患者存在2型糖尿病，当前病历未提供明确并发症证据。

**关键词召回词**

`2型糖尿病` `2型糖尿病不伴并发症`
```

未来前端适合采用：实体标题 + 一段语义描述 + 可换行关键词 chips。内部 BM25/FAISS 分数不放在主展示区，可在调试详情中按需展示。

### 3.3 CSV BM25 查询集合

每条 EHR 的查询集合定义为：

```text
Q_csv = unique(
    所有 keep=true 的 normalized 实体
  + 所有知识增强 keyword_queries
  + ehr_text 这一条全文查询
)
```

规则：

- 不加入 raw 实体；
- 不限制 normalized 实体数量；
- 不限制 keyword query 数量；
- EHR 作为一条独立查询，使用 API 已校验后的完整 EHR，不在检索层再次按 1200/1600 字截断；
- 查询文本通过 NFKC、大小写和空白归一化后去重；
- 相同文本若同时来自 normalized 和 keyword，实际只检索一次，但记录全部来源；
- normalized、keyword 和 EHR 三类查询在 CSV 支线内等权；dis/sym 类型权重不参与阈值、去重或源内排序；
- 不再使用 `ICD_CSV_QUERY_LIMIT=18` 参与生产检索；该字段可暂时保留为兼容字段，但必须标记 deprecated 且不得读取。

### 3.4 FAISS 查询集合

```text
Q_faiss = unique(所有知识增强 semantic_query)
```

规则：

- 每个 `keep=true` 标准化实体最多产生自身的一条 semantic query；
- 不设置全局 query count 上限；
- 不再读取 `ICD_RAG_MAX_WEIGHTED_QUERIES=22`；该字段保留兼容但标记 deprecated；
- 相同 semantic query 文本只向量化一次，并记录其关联的全部实体。

## 4. CSV BM25 支线算法

### 4.1 疾病名称索引

BM25 文档仍只索引 CSV 的“疾病名称”列，不把 ICD code、章节或空同义词列加入文档。

查询和文档继续使用一致的 tokenizer：

1. Unicode NFKC；
2. 小写化和空白归一；
3. jieba 精确模式；
4. 中文 2-gram/3-gram；
5. 完整疾病短语 token；
6. ASCII/数字整体 token。

### 4.2 每条查询的分数和阈值

BM25 原始分没有固定上限，不能把不同查询的 raw BM25 分直接用 `0.5` 比较。V4 将 `0.5` 明确定义为“查询内归一化相似度阈值”：

```text
raw(q,c) = BM25 查询 q 与疾病名称 c 的原始分
top1(q) = 当前查询最高的正 BM25 分
similarity(q,c) = raw(q,c) / top1(q)
```

过滤规则：

```text
保留条件：raw(q,c) > 0 且 similarity(q,c) >= 0.5
```

这样每条查询的第一名为 1.0，分数低于该查询第一名一半的候选被过滤。精确疾病名称命中仍保留同名的全部完整扩展码。

初始配置：

```text
ICD_BM25_MIN_RELATIVE_SCORE=0.5
ICD_BM25_MIN_SCORE=0.0
```

绝对阈值继续为 0，后续有 gold 数据后再单独标定。候选审计字段同时保留 `bm25_raw_score` 和 `bm25_similarity`。

### 4.3 每查询 Top-K

本次取消的是“输入查询数量上限”和“全局召回池上限”，但保留单条查询的安全 Top-K。用户已确认 normalized、keyword 和完整 EHR 三类查询统一使用：

```text
每条查询：先应用 similarity >= 0.5，再最多保留 Top-12
```

Top-12 是单条查询的局部输出上限，不限制查询条数，也不是全局候选池上限。这样可显著抑制长 EHR 查询的宽泛噪声；后续用带完整扩展码 gold 的数据验证 Recall@36 是否仍达到 98%。

### 4.4 支线内部同 code 去重

不同查询可能召回相同的完整 ICD code。CSV 支线不再累加多个查询的分数，改为最大值聚合：

```text
CSVScore(code) = max(similarity(query, code))
```

这里不再乘 `dis/sym`、normalized、keyword 或 EHR 来源权重，确保“最高文本相似度”就是唯一的源内去重标准。

同 code 的处理：

- 主记录保留 `bm25_similarity` 最高的命中；
- 若相似度相同，依次按“精确名称命中优先、raw BM25 更高、code 字典序”稳定决胜；
- `match_query` 指向最佳查询；
- `all_match_queries`、`all_match_sources` 记录其余命中路径，仅供审计；
- 不因同一个 code 被多条关键词重复命中而提高其最终 CSV 分数。

CSV 支线输出所有去重后的候选，不做 36 条或其他全局截断。

## 5. FAISS 语义召回支线

### 5.1 单查询召回

每条 `semantic_query`：

```text
semantic_query
→ GTE multilingual embedding
→ L2 normalize
→ FAISS IndexFlatIP
→ Top-5
→ cosine similarity 阈值过滤
```

配置调整：

```text
ICD_RAG_TOP_K=5
ICD_RAG_MIN_SIMILARITY=0.30   # 本轮保持当前值
```

Top-5 是每条 semantic query 的局部上限，不是 FAISS 查询数量或全局候选池上限。

### 5.2 支线内部同 code 去重

同一个完整 ICD code 被多条 semantic query 命中时：

```text
RAGScore(code) = max(cosine_similarity(query, code))
```

规则：

- 保留余弦相似度最高的命中记录；
- 不对多条 semantic query 的相似度求和；
- 最佳 query 写入 `match_query`；
- 其他查询写入 `all_match_queries` 和命中次数；
- FAISS 支线完成 code 去重后不做全局截断。

## 6. 双路等权 RRF 合并

### 6.1 合并前提

输入 RRF 前，两路已经分别按完整 code 去重并排序：

- CSV 按 `CSVScore` 降序；
- FAISS 按 `RAGScore` 降序。

RRF 只使用支线内 rank，不直接比较 BM25 相对分和 FAISS 余弦分。

### 6.2 等权公式

```text
RRF(code)
  = 1.0 / (60 + csv_rank(code))
  + 1.0 / (60 + rag_rank(code))
```

若某一路没有该 code，则该路贡献为 0。配置为：

```text
ICD_DUAL_BM25_WEIGHT=1.0
ICD_DUAL_RAG_WEIGHT=1.0
ICD_DUAL_RRF_K=60
```

合并要求：

- union 两路全部 code；
- 相同 code 只输出一条；
- 同时命中两路时累加两路 RRF contribution；
- 保留 `csv_rank/rag_rank/csv_score/rag_score/rrf_contribution`；
- `avoid_terms` 完全不生成、不标记、不参与过滤或排序；
- `merge_min_score` 不参与 RRF；
- 不读取 `ICD_RECALL_POOL_SIZE=36`；
- RRF 结果不设置 `max_total`，全部送入粗排。
- `nodes.retrieve_step(..., max_total=12)` 中的 `12` 只作为粗排目标 `Y`，不得再被解释为召回阶段或 RRF 阶段的硬上限。

## 7. 无全局召回池后的粗排算法

### 7.1 参数

```text
触发阈值 T = 15
目标输出 Y = 12
允许范围 [L,U] = [10,15]
单组最大输入 G = 10
每请求最大并发 LLM 组数 = 6
```

若融合候选 `x <= 15`，不调用粗排，全部进入精排；若 `x > 15`，执行分层粗排。若总召回本身少于 10 条，三个专家排序全部现有候选，不为满足数量范围补造候选。

### 7.2 平衡分组

每轮候选数为 `n`：

```text
k = ceil(n / G)
```

候选先按 RRF 降序，然后按 score-round-robin 分入 `k` 组：

- 每个 code 只进入一个组；
- 每组大小差不超过 1；
- 高排名候选均匀分布，避免强候选集中在同一组互相淘汰。

### 7.3 每组保留数量

当 `k <= 15`：

```text
round_target = min(15, max(12, k))
```

每组先分配 1 个名额，剩余名额按组容量和 largest-remainder 方式分配，所有组配额总和约为 12，且处于 10～15。

当 `k > 15`：

- 当前轮每组保留 1 条，结果为 `k` 条；
- 将结果再次平衡分组；
- 重复直到某轮 `k <= 15`；
- 最后一轮按目标 12 分配配额。

示例：

| 输入 x | 第一轮 | 后续 | 最终目标 |
|---:|---|---|---:|
| 16 | 2组，各留6 | 无 | 12 |
| 36 | 4组，各留3 | 无 | 12 |
| 101 | 11组，1组留2、10组留1 | 无 | 12 |
| 151 | 16组，各留1 | 16条再分2组，各留6 | 12 |
| 900 | 90组，各留1 | 90条再分9组，配额合计12 | 12 |

### 7.4 粗排可靠性

- LLM 只能返回当前组内 code；
- 每组输出不足时按原 RRF 排序补齐；
- JSON 无效、网络失败或出现非法 code 时，该组回退原始 Top-m；
- 每轮再次按完整 code 去重；
- semaphore 限制最多 6 个组同时请求 LLM；
- 记录每轮输入数、组数、配额、输出数、失败组数和耗时；
- 最终输出 10～15 条，目标约 12 条，再进入现有三视角精排和 coordinator。

## 8. 优化后的全链路流程图

```mermaid
flowchart TD
    A["自由文本 EHR"] --> NER["NER 抽取 dis/sym"]
    NER --> STD["术语标准化"]
    STD --> KEEP["仅保留 keep=true 的 normalized"]

    KEEP --> KBR["医学知识库增强"]
    A --> KBR
    KBR --> LLM["批量 LLM 生成结构化检索卡"]
    LLM --> SQ["semantic_query：数量不截断"]
    LLM --> KQ["keyword_queries：数量不截断"]
    SQ --> CARD["确定性渲染兼容 Markdown"]
    KQ --> CARD
    CARD --> UI["现有 card SSE / 未来语义描述+关键词 chips"]

    KEEP --> CQ1["normalized 查询"]
    KQ --> CQ2["知识增强关键词查询"]
    A --> CQ3["完整 EHR 查询"]
    CQ1 --> QD["查询文本去重：不设数量上限"]
    CQ2 --> QD
    CQ3 --> QD

    QD --> BM["CSV 疾病名称 BM25"]
    BM --> BF["每查询 relative score >= 0.5，再取 Top-12"]
    BF --> BD["CSV 同 code 取最高文本相似度；无全局截断"]

    SQ --> SD["semantic query 文本去重：不设数量上限"]
    SD --> EMB["GTE 向量化"]
    EMB --> FA["FAISS 每查询 Top-5，cosine >= 0.30"]
    FA --> FD["FAISS 同 code 取最高余弦相似度；无全局截断"]

    BD --> RRF["等权 RRF：BM25=1，FAISS=1，k=60"]
    FD --> RRF
    RRF --> UNION["按完整 ICD code 合并；无 avoid_terms；无召回池上限"]
    UNION --> CHECK{"候选数 x > 15?"}
    CHECK -- "否" --> FINE["全部现有候选：通常10～15条"]
    CHECK -- "是" --> GROUP["平衡分组 + 按组配额 LLM 粗排"]
    GROUP --> ROUND{"当前轮结果 > 15?"}
    ROUND -- "是" --> GROUP
    ROUND -- "否，约12条" --> FINE
    FINE --> EXP["ICD编码员：全量评分排序"]
    FINE --> CLI["住院/全科医生：全量评分排序"]
    FINE --> OUT["门诊医生：全量评分排序"]
    EXP --> COORD["仲裁专家读取三份排序和score"]
    CLI --> COORD
    OUT --> COORD
    A --> EXP
    A --> CLI
    A --> OUT
    A --> COORD
    COORD --> FINAL["候选非空时输出1～7条完整ICD扩展码"]
```

## 9. 四类 LLM 提示词设计

### 9.1 统一提示词骨架

四类提示词均采用紧凑的五段式结构：

```text
角色
任务
判定规则
严格 JSON schema
一个紧凑 few-shot + 本次输入 JSON
```

统一约束：

- EHR 作为 JSON 字符串中的数据传入，最多使用 API 已接受的完整 32000 字符，不再截取前 3000/4000/5000 字符；
- 候选只投影为提示词真正需要的字段，禁止重复携带 BM25、FAISS、RRF 审计信息；
- 每类提示词只保留 1 个紧凑 few-shot，不堆叠多个长示例；
- 只接受单个 JSON 对象，不接受 Markdown 代码围栏和 JSON 外说明；
- code 必须来自该步骤输入白名单，服务端不信任模型自行输出的 name；
- score/confidence 必须是有限数值并夹在 `[0,1]`；
- code 去重、数量校验、排序校验均由服务端再次执行；
- 首次输出不合规时允许 1 次短修复调用；第二次仍失败则执行确定性回退；
- 新增 V3 提示词常量，不修改锁定的 `KNOWLEDGE_CARDS_BATCH_V1` 和既有 V1/V2，便于回归及消融。

### 9.2 结构化检索卡提示词

角色：医学知识增强与 ICD 检索查询构造专家。

输入严格为：

```json
{
  "ehr": "完整EHR，最多32000字符",
  "entities": ["标准化实体1", "标准化实体2"],
  "retrieved_context": {
    "标准化实体1": "医学知识库上下文"
  }
}
```

输出严格为：

```json
{
  "cards": [
    {
      "entity": "2型糖尿病",
      "semantic_query": "患者存在2型糖尿病，病历支持当前疾病语义",
      "keyword_queries": ["2型糖尿病", "成人型糖尿病"]
    }
  ]
}
```

硬约束：

- 每个输入实体恰好输出一次，顺序与输入一致；
- 不新增、删除或改写 `entity`；
- `semantic_query` 恰好 1 条、最多 120 个中文字符；
- `keyword_queries` 每实体 1～5 条、每条最多 30 个中文字符；
- 不输出 ICD code，不虚构 EHR 中没有的部位、病因、急慢性、并发症或严重程度；
- 医学知识库内容只能辅助术语表达，不能覆盖 EHR 事实；
- 不输出 `markdown/modifier_queries/avoid_terms`；
- few-shot 同时展示“明确疾病”和“只有症状、不得补诊断”的正确行为。

提示词长度控制：

- 完整 EHR 在单次请求中只出现一次；
- 每实体检索上下文沿用知识 RAG 的单实体上限；
- 按总字符预算动态打包实体，多实体过多时拆成多个批次，但不丢实体；
- 每批都看到同一完整 EHR，只携带本批实体及其上下文；
- parser 按原实体顺序合并多批结果，并为缺失项提供实体名回退。

### 9.3 分组粗排提示词

角色：ICD-10 候选初审员，只负责当前分组内的筛选和排序。

输入严格为：

```json
{
  "ehr": "完整EHR",
  "quota": 3,
  "candidates": [
    {"code": "E11.900", "name": "2型糖尿病"}
  ]
}
```

输出严格为：

```json
{
  "items": [
    {"code": "E11.900", "score": 0.95}
  ]
}
```

硬约束：

- 只能输出当前组已有 code；
- 必须输出恰好 `quota` 个不同 code，并按 score 降序；
- score 只表达 EHR 对该候选的临床支持度，不表达 BM25/FAISS 相似度；
- 明确诊断优先，证据不足的细分码、并发症码和弱相关症状码降分；
- 不输出 name、reason 或解释文字，后端从候选池恢复 name；
- one-shot 示例展示一条明确疾病和一条弱相关候选，保持示例短小。

服务端校验：非法/重复 code 删除，score clamp，缺额按组内原 RRF 顺序补齐；跨组不直接比较 LLM score，粗排 score 只用于组内选择和审计。

### 9.4 三个独立专家精排提示词

三个专家保留当前角色，不改为新的鉴别诊断角色：

1. **国家临床版 ICD-10 编码员**：关注完整扩展码、编码特异性、症状码与明确疾病码的替代关系、明确证据和过度细分；
2. **住院/全科临床医生**：关注主要诊断、合并症、急慢性、部位、病因、并发症、检查和治疗证据；
3. **门诊医生**：关注主诉—现病史—门诊诊断链条、就诊目的、首诊/复诊、待查与不确定性。

三个专家固定独立读取同一份输入，不使用 cascade：

```json
{
  "ehr": "完整EHR，最多32000字符",
  "candidates": [
    {"code": "E11.900", "name": "2型糖尿病"}
  ]
}
```

候选数为粗排后的全部 10～15 条；若召回本身不足 10 条，则输入全部现有候选。不得为凑数新增 code。不向专家传递 RRF 分数、粗排 LLM 分数或其他专家意见，避免锚定偏差。

三个专家使用相同输出 schema：

```json
{
  "items": [
    {"code": "E11.900", "score": 0.95},
    {"code": "R73.900", "score": 0.20}
  ]
}
```

硬约束：

- 必须输出输入候选的完整集合，不能少选或新增；
- 每个 code 恰好出现一次；
- 只输出 code 和 score，name 由后端恢复；
- score 降序排列，允许相同 score，但同分时保持输入顺序；
- 三个提示词共享同一评分锚点：`0.90～1.00` 明确直接证据，`0.70～0.89` 强支持，`0.40～0.69` 有可能但证据不完整，`0.10～0.39` 弱相关，`0～0.09` 与 EHR 冲突或无支持；
- 每个角色各放 1 个紧凑 few-shot，示例体现该角色的排序差异，但保持相同 JSON schema；
- 不输出 reason，避免 10～15 条候选产生冗长文本；仲裁专家直接结合 EHR、rank 和 score 做判断。

服务端校验：过滤池外 code、去重、score clamp、按分数排序；首次缺项时短修复一次，仍缺失则把缺失 code 按粗排顺序追加到末尾并设为 `score=0.0`，保证每个专家结果始终覆盖全部候选。

### 9.5 仲裁专家提示词

角色：病案室编码协调员，综合三个独立视角形成最终可能疾病 ICD 编码集合。

输入严格为：

```json
{
  "ehr": "完整EHR，最多32000字符",
  "expert_rank": [{"code": "E11.900", "score": 0.95}],
  "clinician_rank": [{"code": "E11.900", "score": 0.91}],
  "outpatient_rank": [{"code": "E11.900", "score": 0.88}]
}
```

不再重复传递综合候选池；候选白名单可由三份专家结果并集在服务端构建。仲裁专家必须看到每个专家对每个 code 的 score。

输出严格为：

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

硬约束：

- 候选池非空时输出至少 1 条、最多 7 条；
- 只能从三个专家结果并集选择完整 code，不得新增、修改或补全；
- 按 confidence 降序，不得重复；
- `confidence` 综合 EHR 证据、三专家 score 与排名一致性，但 EHR 证据优先于简单投票；
- `evidence` 最多 60 个中文字符，紧贴 EHR，不输出长篇解释；
- `name` 由后端码表恢复，`evidence` 映射为现有 final code 的 `reason`，保持 SSE 数据格式；
- one-shot 示例展示专家意见一致和意见分歧时的仲裁方式；
- 不再要求输出 2～5 条，不为了凑数保留低证据编码。

服务端校验：白名单过滤、完整码表成员校验、去重、confidence clamp、1～7 数量校验；首次不合规短修复一次，仍失败时按三专家平均 score、平均 rank 和一致支持数进行确定性融合，至少取 Top-1、最多取 Top-7。

## 10. 文件级实施计划

### 阶段 A：知识增强 schema 和兼容展示

- `backend/app/core/prompts.py`
  - 新增检索专用 V3 提示词；
  - 只输出 `entity/semantic_query/keyword_queries`；
  - 不修改锁定提示词。
- `backend/app/services/pipeline_llm.py`
  - 仅调整 `knowledge_cards_batch_structured` 及其辅助解析，不修改锁定的 `knowledge_cards_batch`；
  - 新增结构化解析、严格校验、一次修复和确定性回退；
  - 删除 modifier/avoid 的业务输出；
  - 每实体校验 1～5 条 keyword query；
  - 完整 EHR 只在每批出现一次，按总字符预算动态分批但不丢实体；
  - 从 semantic/keyword 确定性渲染 Markdown。
- `backend/app/agents/nodes.py`
  - 只做必要的内部类型兼容，不改变固定步骤返回 key。

### 阶段 B：CSV 无查询数量上限、阈值和 max 去重

- `backend/app/core/config.py`
  - 将 BM25 相对阈值默认值调整为 0.5；
  - `icd_csv_query_limit` 标记为 deprecated，不再读取；
  - raw、dis/sym、card keyword 查询权重标记为 deprecated，不再参与源内分数；
  - normalized、keyword、EHR 三类单查询 Top-K 统一设为12。
- `backend/app/services/icd_retrieval.py`
  - 查询源改为 normalized + keyword + EHR；
  - 移除 raw 和 query count 截断；
  - 查询文本去重并保存来源；
  - 删除 avoid-term 路径。
- `backend/app/services/icd_catalog.py`
  - 每查询先做 relative >= 0.5；
  - 同 code 聚合由 RRF/累加改为最大相似度；
  - 不再应用全局 max_total；
  - 补齐原始分、相对分和 provenance。

### 阶段 C：FAISS 无查询数量上限和 Top-5

- `backend/app/core/config.py`
  - `icd_rag_top_k=5`；
  - `icd_rag_max_weighted_queries` 标记 deprecated，不再读取。
- `backend/app/services/icd_retrieval.py`
  - semantic query 去重但不截断数量。
- `backend/app/services/icd_rag_engine.py`
  - 同 code 固化为最高 raw cosine；
  - 不应用全局 max_total；
  - 保存最佳 query 和全部命中来源。

### 阶段 D：等权无上限 RRF 和分层粗排

- `backend/app/core/config.py`
  - 双路权重设为 1/1；
  - 粗排阈值15、目标12、范围10～15、组最大10、并发6；
  - recall pool 字段标记 deprecated。
- `backend/app/services/icd_retrieval.py`
  - RRF 接收两路全部去重结果并输出 union；
  - 移除 recall cap；
  - 新增平衡分组、配额计划和多轮收敛函数。
- `backend/app/services/pipeline_llm.py`
  - 粗排支持每组独立 quota、多轮执行和 semaphore；
  - 使用 V3 粗排提示词和严格 JSON validator；
  - 每组只传完整 EHR、quota 和最小化 code/name；
  - 失败时确定性补齐。

### 阶段 E：三个专家与仲裁提示词

- `backend/app/core/prompts.py`
  - 新增 `EXPERT_RANK_V3`、`CLINICIAN_RANK_V3`、`OUTPATIENT_RANK_V3`、`COORDINATOR_CODES_V3`；
  - 每个提示词只含角色规则、统一评分锚点、严格 schema 和一个紧凑 few-shot；
  - 不修改旧 V1/V2，便于回归。
- `backend/app/services/pipeline_llm.py`
  - 三专家输入完整 EHR + 全部粗排 code/name，输出全部 code/score；
  - 移除 V3 路径上的 EHR 4000/5000 字符截断和通用长 suffix；
  - 新增完整集合、唯一 code、score、降序和一次修复校验；
  - 仲裁输入只包含完整 EHR 和三份 code/score 排名；
  - 仲裁输出限制为候选非空时1～7条，并恢复 name、映射 evidence→reason；
  - 确定性回退改为至少Top-1、最多Top-7。
- `backend/app/agents/nodes.py`
  - 三专家始终读取同一个 `state.candidates`；
  - 生产路径固定独立并行，cascade 不再改变专家输入；
  - 固定步骤输出 key 和 SSE 不变。
- `backend/app/core/config.py`
  - 增加/启用 V3 提示词选择；
  - `final_code_min=1`、`final_code_max=7`，同步调整字段校验范围；
  - 新增结构化卡批次字符预算、提示词修复次数等必要配置。

## 11. TDD 与验收计划

### 11.1 红灯测试

1. 知识卡只输出 semantic/keyword，Markdown 只能由二者生成；
2. raw 实体不会进入 BM25；
3. normalized、keyword、EHR 全部进入 BM25；
4. 超过18条查询仍全部传给 BM25；
5. 完全相同查询文本只执行一次并合并来源；
6. 每条 BM25 查询只保留 relative >= 0.5 且最多 Top-12；
7. CSV 同 code 多查询命中只保留最高 similarity；
8. normalized/keyword/EHR 及 dis/sym 类型不会改变同一 similarity 的数值；
9. FAISS 超过22条 semantic query 仍全部执行；
10. FAISS 每查询 Top-5，同 code 只保留最高 cosine；
11. 双路 RRF 权重1/1、按完整 code 去重、结果不截断；
12. avoid terms 对候选无任何影响；
13. x=16/36/101/151/900 时粗排最终为10～15，目标约12；
14. 单组异常、空 JSON、非法 code 均按配额回退；
15. 结构化卡每实体恰好一项、semantic一条、keyword 1～5条，非法输出可修复或回退；
16. 粗排提示词只能返回组内 code、恰好 quota 条、score 合法且降序；
17. 三专家分别收到完整 EHR 和同一份全部候选，输出完整 code 集合及 score；
18. 三专家角色规则、统一评分锚点和 few-shot 均进入最终 prompt；
19. 仲裁专家能看到三份完整 score，候选非空时输出1～7条且无池外 code；
20. 32000字符 EHR 不再被精排/仲裁静默截断，提示词输入字段无重复候选池；
21. JSON 外文字、重复 code、缺项、非法 score、超出7条均被 validator 拦截并触发修复/回退；
22. retrieve 输出 key、candidate shape、SSE、三个 rank stage 和 final shape 全部兼容。

### 11.2 性能与回归

- 记录查询数量、每查询过滤前后命中数、两路去重前后候选数；
- 记录 RRF union 候选数和粗排每轮数量；
- 对大查询量验证不会一次性启动无上限 LLM task；
- BM25 在线程执行，避免阻塞事件循环；
- FAISS semantic query 尽量批量编码，再逐行 Top-5 检索；
- 统计四类提示词的输入字符数、输出字符数、JSON 首次通过率、修复率和回退率；
- 用1个、5个和大量实体验证结构化卡按字符预算分批且顺序稳定；
- 用32000字符 EHR 验证粗排、三专家、仲裁均收到完整输入且单次 prompt 未重复 EHR；
- 运行检索专项测试、后端集成测试和 `git diff --check`；
- 开发完成后新增 `docs/devlog-medical-knowledge-icd-dual-retrieval-v4.md`。

### 11.3 验收标准

- 查询数量超过18/22时不再被静默截断；
- BM25 只消费 normalized、keyword 和 EHR；
- BM25 每查询阈值严格为查询内 relative 0.5，过滤后最多Top-12；
- CSV/FAISS 内部重复 code 均保留最高本路相似度；
- FAISS Top-K 严格为5；
- 两路 RRF 权重严格1/1；
- 无 avoid term、无36条 recall pool、无融合后硬截断；
- x>15 时粗排输出稳定在10～15；
- 结构化卡严格只含 semantic query 和每实体1～5条 keyword query；
- 粗排输出严格满足每组 quota，并有一个紧凑 few-shot；
- 三个既有角色独立看到同一完整候选集，对全部候选输出 score 和完整排序；
- 仲裁专家看到三份 score，候选非空时输出1～7条，最终 SSE shape 不变；
- 四类 V3 提示词均使用完整最多32000字符 EHR、严格 JSON schema、一个紧凑 few-shot 和服务端校验；
- Recall@36 的98%目标留待 gold 数据集到位后验收和调参。

## 12. 已确认的实施口径

1. BM25 阈值 `0.5` 定义为 `raw_score / 当前查询 top1_score >= 0.5`；
2. normalized、keyword 和 EHR 所有 BM25 查询过滤后统一最多Top-12；
3. 新数据保证具有主诉、现病史、门诊等结构，保留编码员、住院/全科医生、门诊医生三个角色；
4. 每个专家对全部粗排候选评分并完整排序，仲裁必须看到所有专家 score；
5. 候选池非空时仲裁至少输出1条、最多7条；
6. 四类 LLM 阶段允许使用完整、最多32000字符 EHR；
7. 每实体生成1～5条 keyword query；
8. 编码前不再需要业务口径确认，下一阶段按 TDD 先写红灯测试。
