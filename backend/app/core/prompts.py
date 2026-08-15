from __future__ import annotations

# 全局 system：约束角色、输出形态与临床编码边界（贴合 ICD-10 自动编码系统）
ICD_SYSTEM_V1 = """你是「中文电子病历 ICD-10 自动编码助手」，服务于国家临床版 ICD-10 编码场景。
你的任务：阅读 EHR 自由文本，抽取医学概念、辅助标准化与排序候选诊断编码；回答必须专业、可追溯、避免编造病历中不存在的事实。
硬性规则：
1) 当用户要求「只输出 JSON」时，只输出合法 JSON，不要 Markdown 代码围栏，不要前后解释。
2) 排序与置信度需与 EHR 证据一致；若证据不足应降低置信度并在 reason 中说明不确定性。
3) 编码与名称须与候选池或上文已给出列表一致，勿虚构 ICD 码。
4) 优先主诊断/核心疾病，其次并发症、相关症状与实验室异常（若 EHR 支持）。"""

NER_EXTRACT_V1 = """从下列电子病历（EHR）中抽取与 ICD 编码相关的医学实体（疾病、症状、检查/检验、治疗/手术、身体部位）。
输出严格 JSON 数组，每项字段：
{{"raw":"原文片段（尽量与病历一致）","type":"disease|symptom|check|treatment|body","start":可选整数偏移,"end":可选整数偏移}}
start/end 为 raw 在全文中的字符起止（若无法估算可省略）。
最多 12 条，去重；若无实体输出 []。

EHR：
{ehr}
"""

# 排序/协调提示补充（写入各 rank / coordinator 用户消息末尾）
CANDIDATE_FIELD_LEGEND = """候选条目可能包含字段：
- code / name / score：诊断编码与检索归一化分数；
- match_query：触发检索的查询短语；
- match_weight：该查询来源权重（主诉、初步诊断等更高）；
- match_reason：简要溯源说明。
排序时请结合 EHR 证据与上述溯源，避免忽略高权重查询命中的编码。"""

CLINICAL_CODING_HINTS_V1 = """病案首页 ICD 编码约束（摘要）：
1) 主要诊断选本次住院医疗核心资源消耗对应诊断；门诊则侧重主诉与就诊目的。
2) 其他诊断含合并症、并发症及其他住院期间诊疗疾病。
3) 症状体征码仅在诊断不明或作为附加诊断写入规则允许时使用。
4) 输出中的 code 必须与给定候选列表完全一致，禁止自编码。"""

STANDARDIZE_V1 = """你负责将中文电子病历中的 NER 结果标准化为 ICD-10 候选召回使用的中文检索词。

目标：
1. 修正错别字、英文、英文缩写和常见口语写法，得到标准中文医学术语。
2. 结合完整 EHR，将 ICD-10 检索需要的明确限定信息合入 normalized，例如疾病分型、急慢性、部位、侧别、严重程度、病因、并发症或不伴并发症。
3. 只输出疾病（dis）和症状（sym）。normalized 是后续知识卡、CSV ICD 召回和 ICD-RAG 唯一使用的检索词。
4. 可补充 NER 漏掉、但 EHR 中明确写出的疾病或症状；不得补充 EHR 未支持的诊断。

否定判断：
1. 明确否定某个疾病或症状时，例如“无头痛”“否认发热”，该实体 keep=false，normalized 置空，不向后传递。
2. 否定词若修饰的是诱因、并发症、严重程度等限定信息，而主体疾病或症状实际存在，不得删除主体。
   - “无明显诱因出现胸痛” → 保留“胸痛”
   - “2型糖尿病不伴有并发症” → 保留糖尿病，normalized 为“2型糖尿病不伴有并发症”
3. NER 的否定候选可能有误，必须以完整 EHR 为准。

必须输出严格 JSON 对象，不要其他文字：
{{"entities":[{{"raw":"原文实体或原文明确片段","normalized":"面向 ICD-10 召回的标准化中文检索词；keep=false 时为空字符串","type":"dis 或 sym","keep":true}}]}}

完整 EHR：
{ehr}

NER 保留实体：
{entities_json}

NER 暂时按否定规则过滤的候选：
{negated_entities_json}
"""

KNOWLEDGE_CARDS_BATCH_V1 = """你是 ICD 编码检索知识卡片生成器。

请根据 EHR 片段、实体列表、以及每个实体检索到的医学知识上下文，为每个实体生成结构化知识卡片，用于后续 ICD 召回。

字段含义：
- `markdown`：给前端展示和下游 LLM 阅读的知识卡片，不直接参与 ICD 召回。
- `keyword_queries`：用于 BM25/关键词召回的短查询词，必须贴近 ICD 名称或诊断短语，最多 8 条。
- `modifier_queries`：用于 BM25/关键词召回的限定短语，格式倾向于“疾病 + EHR 中明确限定词”，例如并发症、部位、急慢性、病因、分型、程度，最多 8 条。
- `semantic_query`：用于 FAISS/语义召回的一段完整检索描述，应结合 EHR 证据说明 ICD 召回方向。
- `avoid_terms`：用于标记低相关候选，不作为检索词；只能放 EHR 中未明确支持或需要排除的方向。

规则：
1) 只能基于 EHR 明确证据和给定医学上下文生成，不要臆造诊断、并发症、部位或病因。
2) `semantic_query` 可以比短语更完整，但必须克制，避免泛化到未确认并发症或未确认疾病。
3) 不要把“应关注、考虑、相关编码”等指令性句子放入 `keyword_queries`、`modifier_queries` 或 `semantic_query`。
4) 如果证据不足，`semantic_query` 只围绕实体本身和 EHR 中明确描述。
5) `keyword_queries` 至少包含规范化实体本身；`modifier_queries` 没有明确限定词时可为空数组。
6) `entity` 必须与输入实体字符串一致。
7) `markdown`、`keyword_queries`、`modifier_queries`、`semantic_query`、`avoid_terms` 应尽量使用与 EHR/实体相同的语言。

输出要求：
只输出合法 JSON，不要输出 Markdown 代码块或解释文字。
JSON schema 示例：
{{"cards":[{{"entity":"输入实体原文","markdown":"展示用知识卡片","keyword_queries":["实体或ICD短语"],"modifier_queries":["实体+明确限定词"],"semantic_query":"结合EHR证据的语义检索描述","avoid_terms":["未证实方向"]}}]}}

EHR 片段：
{ehr_excerpt}

实体列表 JSON（必须逐个生成）：
{entities_json}

每个实体的医学知识上下文 JSON（实体 -> 上下文）：
{per_entity_retrieved_context_json}
"""
# ===== 粗排提示词（分组LLM组内排序）=====

COARSE_RANK_V1 = """你是 ICD-10 编码初审员。阅读 EHR 与候选编码，按临床相关性降序排序。
只能返回候选列表中已有的 code/name，不得编造或修改编码。
只输出 JSON：{{"items":[{{"code":"...","name":"...","score":0-1}}]}}
最多输出 {top_k} 条。

EHR：
{ehr_excerpt}

候选列表：
{candidates_json}
"""

COARSE_RANK_V2_NO_EXAMPLE = """## 角色
你是 **ICD-10 编码初审员**，负责从候选编码中筛选进入专家精排的编码。

## 任务
结合 EHR 中的明确诊断、主诉、病史和辅助检查证据，对候选编码按临床相关性降序排序。

## 约束
1. 只能选择候选列表中已有的 code/name，禁止新增、修改或补全编码。
2. score 必须在 0-1 之间；明确诊断优先于症状和弱相关异常。
3. 不得输出重复编码；最多输出 {top_k} 条。
4. 只输出合法 JSON，不输出 Markdown 或解释文字。

## 输出格式
{{"items":[{{"code":"...","name":"...","score":0-1}}]}}

EHR：
{ehr_excerpt}

候选列表：
{candidates_json}
"""

COARSE_RANK_V2_EXAMPLE = """## 角色
你是 **ICD-10 编码初审员**，负责从候选编码中筛选进入专家精排的编码。

## 任务
结合 EHR 中的明确诊断、主诉、病史和辅助检查证据，对候选编码按临床相关性降序排序。

## 约束
1. 只能选择候选列表中已有的 code/name，禁止新增、修改或补全编码。
2. score 必须在 0-1 之间；明确诊断优先于症状和弱相关异常。
3. 不得输出重复编码；最多输出 {top_k} 条。
4. 只输出合法 JSON，不输出 Markdown 或解释文字。

## 输出格式
{{"items":[{{"code":"...","name":"...","score":0-1}}]}}

## 示例
输入候选：[{{"code":"E11.900","name":"2型糖尿病"}},{{"code":"J45.900","name":"支气管哮喘"}}]
输入 EHR："患者确诊2型糖尿病5年，近期血糖控制不佳。"
输出：{{"items":[{{"code":"E11.900","name":"2型糖尿病","score":0.95}},{{"code":"J45.900","name":"支气管哮喘","score":0.05}}]}}

EHR：
{ehr_excerpt}

候选列表：
{candidates_json}
"""
