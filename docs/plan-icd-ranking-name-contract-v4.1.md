# ICD 排序全阶段疾病描述契约 V4.1 执行计划

## 1. 需求结论

粗排、三专家精排和仲裁专家三个 LLM 阶段的输入与输出都必须同时携带：

```json
{
  "code": "Z41.100x007",
  "name": "眉凹陷整形"
}
```

其中：

- `code` 是完整 ICD 扩展码；
- `name` 是该 code 在当前 ICD 码表/召回候选中的规范疾病描述；
- LLM 必须基于 `code + name + EHR` 进行判断，不能只根据难以直接解释的编码字符串排序；
- LLM 输出中的 `name` 只用于结构完整性和可读性，不能成为可信数据源；
- 后端必须根据 code 从输入候选恢复并覆盖规范 name，防止模型改写、串码或幻觉描述。

## 2. 当前实现差距

| 阶段 | 当前 LLM 输入 | 当前 LLM 输出 schema | 当前服务输出 | 差距 |
|---|---|---|---|---|
| 粗排 | `code + name` | `code + score` | 已恢复 `code + name + score` | LLM 输出 schema 缺 name |
| 三专家 | `code + name` | `code + score` | 已恢复 `code + name + score` | LLM 输出 schema 缺 name |
| 仲裁 | `code + score` | `code + confidence + evidence` | 已恢复 `code + name + confidence + reason` | LLM 输入和输出 schema 都缺 name |

因此本轮重点是统一三个阶段的 LLM 数据契约，并加固后端 name 的规范恢复逻辑。

## 3. 目标输入输出规范

### 3.1 粗排

输入：

```json
{
  "ehr": "完整EHR",
  "quota": 1,
  "candidates": [
    {"code": "Z41.100x007", "name": "眉凹陷整形"},
    {"code": "Z41.100x008", "name": "颏部整形"}
  ]
}
```

LLM 输出：

```json
{
  "items": [
    {"code": "Z41.100x007", "name": "眉凹陷整形", "score": 0.93}
  ]
}
```

服务端输出：

```json
{
  "code": "Z41.100x007",
  "name": "眉凹陷整形",
  "score": 0.93
}
```

校验规则：code 必须来自当前组，name 必须存在；无论模型输出什么 name，服务端统一使用当前组候选中的规范 name。

### 3.2 三专家精排

三个专家输入完全一致：

```json
{
  "ehr": "完整EHR",
  "candidates": [
    {"code": "Z41.100x007", "name": "眉凹陷整形"}
  ]
}
```

每位专家输出全部候选：

```json
{
  "items": [
    {"code": "Z41.100x007", "name": "眉凹陷整形", "score": 0.91}
  ]
}
```

服务端按 code 白名单过滤、恢复规范 name、校验完整集合并按 score 排序。修复提示也必须要求补齐 `code/name/score`。

### 3.3 仲裁专家

输入的三份专家意见均携带疾病描述：

```json
{
  "ehr": "完整EHR",
  "expert_rank": [
    {"code": "Z41.100x007", "name": "眉凹陷整形", "score": 0.91}
  ],
  "clinician_rank": [
    {"code": "Z41.100x007", "name": "眉凹陷整形", "score": 0.88}
  ],
  "outpatient_rank": [
    {"code": "Z41.100x007", "name": "眉凹陷整形", "score": 0.90}
  ]
}
```

LLM 输出：

```json
{
  "codes": [
    {
      "code": "Z41.100x007",
      "name": "眉凹陷整形",
      "confidence": 0.90,
      "evidence": "EHR记载眉凹陷并拟行相应整形处理"
    }
  ]
}
```

最终服务端/SSE 输出保持现有字段：

```json
{
  "code": "Z41.100x007",
  "name": "眉凹陷整形",
  "confidence": 0.90,
  "reason": "EHR记载眉凹陷并拟行相应整形处理"
}
```

服务端继续把 `evidence` 映射为固定接口中的 `reason`，且按 code 恢复规范 name。

## 4. 优化后的排序链路

```mermaid
flowchart LR
    EHR["完整 EHR"] --> CINPUT["粗排输入：code + name"]
    CINPUT --> CLLM["粗排 LLM"]
    CLLM --> COUT["粗排输出：code + name + score"]
    COUT --> CANON1["后端按 code 恢复规范 name"]

    CANON1 --> EINPUT["三专家共同输入：code + name"]
    EHR --> EINPUT
    EINPUT --> EXP["编码员专家"]
    EINPUT --> CLI["临床专家"]
    EINPUT --> OUT["门诊专家"]
    EXP --> EOUT["完整排序：code + name + score"]
    CLI --> EOUT
    OUT --> EOUT
    EOUT --> CANON2["后端按 code 恢复规范 name"]

    CANON2 --> COINPUT["仲裁输入：三份 code + name + score"]
    EHR --> COINPUT
    COINPUT --> COLL["仲裁 LLM"]
    COLL --> COOUT["code + name + confidence + evidence"]
    COOUT --> CANON3["后端按 code 恢复规范 name"]
    CANON3 --> FINAL["final：code + name + confidence + reason"]
```

## 5. 文件修改计划

### 5.1 `backend/app/core/prompts.py`

修改 V3 排序提示词，不修改 NER、标准化和锁定提示词：

- `COARSE_RANK_V3`：输出 schema、规则和 few-shot 改为 `code/name/score`；
- `EXPERT_RANK_V3`、`CLINICIAN_RANK_V3`、`OUTPATIENT_RANK_V3`：完整排序输出改为 `code/name/score`；
- `COORDINATOR_CODES_V3`：三份输入排名改为 `code/name/score`，输出改为 `code/name/confidence/evidence`；
- 明确 name 必须原样复制输入中该 code 对应的规范疾病描述，不得改写。

### 5.2 `backend/app/services/pipeline_llm.py`

- 粗排校验后始终用候选池的规范 name 覆盖 LLM name；
- 三专家 `_rank_rows_from_data()` 继续按 code 恢复规范 name，并把 name 设为输出必需字段；
- 修复提示明确要求每项携带 `code/name/score`；
- 仲裁 `compact_rank()` 改为投影 `code/name/score`；
- 仲裁解析要求每项存在 name，但最终仍从 `pool_by_code` 恢复规范 name；
- 仲裁修复提示要求 `code/name/confidence/evidence`；
- fallback 继续保证输出包含规范 name。

### 5.3 `backend/app/services/icd_retrieval.py`

- 加固 `validate_llm_rank_result()`：不再信任 `item.name`，统一使用 `code_map[code].name`；
- 保持 candidate 和固定节点接口不变。

### 5.4 测试与文档

- 更新 `backend/tests/test_pipeline_prompts_v4.py`；
- 必要时新增独立的 `backend/tests/test_ranking_name_contract_v4.py`；
- 更新 `docs/devlog-medical-knowledge-icd-dual-retrieval-v4.md`，记录 V4.1 契约变化。

## 6. TDD 验收用例

编码前先添加以下红灯测试：

1. 粗排 prompt 输入含 `Z41.100x007 + 眉凹陷整形`；
2. 粗排 V3 schema 和 few-shot 输出含 name；
3. 粗排 LLM 返回错误 name 时，服务端输出仍为规范 name；
4. 三位专家的输入均含 code/name；
5. 三位专家 V3 输出 schema 均要求 code/name/score；
6. 每位专家输出全部候选且每行包含规范 name；
7. 专家 LLM 返回错误 name 时，后端按 code 覆盖；
8. 仲裁输入的三份排名均含 code/name/score；
9. 仲裁 V3 输出 schema 要求 code/name/confidence/evidence；
10. 仲裁 LLM 返回错误 name 时，最终 `final_codes` 和 `final` SSE 仍使用规范 name；
11. 仲裁 fallback 输出包含规范 name；
12. 旧的固定 key、candidate/rank/final SSE shape 不变。

## 7. 兼容性与安全原则

- 不修改 `runner.py`、API、SSE 事件类型和前端；
- `rank` 行仍包含 `code/name/score`；
- `final` 行仍包含 `code/name/confidence/reason`；
- 本轮只是让三个 LLM 的输入输出 schema 与服务端既有对象保持一致，不新增 state key；
- name 的唯一可信来源是进入该阶段的规范候选，LLM 只负责原样回显；
- 如果 code 存在但 name 为空，服务端以 code 作为兼容 fallback，同时记录测试/trace，正常生产候选不应出现该情况；
- 无需新增配置项。

## 8. 完成标准

- 粗排、三个专家、仲裁提示词的输入和输出都明确包含 code/name；
- 所有服务端返回行均携带规范疾病描述；
- 模型伪造或改写 name 不会污染下游；
- 示例 `Z41.100x007, 眉凹陷整形` 能贯穿粗排、三专家、仲裁和最终 SSE；
- 新增测试先红后绿，排序相关专项测试通过；
- 技术文档同步更新。
