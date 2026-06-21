# Medical EHR ICD 自动编码助手

本项目整合 **api_nre_dis_rr** 的中文 EHR 医学实体抽取与 RR 拆分能力，并结合 **ICDProject** 的 ICD-10 自动编码流程，提供中文电子病历到 ICD-10 候选编码的端到端演示系统。

生产部署时，`ner_rr` 可以作为独立服务部署在服务器：

```text
/home/yiliao/ner_rr/
http://114.213.214.250:8001
```

## 功能流程

```mermaid
flowchart LR
  A[输入 EHR 文本] --> B[ner_rr: NER 实体抽取]
  B --> C[ner_rr: RR 关系拆分]
  C --> D[按 ## 拆分子实体]
  D --> E[ICD 编码流程: 标准化 / 检索 / 排序 / 协调]
  E --> F[输出 ICD-10 候选编码]
```

1. **医学实体抽取（NER）**：使用 `ner_rr/NRE.py` 和 ModelScope 模型抽取疾病、症状、药物、检查等实体。
2. **RR 拆分**：使用 `ner_rr/rr_segmentation.py` 对复合医学实体进行拆分，输出 `RR` 结果，并在 `normalized_result` 中用 `##` 连接子实体。
3. **实体展开**：后端将 `##` 和 `#` 分隔的实体展开为更细粒度的医学术语，提升后续 ICD 检索召回效果。
4. **ICD 编码**：后端完成术语标准化、ICD-10 候选检索、多视角排序和最终编码协调。

## 项目结构

```text
medical_ehr_icd/
├── README.md
├── ner_rr/                 # api_nre_dis_rr：NER + RR
│   ├── NRE.py
│   ├── rr_segmentation.py
│   ├── nre_config.json
│   ├── test.py             # extract_medical_entities()
│   └── model/              # ModelScope NER 模型
├── backend/                # FastAPI + ICD 编码服务
│   └── app/
│       ├── services/ner_rr_bridge.py   # 调用 ner_rr
│       ├── services/ner_service.py     # 实体抽取服务
│       └── agents/runner.py            # SSE 流式编码流程
└── frontend/               # React + Vite 前端
```

## 环境要求

- **Python**：建议 3.10+。`ner_rr` 可参考 `ner_rr/requirements-py39.txt` 使用 Python 3.9 环境。
- **Node.js**：18+。
- **LLM API Key**：支持 DeepSeek 或 OpenAI 兼容接口，用于 RR 拆分和 ICD 编码流程。
- **可选依赖**：PostgreSQL + pgvector、CUDA、RAG 索引等，用于扩展检索和推理能力。

## 快速启动

### 1. 安装后端依赖

如果已有 conda 环境（例如 `yiliao`），可以直接进入环境后安装依赖：

```bash
cd backend
python -m venv .venv

# Windows
.venv\Scripts\activate

pip install -r requirements.txt
```

如果需要启用本地 NER+RR（`NER_USE_LOCAL_RR=true`），还需要安装 `ner_rr` 依赖：

```bash
pip install -r ../ner_rr/requirements.txt
```

如果使用服务器上的独立 `ner_rr` 服务，则在服务器启动：

```bash
cd /home/yiliao/ner_rr
conda activate yiliao
python api.py
```

默认监听：

```text
http://0.0.0.0:8001
```

公网调用地址：

```text
http://114.213.214.250:8001
```

健康检查：

```bash
curl http://114.213.214.250:8001/health
```

复制环境变量文件并填写模型配置：

```bash
copy .env.example .env
# 填写 LLM_API_KEY 或 DEEPSEEK_API_KEY
```

`ner_rr` 的 RR 拆分会读取 `LLM_BASE_URL`、`LLM_API_KEY`、`LLM_MODEL` 等配置；ICD 编码服务也会读取 `backend/.env`。

### 2. 启动后端

```bash
cd backend
.venv\Scripts\python.exe -m uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
```

### 3. 启动前端

```bash
cd frontend
npm install
npm run dev
```

浏览器打开：<http://localhost:5173>

前端支持两种输入方式：

- 直接粘贴单条 EHR 文本。
- 选择本地 JSON 文件批量输入。JSON 顶层必须是数组，每条记录需要包含非空字符串字段 `ehr_text`，可选字段包括 `id` 和 `original_diagnosis`。

批量 JSON 示例：

```json
[
  {
    "id": "10626355",
    "original_diagnosis": "小儿消化不良",
    "ehr_text": "诊断：小儿消化不良\n主诉：稀便，便中有粘液。"
  }
]
```

示例数据位于：

```text
ner_rr/data/imcs_converted.json
```

如需从原始 `IMCS-V2_train.json` 重新生成批量输入文件：

```bash
python ner_rr/convert_imcs_data.py
```

## 主要 API

| 方法 | 路径 | 说明 |
| --- | --- | --- |
| GET | `/api/health` | 健康检查 |
| POST | `/api/extract` | 单独执行 NER+RR，参数：`{"text":"..."}` |
| POST | `/api/chat/stream` | 执行 ICD 自动编码流程，SSE 流式返回 |

### 单独调用 NER + RR

```bash
curl -s -X POST "http://127.0.0.1:8000/api/extract" \
  -H "Content-Type: application/json" \
  -d "{\"text\":\"患者男性，确诊2型糖尿病，近期多饮多尿。\"}"
```

返回结果包含：

- `entity_display`：前端展示用实体，包含父实体和 RR 拆分子实体。
- `pipeline_entities`：送入 ICD 编码流程的实体列表。
- `ner_rr_result`：原始 `ner_items` / `rr_items` 结果。

### 调用 ICD 编码流程（SSE）

```bash
curl -N -X POST "http://127.0.0.1:8000/api/chat/stream" \
  -H "Content-Type: application/json" \
  -d "{\"session_id\":\"<会话ID>\",\"ehr_text\":\"...病历文本...\"}"
```

前端会按步骤展示实体抽取、知识卡、候选 ICD、排序结果和最终编码解释。

## 配置说明

### `ner_rr/nre_config.json`

```json
{
  "enable_rr": true,
  "rr_types": ["dis", "sym", "dru", "pro"],
  "output_types": ["dis", "sym", "dru", "pro"]
}
```

- `enable_rr`：是否启用 RR 拆分。
- `output_types` / `rr_types`：控制 NER 输出类型和需要进行 RR 拆分的实体类型。

### `backend/.env`

| 变量 | 说明 |
| --- | --- |
| `NER_USE_LOCAL_RR` | `true` 表示启用 `ner_rr` 实体服务；`false` 表示使用后端备用抽取逻辑 |
| `NER_RR_API_URL` | 远程 `ner_rr` HTTP 接口，例如 `http://114.213.214.250:8001/extract`；留空则使用项目内本地 `ner_rr` |
| `NER_RR_API_TIMEOUT_SEC` | 调用远程 `ner_rr` 的超时时间，默认 120 秒 |
| `LLM_API_KEY` | DeepSeek / OpenAI 兼容接口 Key |
| `FAST_MODE` | `true` 表示启用简化编码流程 |
| `USE_MOCK_SSE` | `true` 表示使用 Mock 流式结果 |

## 单独测试 ner_rr

```bash
cd ner_rr
python test.py
```

## Docker 启动

```bash
docker compose up --build
```

前端入口：<http://localhost:8080>

## 测试

```bash
cd backend
pytest tests/ -q
```

## 模块来源

| 模块 | 目录 |
| --- | --- |
| api_nre_dis_rr | `ner_rr/` |
| ICDProject 后端 | `backend/` |
| ICDProject 前端 | `frontend/` |

整体目标是把中文 EHR 医学实体抽取、RR 拆分和 ICD-10 自动编码串成一个可运行、可展示、可批量试验的应用。
