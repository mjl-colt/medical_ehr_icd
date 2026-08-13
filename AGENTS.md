# AGENTS.md

## Conda 环境

本项目使用两个 conda 环境（位于 `D:\Anaconda\envs`），切换 / 运行时请注意区分，不要随意安装依赖。

- **`ner`** — 专门用于运行 NER 服务（`ner_rr`）。
- **`mcn`** — 用于运行 backend / agent，依赖齐全，可正常启动。运行后端、流水线、测试脚本均使用此环境。

已确认的解释器路径：

- `D:\Anaconda\envs\mcn\python.exe`（Python 3.10）

## 运行 / 测试

- 后端与测试均在 `backend/` 目录下，使用 `mcn` 环境运行，例如：
  ```
  D:\Anaconda\envs\mcn\python.exe -m uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
  D:\Anaconda\envs\mcn\python.exe test_trace.py
  ```
- 如需安装新依赖，先与用户确认，避免污染环境。