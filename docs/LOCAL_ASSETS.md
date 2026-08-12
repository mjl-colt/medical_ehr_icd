# 本地资源包说明

以下资源不提交到 GitHub。请将它们打成压缩包，通过群文件、网盘或共享存储发送给团队成员。

## 压缩包应包含

```text
models/
├─ bge-m3/
├─ bge-reranker-v2-m3/
└─ gte-multilingual-base/

ner_rr/model/
└─ nlp_raner_named-entity-recognition_chinese-base-cmeee/

backend/app/data/rag/
├─ icd_faiss.index
└─ icd_faiss_meta.json

IMCS-V2_train.json
```

团队成员应在项目根目录解压，保持以上相对路径不变。

## 不需要共享

```text
frontend/node_modules/
frontend/dist/
**/__pycache__/
backend/icd.db
backend/.env
```

这些内容不需要放进资源压缩包，也不需要上传到 GitHub。团队成员克隆项目并解压资源包后，按下面的方法在自己的电脑上生成或配置。

### 1. `frontend/node_modules/`

这是前端依赖安装目录，不需要手动下载压缩包。项目已经通过下面两个文件记录了所需依赖：

```text
frontend/package.json
frontend/package-lock.json
```

团队成员需要先安装 Node.js，然后在项目根目录执行：

```powershell
cd frontend
npm install
```

安装完成后会自动生成：

```text
frontend/node_modules/
```

如果希望严格按照 `package-lock.json` 安装，也可以执行：

```powershell
npm ci
```

通常首次安装使用 `npm install` 即可。

### 2. `frontend/dist/`

这是前端打包后的成品目录，由源代码自动生成，不需要下载。

先确保已经执行过 `npm install`，然后运行：

```powershell
cd frontend
npm run build
```

构建成功后会自动生成：

```text
frontend/dist/
```

日常开发运行 `npm run dev` 时，一般不需要提前生成 `dist`。只有部署或检查正式构建结果时才需要运行 `npm run build`。

### 3. `**/__pycache__/`

这是 Python 执行代码时自动产生的缓存目录，其中通常是 `.pyc` 文件。

团队成员不需要下载，也不需要执行专门的生成命令。只要正常启动后端或运行 Python 文件，Python 就会自动创建，例如：

```powershell
cd backend
python -m uvicorn app.main:app --reload
```

删除 `__pycache__` 也不会删除源代码，下次运行时它会重新生成。

### 4. `backend/icd.db`

这是本机使用的 SQLite 数据库文件，不需要下载。首次启动后端并访问相关功能时，程序会根据数据库模型自动创建它。

启动示例：

```powershell
cd backend
python -m uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
```

正常情况下，运行后会在 `backend/` 下生成：

```text
backend/icd.db
```

每位成员使用自己的本地数据库，避免把测试会话和本地运行数据互相覆盖。如果以后有必须共享的初始业务数据，应通过初始化脚本或数据导入文件共享，而不是直接共享 `icd.db`。

### 5. `backend/.env`

这是每位成员自己的环境配置文件，可能包含 API Key、数据库地址和本机服务地址，因此不能上传到 GitHub，也不建议放进群文件。

团队成员从项目根目录执行：

```powershell
Copy-Item backend/.env.example backend/.env
```

然后打开新生成的 `backend/.env`，至少配置一个大模型 API Key：

```dotenv
LLM_API_KEY=填写自己的API密钥
```

或者：

```dotenv
DEEPSEEK_API_KEY=填写自己的DeepSeek密钥
```

两者填写一个即可。不要修改和提交 `.env.example` 来保存真实密钥；`.env.example` 只用于展示配置项。

## Python 依赖安装

Python 第三方依赖也不放进 GitHub 或资源包，由每位成员根据依赖清单安装。

安装后端依赖：

```powershell
cd backend
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

如果启用本地 `ner_rr`，继续安装：

```powershell
pip install -r ..\ner_rr\requirements.txt
```

其中 `.venv/` 也是本地生成的 Python 虚拟环境，不需要共享。
