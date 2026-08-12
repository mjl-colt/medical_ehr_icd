# ner_rr 医学实体抽取服务

服务器部署目录：

```text
/home/yiliao/ner_rr/
```

先进入目录并激活虚拟环境：

```bash
cd /home/yiliao/ner_rr
conda activate yiliao
```

中文 EHR 文本处理项目，分两步：

- `NER.py`：医学实体抽取
- `rr_segmentation.py`：仅对 `type=dis` 的疾病实体做 RR 细分

当前提供两个入口：

- `api.py`：对外 HTTP 接口
- `test.py`：本地命令行测试

## 文件

- `api.py`：FastAPI 服务，提供 `/health` 和 `/extract`
- `test.py`：本地交互脚本，同时封装 `extract_medical_entities()`
- `NER.py`：NER 模型加载、分段推理、实体过滤
- `rr_segmentation.py`：疾病 RR 细分
- `ner_config.json`：运行时配置
- `ner_mapping.json`：NER 错别字与英文缩写直接映射；修改后下次请求生效
- `convert_imcs_data.py`：将项目根目录的 `IMCS-V2_train.json` 转成前端可手动选择的批量输入 JSON

## 本地模型目录

NER 只读取以下固定路径，不调用远程 NER、LLM NER 或 HuggingFace NER：

```text
/home/a1002/model/nlp_raner_named-entity-recognition_chinese-base-cmeee
```

若模型缺失，请将目录 `nlp_raner_named-entity-recognition_chinese-base-cmeee` 放到 `/home/a1002/model` 下。

## IMCS-V2 批量输入转换

默认读取：

```text
../IMCS-V2_train.json
```

默认输出：

```text
data/imcs_converted.json
```

运行：

```bash
python convert_imcs_data.py
```

输出 JSON 是数组格式，每条记录包含 `id`、`original_diagnosis` 和 `ehr_text`，可在前端 JSON 批量输入处手动选择。

## 本地测试

```bash
python test.py
```

输出包含：

- `ner_items`：实体抽取结果
- `rr_items`：疾病实体 RR 细分结果

## 启动接口

```bash
cd /home/yiliao/ner_rr
python api.py
```

默认地址：

```text
http://0.0.0.0:8001
```

服务器外部访问地址：

```text
http://114.213.214.250:8001
```

接口：

- `GET /health`
- `POST /extract`

健康检查示例：

```bash
curl http://114.213.214.250:8001/health
```

## 调用示例

```bash
curl -s -X POST "http://114.213.214.250:8001/extract" \
  -H "Content-Type: application/json" \
  -d '{"text":"患者3天前无明显诱因出现胸闷、气短，活动后明显，休息后可缓解。2小时前症状加重，伴心前区压榨样疼痛，持续约30分钟，伴大汗、恶心，无发热、咳嗽、咳痰。既往史：既往有高血压病史10年，2型糖尿病病史5年，长期口服硝苯地平、二甲双胍治疗。"}'
```

后台运行示例：

```bash
cd /home/yiliao/ner_rr && conda activate yiliao && nohup python api.py > api_$(date +%Y%m%d_%H%M).log 2>&1 &
```

该命令会在后台启动 `api.py`，并将日志写入当前目录下带时间戳的 `api_YYYYMMDD_HHMM.log` 文件。

确认端口监听：

```bash
ss -lntp | grep 8001
```

返回结构：

```json
{
  "entity_count": 0,
  "dis_count": 0,
  "ner_items": [],
  "rr_items": []
}
```

- `entity_count`：`output_types` 过滤后的实体总数，也就是 `ner_items` 的条数
- `dis_count`：`rr_items` 中疾病实体总数
- `ner_items`：实体抽取结果列表
- `rr_items`：疾病实体的 RR 细分结果列表；当 `enable_rr=false` 时为空列表

`ner_items` 单项结构：

```json
{
  "raw": "高血压",
  "start": 82,
  "end": 85,
  "type": "dis"
}
```

- `raw`：原文中的实体文本
- `start`：实体起始位置，按原文字符下标计
- `end`：实体结束位置，按原文字符下标计，右开区间
- `type`：实体类型

`rr_items` 单项结构：

```json
{
  "raw": "高血压",
  "start": 82,
  "end": 85,
  "type": "dis",
  "normalized_result": "高血压",
  "RR": ["高血压"]
}
```

- `raw` / `start` / `end` / `type`：与 `ner_items` 含义一致
- `normalized_result`：RR 细分后的规范化结果
- `RR`：RR 细分结果列表

## 配置

`NER.py` 每次请求都会读取 `ner_config.json`：

```json
{
  "enable_rr": false,
  "enable_llm_standardization": true,
  "output_types": ["dis", "dru"]
}
```

- `output_types=["dis", "dru"]`：控制输出的实体 `type`
- `enable_rr=false`：只输出 `NER` 结果，不调用 `RR`
- `enable_rr=true`：对疾病实体继续执行 `RR`
- `enable_llm_standardization=true`：后端调用 LLM 结合完整 EHR、NER 实体和否定候选进行标准化；默认开启。设为 `false` 时不调用 LLM，直接以实体 `raw` 作为 `normalized`
- 修改配置后，新请求会直接生效

### NER 映射

`ner_mapping.json` 通过 `_comment` 说明字段含义，规则放在 `mappings` 数组中。命中后会直接将实体文本替换为 `to`；设置
`add_if_missing=true` 的规则会在模型未抽到该原文时补出一个实体。

```json
{
  "_comment": "from 是原词，to 是修正后下传的实体词。",
  "mappings": [
    {"from": "喷门", "to": "贲门"},
    {"from": "HPV", "to": "人乳头瘤病毒感染", "type": "dis", "ignore_case": true, "add_if_missing": true}
  ]
}
```

`type` 使用 `dis`、`sym`、`dru`、`pro` 等 NER 类型短码。`ignore_case` 适用于英文缩写。
