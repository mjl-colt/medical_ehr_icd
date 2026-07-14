#!/usr/bin/env python3
"""
RR 分割全流程：GPT 成分识别 + 三阶段规则 + 可选向量过滤。

- 配置：get_rr_config()（原 configure.get_rr_config）
- 分割逻辑：seg_gpt、rule_compose_stage_*（原 RR.py）
- 流水线：原 run_rr_pipeline.py

入口：python run_rr_pipeline.py（薄封装）或 python -m core.rr_segmentation

API 模式（文件）：python run_rr_pipeline.py --api-input api.json [--api-output out.json]
API 模式（终端粘贴）：python run_rr_pipeline.py --api-stdin [--api-output -]
  从整包 JSON 的 data.output 中取 type∈{dis,sym,dru,pro}（可配置），对每条 span 跑 GPT+规则，写出 normalized_result（## 拼接）与 RR 列表。
  使用 --api-stdin 或未指定 --api-output 且输入为 stdin（-）时，结果默认打印到标准输出（便于管道）。

聊天接口（OpenAI 兼容，默认 DeepSeek）：代码内 _DEFAULT_LLM_* 为默认值；
  也可用环境变量 LLM_BASE_URL、LLM_API_KEY、LLM_MODEL 覆盖（会自动补 /v1）。
  多条实体 RR 默认并行，并发数由 RR_MAX_WORKERS 控制（默认 4，范围 1–16）。
自检：python run_rr_pipeline.py --check-llm
"""
from __future__ import annotations

import argparse
import json
import os
import re
import socket
import sys
import time
import unicodedata
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any

from tqdm import tqdm

try:
    from tools.vec import Vec_Search_Controller
except Exception:
    Vec_Search_Controller = None

# ---------------------------------------------------------------------------
# 配置（从 core.configure 迁入，仅 RR 使用）
# 聊天接口：环境变量 LLM_BASE_URL、LLM_API_KEY、LLM_MODEL 优先；未设置时用下方默认值（DeepSeek）
# ---------------------------------------------------------------------------

# 本地默认（可被环境变量覆盖）。勿将含密钥的仓库推送到公开远端。
_DEFAULT_LLM_BASE_URL = "https://api.deepseek.com"
_DEFAULT_LLM_API_KEY = ""


def _sanitize_llm_api_key(raw: str) -> str:
    """
    规范化 LLM_API_KEY：NFKC、去 BOM、去弯引号；去掉所有非 ASCII 字节后再提取 sk-… 段。
    解决「形似 sk」的西里尔/希腊字母、零宽字符等仍落在 33–126 之外或 NFKC 后仍非 ASCII 的问题。
    """
    s = unicodedata.normalize("NFKC", (raw or "").strip())
    s = s.lstrip("\ufeff")
    if len(s) >= 2 and s[0] in "\"'" and s[-1] == s[0]:
        s = s[1:-1].strip()
    # 只保留 ASCII 字符（丢弃一切非 ASCII）
    ascii_flat = s.encode("ascii", errors="ignore").decode("ascii")
    ascii_flat = "".join(ch for ch in ascii_flat if not ch.isspace())
    m = re.search(r"(sk-[A-Za-z0-9_-]{8,})", ascii_flat)
    if m:
        return m.group(1)
    return "".join(ch for ch in ascii_flat if 33 <= ord(ch) <= 126)


def _normalize_openai_compatible_base(url: str) -> str:
    """OpenAI 旧版 SDK 需要带 /v1 的 base，例如 https://api.deepseek.com/v1"""
    u = (url or "").strip().rstrip("/")
    if not u:
        u = "https://api.deepseek.com"
    if not u.endswith("/v1"):
        u = f"{u}/v1"
    return u


def get_rr_config() -> dict[str, Any]:
    base = _normalize_openai_compatible_base(
        os.environ.get("LLM_BASE_URL", _DEFAULT_LLM_BASE_URL)
    )
    key = _sanitize_llm_api_key(
        os.environ.get("LLM_API_KEY")
        or os.environ.get("DEEPSEEK_API_KEY")
        or _DEFAULT_LLM_API_KEY
        or ""
    )
    model = os.environ.get("LLM_MODEL", "deepseek-chat").strip() or "deepseek-chat"
    try:
        llm_timeout = float(os.environ.get("LLM_TIMEOUT", "120") or "120")
    except ValueError:
        llm_timeout = 120.0
    llm_timeout = max(10.0, min(llm_timeout, 600.0))
    return dict(
        OPENAI_API_BASE=base,
        API_KEY=key,
        LLM_MODEL=model,
        LLM_TIMEOUT=llm_timeout,
        FILTER_METHOD="m3e",  # or bm25, None
        ADD_KNOWLEDGE=False,
    )


_vec_ready = False
_vec_engine: Any = None

# urllib 默认会读 HTTP(S)_PROXY；代理鉴权头常含非 latin-1 字符，触发 http.client 编码报错
_llm_http_opener: Any = None


def _llm_url_opener() -> Any:
    global _llm_http_opener
    if _llm_http_opener is None:
        _llm_http_opener = urllib.request.build_opener(
            urllib.request.ProxyHandler({})
        )
    return _llm_http_opener


def _require_llm_key() -> None:
    cfg = get_rr_config()
    if not (cfg.get("API_KEY") or "").strip():
        raise RuntimeError(
            "未配置 API 密钥：请在 rr_segmentation.py 中设置 _DEFAULT_LLM_API_KEY，"
            "或执行 export LLM_API_KEY=你的密钥\n"
            "可选: export LLM_BASE_URL=https://api.deepseek.com\n"
            "可选: export LLM_MODEL=deepseek-chat"
        )
    os.environ["OPENAI_API_BASE"] = cfg["OPENAI_API_BASE"]


def _ensure_vec_engine() -> Any:
    global _vec_ready, _vec_engine
    if _vec_ready:
        return _vec_engine
    _vec_ready = True
    config = get_rr_config()
    corpus: list[str] = []
    kb_path = "data/knowledge_base/code.txt"
    if os.path.isfile(kb_path):
        with open(kb_path, "r", encoding="utf-8") as f:
            line = f.readline()
            while line:
                parts = line.strip().split("\t")
                if len(parts) > 1:
                    corpus.append(parts[1])
                line = f.readline()
    if Vec_Search_Controller is not None and config.get("FILTER_METHOD"):
        _vec_engine = Vec_Search_Controller(
            model_name_or_path=config["FILTER_METHOD"], init_kb=corpus
        )
    else:
        _vec_engine = None
    return _vec_engine


# ---------------------------------------------------------------------------
# GPT 与规则（原 RR.py）
# ---------------------------------------------------------------------------


def llm_chat_completions_http(
    messages: list[dict[str, Any]],
    *,
    model: str | None = None,
    timeout_sec: float | None = None,
    max_tokens: int = 4096,
) -> str:
    """
    使用标准库 urllib 调用 OpenAI 兼容的 POST /v1/chat/completions。
    与 --check-llm 同路径，避免旧版 openai SDK 在部分环境下长时间阻塞、忽略超时。
    """
    cfg = get_rr_config()
    _require_llm_key()
    key = (cfg.get("API_KEY") or "").strip()
    m = model or cfg.get("LLM_MODEL", "deepseek-chat")
    if timeout_sec is None:
        timeout_sec = float(cfg.get("LLM_TIMEOUT", 120.0) or 120.0)
    timeout_sec = max(10.0, min(float(timeout_sec), 600.0))

    base = (cfg.get("OPENAI_API_BASE") or "").rstrip("/")
    url = f"{base}/chat/completions"
    body: dict[str, Any] = {
        "model": m,
        "messages": messages,
        "max_tokens": max(1, min(int(max_tokens), 8192)),
    }
    payload = json.dumps(body, ensure_ascii=False).encode("utf-8")
    key = _sanitize_llm_api_key(key)
    if not key:
        raise RuntimeError("API_KEY 为空：请检查 LLM_API_KEY 或 rr_segmentation 内默认值")
    # 请求头必须为 latin-1；规范化后应为纯 ASCII
    try:
        key.encode("ascii")
    except UnicodeEncodeError as e:
        bad = [(i, ord(key[i])) for i in range(len(key)) if ord(key[i]) > 127]
        log(f"[LLM] API_KEY 仍无法按 ASCII 编码，异常码点（index, ord）: {bad[:8]}")
        raise RuntimeError(
            "API_KEY 仍含非 ASCII。请手写 export LLM_API_KEY=sk-...（勿从 PDF/网页复制），"
            "或删除环境变量以使用 rr_segmentation 内默认密钥。"
        ) from e
    auth = f"Bearer {key}"
    req = urllib.request.Request(url, data=payload, method="POST")
    req.add_header("Authorization", auth)
    req.add_header("Content-Type", "application/json")
    req.add_header("User-Agent", "RRNorm-segmentation/1.0")
    try:
        with _llm_url_opener().open(req, timeout=timeout_sec) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
    except urllib.error.HTTPError as e:
        err_body = e.read().decode("utf-8", errors="replace")[:1500]
        raise RuntimeError(f"LLM HTTP {e.code} {e.reason}: {err_body}") from e
    except urllib.error.URLError as e:
        raise RuntimeError(f"LLM 网络错误: {getattr(e, 'reason', e)!r}") from e
    except socket.timeout as e:
        raise TimeoutError(f"LLM 请求在 {int(timeout_sec)}s 内未完成") from e
    except UnicodeEncodeError as e:
        raise RuntimeError(
            "发送 HTTPS 请求时请求头无法用 latin-1 编码。"
            "常见原因：系统代理（HTTP_PROXY 等）携带非 ASCII 的认证信息。"
            "本请求已禁用代理；若仍报错请执行: unset HTTP_PROXY HTTPS_PROXY ALL_PROXY"
        ) from e

    try:
        data = json.loads(raw)
        return str(data["choices"][0]["message"]["content"] or "")
    except (KeyError, IndexError, TypeError, json.JSONDecodeError) as e:
        raise RuntimeError(f"LLM 响应 JSON 结构异常: {raw[:800]!r}") from e


def check_llm_connectivity() -> int:
    """
    用标准库 urllib 向 {base}/chat/completions 发一条最小请求，验证 HTTPS + 密钥是否可用。
    """
    cfg = get_rr_config()
    key = (cfg.get("API_KEY") or "").strip()
    if not key:
        log("检查失败: 未配置 API_KEY（请设置 LLM_API_KEY 或 rr_segmentation 内默认密钥）")
        return 1
    base = (cfg.get("OPENAI_API_BASE") or "").rstrip("/")
    url = f"{base}/chat/completions"
    try:
        probe_timeout = float(cfg.get("LLM_TIMEOUT", 45.0) or 45.0)
    except (TypeError, ValueError):
        probe_timeout = 45.0
    probe_timeout = max(15.0, min(probe_timeout, 120.0))

    log(f"[check-llm] POST {url}（超时 {int(probe_timeout)}s）…")
    sys.stderr.flush()
    try:
        text = llm_chat_completions_http(
            [{"role": "user", "content": "只回复一个字：好"}],
            model=cfg.get("LLM_MODEL", "deepseek-chat"),
            timeout_sec=probe_timeout,
            max_tokens=8,
        )
        log(f"[check-llm] HTTP 200，连接与鉴权正常。模型回复片段: {text!r}")
        return 0
    except TimeoutError as e:
        log(f"[check-llm] 连接超时: {e}")
        return 1
    except RuntimeError as e:
        log(f"[check-llm] {e}")
        return 1
    except Exception as e:
        log(f"[check-llm] 未预期错误: {type(e).__name__}: {e}")
        return 1


def generate(prompt: list[dict]) -> str:
    cfg = get_rr_config()
    model = cfg.get("LLM_MODEL", "deepseek-chat")
    timeout_sec = float(cfg.get("LLM_TIMEOUT", 120.0) or 120.0)
    log(
        f"[LLM] 正在请求（urllib /chat/completions, model={model}, 超时 {int(timeout_sec)}s）…"
    )
    sys.stderr.flush()
    message = llm_chat_completions_http(
        prompt,
        model=model,
        timeout_sec=timeout_sec,
        max_tokens=4096,
    )
    log(f"[LLM] 已收到响应（约 {len(message)} 字符）")
    sys.stderr.flush()
    return message.encode("utf-8").decode("utf-8")


DEFAULT_RR_TYPES: tuple[str, ...] = ("dis", "sym", "dru", "pro")

_PROMPT_EXAMPLES: dict[str, list[dict[str, str]]] = {
    "dis": [
        {"原词": "恶性", "类别": "修饰词"},
        {"原词": "卵巢", "类别": "发病范围"},
        {"原词": "癌", "类别": "发病内容"},
        {"原词": "化疗后", "类别": "操作内容"},
        {"原词": "，伴", "类别": "分割词"},
        {"原词": "尿频", "类别": "发病内容"},
        {"原词": "可能性大", "类别": "无效内容"},
    ],
    "sym": [
        {"原词": "肝区有压痛", "类别": "发病内容"},
        {"原词": "无反跳痛", "类别": "发病内容"},
        {"原词": "无肝脾肿大", "类别": "发病内容"},
        {"原词": "腹痛", "类别": "发病内容"},
        {"原词": "伴", "类别": "分割词"},
        {"原词": "发热", "类别": "发病内容"},
        {"原词": "待查", "类别": "无效内容"},
    ],
    "dru": [
        {"原词": "头孢", "类别": "修饰词"},
        {"原词": "菌素类", "类别": "发病内容"},
        {"原词": "抗生素", "类别": "发病内容"},
        {"原词": "口服", "类别": "操作内容"},
        {"原词": "缓释", "类别": "修饰词"},
        {"原词": "片", "类别": "无效内容"},
    ],
    "pro": [
        {"原词": "腹腔镜", "类别": "修饰词"},
        {"原词": "胆囊", "类别": "发病范围"},
        {"原词": "切除术", "类别": "操作内容"},
        {"原词": "术后", "类别": "修饰词"},
        {"原词": "复查", "类别": "操作内容"},
        {"原词": "拟", "类别": "无效内容"},
    ],
}

_PROMPT_CATEGORY_DESC: dict[str, dict[str, str]] = {
    "dis": {
        "task": "疾病名称组成成分识别",
        "发病内容": "可能存在的发病范围的症状、病变、状态等，以及“心脏病”、“高血压”等固定疾病名称。",
        "发病范围": "产生病变的解剖部位。",
        "操作内容": "放疗、化疗等治疗手段，或胃镜检查等检查手段。",
        "修饰词": "描述发病内容程度、性质的词，或描述发病范围的方位词。",
        "分割词": "“伴”、“并”等分割词、分隔符。",
        "无效内容": "“待查”、“怀疑”等无意义描述，或检查结果、病因等非疾病内容。",
    },
    "sym": {
        "task": "症状体征组成成分识别",
        "发病内容": "核心症状或体征本身，如“腹痛”“发热”“恶心”“压痛”“食欲减退”等。",
        "发病范围": "症状所涉及的解剖部位或位置，如“右上腹”“肝区”“心前区”。",
        "操作内容": "与症状相关的诱发、加重或缓解因素，或简要伴随描述。",
        "修饰词": "描述症状程度、性质、频率的词，如“剧烈”“阵发性”“持续”等。",
        "分割词": "“伴”“并”“及”等连接**两个并列症状**的分割词；仅当输入中明确存在此类连接时才标注为分割词。",
        "无效内容": "“待查”“可疑””可见“等不确定或者确定描述，或非症状本身的说明。",
        "拆分规则": (
            "部位+有/无+体征的固定句式（如「肝区有压痛」「无反跳痛」「无肝脾肿大」）："
            "优先将整段输入标为一条「发病内容」，不要将「有」「无」单独拆成修饰词或无效内容，"
            "也不要拆成「发病范围」+「有」+「发病内容」等多条。"
            "仅当明确是两个并列症状（如「腹痛伴发热」）时，才用分割词拆分。"
        ),
    },
    "dru": {
        "task": "药品名称组成成分识别",
        "发病内容": "药品名称、有效成分或药物类别，如“头孢菌素”“二甲双胍”“阿司匹林”。",
        "发病范围": "若出现与给药相关的部位描述则标注，否则通常为空。",
        "操作内容": "给药途径或用法，如“口服”“静脉滴注”“外用”。",
        "修饰词": "描述剂型、释放方式、前缀后缀的词，如“缓释”“长效”“类”。",
        "分割词": "连接多种药物或成分的分隔符，如“、”“及”。",
        "无效内容": "剂量数字、规格单位、包装说明等非药名本体内容。",
    },
    "pro": {
        "task": "医疗程序/操作组成成分识别",
        "发病内容": "若程序名中含疾病相关词可标注，一般优先使用“操作内容”。",
        "发病范围": "操作或检查所针对的解剖部位，如“胆囊”“胃”“膝关节”。",
        "操作内容": "检查、手术、治疗操作名称本身，如“B超”“切除术”“化疗”“穿刺”。",
        "修饰词": "描述操作方式、范围的词，如“腹腔镜”“经皮”“复查”。",
        "分割词": "连接多个操作的分隔符。",
        "无效内容": "“拟”“计划”“建议”等非操作本体描述。",
    },
}


def _normalize_rr_entity_type(entity_type: str | None) -> str:
    t = (entity_type or "dis").strip().lower()
    if t not in _PROMPT_CATEGORY_DESC:
        raise ValueError(
            f"不支持的 RR 实体类型: {entity_type!r}，可选: {', '.join(DEFAULT_RR_TYPES)}"
        )
    return t


def make_prompt(q: str, entity_type: str = "dis") -> str:
    t = _normalize_rr_entity_type(entity_type)
    desc = _PROMPT_CATEGORY_DESC[t]
    prompt = (
        f"你要完成一个{desc['task']}任务。以最细粒度按照"
        "“发病内容”、“发病范围”、“操作内容”、“修饰词”、“分割词”、“无效内容”识别。\n\n"
        "以下是各个识别类别的含义：\n"
    )
    for key in (
        "发病内容",
        "发病范围",
        "操作内容",
        "修饰词",
        "分割词",
        "无效内容",
    ):
        prompt += f"{key}：{desc[key]}\n"
    split_rules = desc.get("拆分规则")
    if split_rules:
        prompt += f"\n特别规则：{split_rules}\n"
    prompt += "\n按照输入的内容逐个识别，只以JSON格式输出，例如：\n"
    prompt += json.dumps(
        _PROMPT_EXAMPLES[t],
        indent=2,
        ensure_ascii=False,
    )
    prompt += (
        "\n注意：必须按照输出的格式并且仅仅以JSON list形式输出，不要额外描述，"
        "不要缺少原词也不要增加额外的词语。\n"
        "禁止使用 Markdown 代码块（不要输出 ``` 或 ```json），直接输出以 [ 开头的 JSON 数组。\n"
        f"输入：{q}"
    )
    return prompt


def extract_json_list_from_llm_text(raw: str) -> list[Any]:
    """
    模型常在外层加说明或 ```json ... ```，此处剥离后取 JSON 数组并 json.loads。
    """
    text = (raw or "").strip()
    if not text:
        raise ValueError("模型返回空字符串")

    # 整段被 ```json ... ``` 或 ``` ... ``` 包裹
    m = re.search(r"```(?:json)?\s*([\s\S]*?)\s*```", text, re.IGNORECASE)
    if m:
        text = m.group(1).strip()

    # 从第一个 [ 到最后一个 ] 截取数组（忽略前后的说明文字）
    lb = text.find("[")
    rb = text.rfind("]")
    if lb == -1 or rb == -1 or rb <= lb:
        raise ValueError(f"未找到 JSON 数组边界，原文前 200 字: {text[:200]!r}")
    text = text[lb : rb + 1]

    data = json.loads(text)
    if not isinstance(data, list):
        raise TypeError(f"解析结果不是 JSON 数组，而是 {type(data).__name__}")
    return data


_SEG_GPT_MAX_TRIES = 12


def seg_gpt(mention: str, std: str, *, entity_type: str = "dis") -> dict:
    t = _normalize_rr_entity_type(entity_type)
    last_exc: BaseException | None = None
    for attempt in range(1, _SEG_GPT_MAX_TRIES + 1):
        raw_snippet = ""
        try:
            raw = generate(
                [
                    {"role": "system", "content": "你是一个医学助手"},
                    {"role": "user", "content": make_prompt(mention, t)},
                ]
            )
            raw_snippet = raw.strip()[:800]
            answer = extract_json_list_from_llm_text(raw)
            for part in answer:
                if not isinstance(part, dict):
                    raise TypeError(f"数组元素不是对象: {part!r}")
                if "原词" not in part or "类别" not in part:
                    raise TypeError(f"缺少键 原词/类别: {part!r}")
            return {
                "text": mention,
                "normalized_result": std,
                "gpt_sub": answer,
            }
        except KeyboardInterrupt:
            raise
        except UnicodeEncodeError as e:
            raise RuntimeError(
                "HTTP 请求编码失败（latin-1）。请执行: unset HTTP_PROXY HTTPS_PROXY ALL_PROXY；"
                "并确认已更新 rr_segmentation.py（LLM 请求须使用禁用代理的 urllib opener）。"
            ) from e
        except RuntimeError as e:
            msg = str(e)
            if any(
                x in msg
                for x in (
                    "未配置 API 密钥",
                    "LLM HTTP 401",
                    "LLM HTTP 403",
                    "发送 HTTPS",  # urllib 头 latin-1 / 代理
                    "LLM_API_KEY 只能包含",
                    "LLM 响应 JSON 结构异常",
                )
            ) or msg.startswith(("LLM HTTP ", "LLM 网络错误")):
                raise
            last_exc = e
            print(
                f"[seg_gpt] 第 {attempt}/{_SEG_GPT_MAX_TRIES} 次失败: {type(e).__name__}: {e}",
                file=sys.stderr,
                flush=True,
            )
            time.sleep(min(2.0, 0.3 * attempt))
        except Exception as e:
            last_exc = e
            print(
                f"[seg_gpt] 第 {attempt}/{_SEG_GPT_MAX_TRIES} 次失败: {type(e).__name__}: {e}",
                file=sys.stderr,
                flush=True,
            )
            if raw_snippet:
                print(
                    f"[seg_gpt] 模型返回片段: {raw_snippet!r}",
                    file=sys.stderr,
                    flush=True,
                )
            time.sleep(min(2.0, 0.3 * attempt))

    raise RuntimeError(
        f"seg_gpt 在 {_SEG_GPT_MAX_TRIES} 次重试后仍失败（mention={mention!r}）。"
        f"最后错误: {type(last_exc).__name__}: {last_exc}"
    ) from last_exc


def is_all_chinese(strs: str) -> bool:
    for _char in strs:
        if not "\u4e00" <= _char <= "\u9fa5":
            return False
    return True


def rule_compose_stage_1(o_text: str, label_result: list) -> list:
    result_list: list[str] = []
    start = 0
    for index, item in enumerate(label_result):
        word = item["原词"]
        label = item["类别"]
        if label == "发病内容":
            pre_text = ""
            for pre in label_result[start : index + 1]:
                if pre["类别"] == "修饰词":
                    pre_text += pre["原词"]
            text = pre_text + word
            pre_text = ""
            for pre in label_result[start:index]:
                if pre["类别"] == "发病范围":
                    pre_text += pre["原词"]
                    result_list.append(pre["原词"] + text)
            if pre_text == "":
                now = index - 1
                while now >= 0:
                    if label_result[now]["类别"] == "发病范围":
                        if index - now > 2:
                            now = -1
                            break
                        result_list.append(label_result[now]["原词"] + text)
                        break
                    else:
                        now -= 1
                if now == -1:
                    result_list.append(text)
            else:
                result_list.append(pre_text + text)
            start = index
        elif label == "操作内容":
            pre_text = ""
            text = word
            for pre in label_result[start:index]:
                if pre["类别"] == "发病内容":
                    pre_text = pre["原词"]
            result_list.append(pre_text + text)
            for pre in label_result[start:index]:
                if pre["类别"] == "发病范围":
                    pre_text = pre["原词"]
                    result_list.append(pre_text + text)
            start = index
        elif label == "分割词":
            if index + 1 == len(label_result):
                result_list[-1] = result_list[-1] + word
                continue
            elif "致" in word:
                result_list.append(
                    label_result[index - 1]["原词"]
                    + "所致的"
                    + label_result[index + 1]["原词"]
                )
            elif (
                label_result[index - 1]["类别"] == "发病内容"
                and label_result[index + 1]["类别"] == "发病内容"
            ):
                if is_all_chinese(word):
                    reverse_label_list = label_result[:start].copy()
                    if len(reverse_label_list) == 0:
                        start = index
                    else:
                        reverse_label_list.reverse()
                        now = 0
                        while (
                            now < len(reverse_label_list)
                            and reverse_label_list[now]["类别"] == "发病范围"
                        ):
                            now += 1
                        start -= now
                else:
                    start = index
            elif (
                label_result[index - 1]["类别"] == "发病内容"
                and label_result[index + 1]["类别"] == "发病范围"
            ):
                start = index - 1
            elif (
                label_result[index - 1]["类别"] == "发病范围"
                and label_result[index + 1]["类别"] == "发病范围"
            ):
                start = index - 1
        elif label == "修饰词":
            if len(label_result) == 1:
                result_list.append(word)
            elif index + 1 == len(label_result):
                if len(result_list) == 0:
                    result_list.append(word)
                else:
                    result_list[-1] = result_list[-1] + word
        elif label == "发病范围":
            if index + 1 == len(label_result):
                result_list.append(word)
    if len(result_list) == 0:
        result_list.append(
            o_text.replace("ca", "癌").replace("Ca", "癌").replace("CA", "癌")
        )
    dedu_list = list(set(result_list))
    dedu_list.sort(key=result_list.index)
    return dedu_list


def _normalize_basic_tokens(res_list: list) -> list:
    for index, res in enumerate(res_list):
        res_list[index] = res.replace("ca", "癌").replace("Ca", "癌").replace("CA", "癌")
        res_list[index] = (
            res_list[index]
            .replace("mt", "恶性肿瘤")
            .replace("Mt", "恶性肿瘤")
            .replace("MT", "恶性肿瘤")
        )
    return res_list


def rule_compose_stage_2_dis(text: str, res_list: list) -> list:
    cancer_type_list = ["腺癌", "粘液腺癌", "鳞癌", "腺鳞癌"]
    flag = True
    res_list = _normalize_basic_tokens(res_list)
    if "腺癌" in text and "腺癌" not in res_list:
        if "癌" in res_list:
            res_list.remove("癌")
        res_list.append("腺癌")
        flag = False
        if "转移性" in text and "转移性腺癌" not in res_list:
            res_list.append("转移性腺癌")
    if "粘液腺癌" in text and "腺癌" in res_list:
        if "癌" in res_list:
            res_list.remove("癌")
        res_list.remove("腺癌")
        if "粘液腺癌" not in res_list:
            res_list.append("粘液腺癌")
    if "乳腺癌" in text and "腺癌" in res_list:
        if "癌" not in res_list:
            res_list.append("癌")
        res_list.remove("腺癌")
        for index, res in enumerate(res_list):
            if "乳腺癌" in res:
                res_list[index] = "乳腺癌"
        if "乳腺癌" not in res_list:
            res_list.append("乳腺癌")
    if "胰腺癌" in text and "腺癌" in res_list:
        if "癌" not in res_list:
            res_list.append("癌")
        res_list.remove("腺癌")
        if "胰腺癌" not in res_list:
            res_list.append("胰腺癌")
    if "管状腺癌" in text and "腺癌" in res_list:
        if "癌" in res_list:
            res_list.remove("癌")
        res_list.remove("腺癌")
        if "管状腺癌" not in res_list:
            res_list.append("管状腺癌")
    if "甲状腺癌" in text and "腺癌" in res_list:
        if "癌" in res_list:
            res_list.remove("癌")
        res_list.remove("腺癌")
        if "甲状腺癌" not in res_list:
            res_list.append("甲状腺癌")
    if flag and "鳞癌" in text and "鳞癌" not in res_list:
        res_list.append("鳞状细胞癌")
    if flag and "癌" in text and "癌" not in res_list:
        res_list.append("癌")
        if "转移性" in text and "转移性癌" not in res_list:
            res_list.append("转移性癌")
    if (
        "复发" in text
        and "癌" in text
        or ("复发" in text and "瘤" in text)
        and "恶性肿瘤复发" not in res_list
    ):
        res_list.append("恶性肿瘤复发")
    for index, res in enumerate(res_list):
        flag = True
        if "癌" in res and len(res) > 1:
            for cancer_type in cancer_type_list:
                if cancer_type in res:
                    flag = False
            if flag:
                res_list[index] = res.replace("癌", "恶性肿瘤")
                res_list.append("癌")
    if "孕" in text and "不孕" not in text or "妊" in text:
        if "已产" in text:
            res_list.append("分娩")
        else:
            res_list.append("妊娠")
    dedu_list = list(set(res_list))
    dedu_list.sort(key=res_list.index)
    return dedu_list


def rule_compose_stage_2(text: str, res_list: list) -> list:
    """兼容旧调用：等同疾病类型 stage 2。"""
    return rule_compose_stage_2_dis(text, res_list)


def rule_compose_stage_2_for_type(
    text: str, res_list: list, entity_type: str = "dis"
) -> list:
    t = _normalize_rr_entity_type(entity_type)
    res_list = _normalize_basic_tokens(list(res_list))
    if t == "dis":
        return rule_compose_stage_2_dis(text, res_list)
    dedu_list = list(set(res_list))
    dedu_list.sort(key=res_list.index)
    return dedu_list


def rule_compose_stage_3(text: str, res_list: list) -> list:
    vec_engine = _ensure_vec_engine()
    if vec_engine is None:
        return res_list
    micro_list: list[str] = []
    scores = vec_engine.search_with_score(res_list, topN=1)
    for res, item in zip(res_list, scores):
        score = item[0][1]
        if score > 0.7:
            micro_list.append(res)
    return micro_list


# ---------------------------------------------------------------------------
# 流水线（原 run_rr_pipeline.py）
# ---------------------------------------------------------------------------


def log(msg: str) -> None:
    print(f"[run_rr] {msg}", flush=True, file=sys.stderr)


def load_jsonl(path: str) -> list:
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    return rows


def ensure_label_result(record: dict) -> dict:
    if "label_result" not in record and "gpt_sub" in record:
        return {**record, "label_result": record["gpt_sub"]}
    return record


def format_final_record(
    v: dict,
    *,
    include_text: bool,
    split_key_out: str,
) -> dict:
    """写出 2_restructure_result：默认含 text；仅需 normalized_result + 分割列表时用 include_text=False。"""
    rr = v["RR"]
    row: dict[str, Any] = {}
    if include_text:
        row["text"] = v["text"]
    row["normalized_result"] = v["normalized_result"]
    row[split_key_out] = rr
    return row


# ---------------------------------------------------------------------------
# API 响应：按实体类型提取 span，跑 RR，输出 normalized_result（## 拼接分割列表）
# ---------------------------------------------------------------------------


def get_output_list_from_api_payload(payload: dict[str, Any]) -> list[dict[str, Any]]:
    """支持整包 { data: { output: [...] } } 或顶层 { output: [...] }。"""
    data = payload.get("data")
    if isinstance(data, dict):
        out = data.get("output")
        if isinstance(out, list):
            return out
    out = payload.get("output")
    if isinstance(out, list):
        return out
    return []


def rr_pipeline_for_single_mention(
    text: str,
    std: str | None = None,
    *,
    entity_type: str = "dis",
) -> tuple[list[str], str]:
    """
    单条 span：GPT 成分识别 + 三阶段规则，返回 (分割列表, normalized_result 字符串)。
    无外部标准词时 std 默认与 text 相同，仅作占位写入中间结构。
    entity_type: dis / sym / dru / pro，决定 LLM 提示词与 stage2 规则分支。
    """
    t = _normalize_rr_entity_type(entity_type)
    if std is None or (isinstance(std, str) and not str(std).strip()):
        std = text
    rec = seg_gpt(text, std, entity_type=t)
    labels = rec.get("label_result") or rec["gpt_sub"]
    rr1 = rule_compose_stage_1(text, labels)
    rr2 = rule_compose_stage_2_for_type(text, rr1, t)
    rr3 = rule_compose_stage_3(text, rr2)
    rr_final = rr3 if len(rr3) > 0 else rr2
    normalized_result = "##".join(rr_final)
    return rr_final, normalized_result


def extract_items_by_types(
    payload: dict[str, Any],
    entity_types: list[str] | tuple[str, ...] | None = None,
) -> list[dict[str, Any]]:
    """保留 entity_types 中指定 type 的条目（保留 span/start/end/prob 等）。"""
    if entity_types is None:
        allowed = set(DEFAULT_RR_TYPES)
    else:
        allowed = {
            str(item).strip().lower()
            for item in entity_types
            if str(item).strip()
        }
    rows: list[dict[str, Any]] = []
    for item in get_output_list_from_api_payload(payload):
        if not isinstance(item, dict):
            continue
        item_type = str(item.get("type", "")).strip().lower()
        if item_type not in allowed:
            continue
        rows.append(item)
    return rows


def extract_dis_items(payload: dict[str, Any]) -> list[dict[str, Any]]:
    """仅保留 type == 'dis' 的条目（保留 span/start/end/prob 等）。"""
    return extract_items_by_types(payload, ["dis"])


def _rr_max_workers() -> int:
    """并行 RR 线程数；环境变量 RR_MAX_WORKERS，默认 4，"""
    raw = os.environ.get("RR_MAX_WORKERS", "4")
    try:
        n = int(raw)
    except ValueError:
        n = 4
    return max(1, min(n, 16))


def _process_single_rr_item(item: dict[str, Any]) -> dict[str, Any]:
    span = (item.get("span") or item.get("raw") or "").strip()
    entity_type = str(item.get("type", "dis")).strip().lower() or "dis"
    if not span:
        return {**item, "normalized_result": "", "RR": []}
    rr_list, norm_str = rr_pipeline_for_single_mention(
        span, span, entity_type=entity_type
    )
    return {
        **item,
        "normalized_result": norm_str,
        "RR": rr_list,
    }


def _process_api_payload_rr_sequential(
    items: list[dict[str, Any]],
    *,
    sleep_s: float,
) -> list[dict[str, Any]]:
    results: list[dict[str, Any]] = []
    for item in tqdm(items, desc="api:entity_rr", file=sys.stderr, mininterval=0.3):
        results.append(_process_single_rr_item(item))
        if sleep_s > 0:
            time.sleep(sleep_s)
    return results


def _process_api_payload_rr_parallel(
    items: list[dict[str, Any]],
    *,
    max_workers: int,
) -> list[dict[str, Any]]:
    results: list[dict[str, Any] | None] = [None] * len(items)
    workers = min(max_workers, len(items))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        future_to_idx = {
            pool.submit(_process_single_rr_item, item): idx
            for idx, item in enumerate(items)
        }
        for fut in tqdm(
            as_completed(future_to_idx),
            total=len(items),
            desc="api:entity_rr",
            file=sys.stderr,
            mininterval=0.3,
        ):
            idx = future_to_idx[fut]
            results[idx] = fut.result()
    out: list[dict[str, Any]] = []
    for row in results:
        if row is None:
            raise RuntimeError("RR 并行任务未完整返回")
        out.append(row)
    return out


def process_api_payload_rr(
    payload: dict[str, Any],
    *,
    rr_types: list[str] | tuple[str, ...] | None = None,
    sleep_s: float = 0.0,
    max_workers: int | None = None,
) -> list[dict[str, Any]]:
    """
    对 API 包中指定 type 的 span 跑 RR（默认 dis/sym/dru/pro）。
    多条实体时默认并行调用 LLM（RR_MAX_WORKERS 或 max_workers，默认 4）。
    每条输出在原有字段基础上增加 normalized_result（## 拼接）与 RR（分割列表）。
    """
    types = tuple(rr_types) if rr_types is not None else DEFAULT_RR_TYPES
    items = extract_items_by_types(payload, types)
    if not items:
        return []

    workers = max_workers if max_workers is not None else _rr_max_workers()
    type_label = "/".join(types)
    if len(items) == 1 or workers <= 1:
        log(
            f"[api] 共 {len(items)} 条 type∈{{{type_label}}}，"
            "串行调用 LLM…"
        )
        sys.stderr.flush()
        return _process_api_payload_rr_sequential(items, sleep_s=sleep_s)

    log(
        f"[api] 共 {len(items)} 条 type∈{{{type_label}}}，"
        f"并行 {min(workers, len(items))} 路调用 LLM…"
    )
    sys.stderr.flush()
    return _process_api_payload_rr_parallel(items, max_workers=workers)


def process_api_payload_dis_rr(
    payload: dict[str, Any],
    *,
    sleep_s: float = 0.0,
) -> list[dict[str, Any]]:
    """
    对 API 包中所有 type=dis 的 span 逐条跑 RR（兼容旧接口）。
    每条输出在原有字段基础上增加 normalized_result（## 拼接）与 RR（分割列表）。
    """
    return process_api_payload_rr(payload, rr_types=["dis"], sleep_s=sleep_s)


def load_api_json(path: str) -> dict[str, Any]:
    if path.strip() == "-":
        log(
            "从 stdin 读取 JSON（路径为 -）：粘贴完整内容后换行，再按 Ctrl+D 结束；"
            "未按 Ctrl+D 前程序会一直等待。"
        )
        sys.stderr.flush()
        return json.load(sys.stdin)
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def run_api_dis_mode(
    input_path: str | None,
    output_path: str | None,
    *,
    sleep_s: float,
    stdin_payload: dict[str, Any] | None = None,
) -> None:
    if stdin_payload is not None:
        payload = stdin_payload
    else:
        if not input_path:
            raise ValueError("run_api_dis_mode: 需要 input_path 或 stdin_payload")
        payload = load_api_json(input_path)

    out_rows = process_api_payload_dis_rr(payload, sleep_s=sleep_s)
    out_obj: dict[str, Any] = {
        "source_id": payload.get("id"),
        "dis_count": len(out_rows),
        "items": out_rows,
    }

    from_stdin = stdin_payload is not None or (
        input_path is not None and input_path.strip() == "-"
    )
    if output_path == "-" or (output_path is None and from_stdin):
        json.dump(out_obj, sys.stdout, ensure_ascii=False, indent=2)
        print(file=sys.stdout)
        log(f"API dis 处理完成，共 {len(out_rows)} 条，已写入标准输出")
        return

    if output_path is None:
        if not input_path or input_path.strip() == "-":
            output_path = os.path.join(os.getcwd(), "api_dis_rr_out.json")
        else:
            base, ext = os.path.splitext(input_path)
            output_path = f"{base}_dis_rr{ext or '.json'}"
    out_dir = os.path.dirname(os.path.abspath(output_path))
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(out_obj, f, ensure_ascii=False, indent=2)
    log(f"API dis 处理完成，共 {len(out_rows)} 条，已写入: {output_path}")


def stage_gpt(todo_list: list[str], sleep_s: float, max_per_split: int | None) -> None:
    os.makedirs("data/tmp", exist_ok=True)
    for todo_name in todo_list:
        out_jsonl = os.path.join("data", "tmp", f"{todo_name}.jsonl")
        if os.path.exists(out_jsonl):
            os.remove(out_jsonl)
            log(f"已删除旧文件: {out_jsonl}")

        src = os.path.join("data", "origin_data", f"CHIP-CDN_{todo_name}.json")
        with open(src, "r", encoding="utf-8") as f:
            data_list = json.load(f)
        if max_per_split is not None:
            data_list = data_list[:max_per_split]
            log(f"{todo_name}: 仅处理前 {max_per_split} 条（调试）")

        log(f"开始 GPT 识别: {todo_name}，共 {len(data_list)} 条，请求间隔 {sleep_s}s")
        with open(out_jsonl, "a", encoding="utf-8") as out_f:
            for item in tqdm(data_list, desc=f"gpt:{todo_name}"):
                tmp = seg_gpt(item["text"], item["normalized_result"])
                out_f.write(json.dumps(tmp, ensure_ascii=False) + "\n")
                out_f.flush()
                if sleep_s > 0:
                    time.sleep(sleep_s)
        log(f"已写入: {out_jsonl}")


def stage_merge_jsonl(todo_list: list[str]) -> None:
    os.makedirs("data/1_recognization_result", exist_ok=True)
    for todo_name in todo_list:
        jsonl_path = os.path.join("data", "tmp", f"{todo_name}.jsonl")
        data_list = load_jsonl(jsonl_path)
        log(f"合并 jsonl -> json: {todo_name}，共 {len(data_list)} 条（从 {jsonl_path}）")

        normalized = [ensure_label_result(row) for row in data_list]
        out_path = os.path.join("data", "1_recognization_result", f"{todo_name}.json")
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(normalized, f, ensure_ascii=False, indent=2)
        log(f"已写入: {out_path}")


def stage_rule_1(todo_list: list[str]) -> None:
    for todo_name in todo_list:
        in_path = os.path.join("data", "1_recognization_result", f"{todo_name}.json")
        with open(in_path, "r", encoding="utf-8") as f:
            data_list = json.load(f)
        log(f"规则 stage1: {todo_name}，{len(data_list)} 条")
        result_list = []
        for v in tqdm(data_list, desc=f"rule1:{todo_name}"):
            labels = v.get("label_result") or v.get("gpt_sub")
            result_list.append(
                {
                    "text": v["text"],
                    "normalized_result": v["normalized_result"],
                    "RR": rule_compose_stage_1(v["text"], labels),
                }
            )
        tmp_path = os.path.join("data", "tmp", f"{todo_name}.json")
        with open(tmp_path, "w", encoding="utf-8") as f:
            json.dump(result_list, f, indent=2, ensure_ascii=False)
        log(f"已写入: {tmp_path}")


def stage_rule_2(todo_list: list[str]) -> None:
    for todo_name in todo_list:
        tmp_path = os.path.join("data", "tmp", f"{todo_name}.json")
        with open(tmp_path, "r", encoding="utf-8") as f:
            data_list = json.load(f)
        log(f"规则 stage2: {todo_name}，{len(data_list)} 条")
        result_list = []
        for v in tqdm(data_list, desc=f"rule2:{todo_name}"):
            result_list.append(
                {
                    "text": v["text"],
                    "normalized_result": v["normalized_result"],
                    "RR": rule_compose_stage_2(v["text"], v["RR"]),
                }
            )
        with open(tmp_path, "w", encoding="utf-8") as f:
            json.dump(result_list, f, indent=2, ensure_ascii=False)
        log(f"已写入: {tmp_path}")


def stage_rule_3(
    todo_list: list[str],
    *,
    include_text: bool,
    split_key_out: str,
) -> None:
    os.makedirs("data/2_restructure_result", exist_ok=True)
    for todo_name in todo_list:
        tmp_path = os.path.join("data", "tmp", f"{todo_name}.json")
        with open(tmp_path, "r", encoding="utf-8") as f:
            data_list = json.load(f)
        log(f"规则 stage3: {todo_name}，{len(data_list)} 条")
        result_list = []
        for v in tqdm(data_list, desc=f"rule3:{todo_name}"):
            s3_res = rule_compose_stage_3(v["text"], v["RR"])
            rr_final = s3_res if len(s3_res) > 0 else v["RR"]
            full = {
                "text": v["text"],
                "normalized_result": v["normalized_result"],
                "RR": rr_final,
            }
            result_list.append(
                format_final_record(
                    full, include_text=include_text, split_key_out=split_key_out
                )
            )
        out_path = os.path.join("data", "2_restructure_result", f"{todo_name}.json")
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(result_list, f, indent=2, ensure_ascii=False)
        log(f"已写入: {out_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="RR 分割流水线（单模块 core.rr_segmentation）")
    api_src = parser.add_mutually_exclusive_group()
    api_src.add_argument(
        "--api-input",
        default=None,
        metavar="PATH",
        help="NER/API 整包 JSON 文件路径；解析 data.output 中 type=dis；路径为 - 时从 stdin 读（等同无 --api-stdin 的管道输入）",
    )
    api_src.add_argument(
        "--api-stdin",
        action="store_true",
        help="从终端标准输入读入整包 JSON：粘贴完整内容后按 Ctrl+D（Unix）或 Ctrl+Z 回车（Windows）结束；默认将结果打印到标准输出",
    )
    parser.add_argument(
        "--api-output",
        default=None,
        metavar="PATH",
        help="API 模式结果路径；为 - 时打印到标准输出。默认：输入为文件则 <输入>_dis_rr.json；输入为 stdin/--api-stdin 则 stdout",
    )
    parser.add_argument(
        "--stages",
        default="gpt,merge,stage1,stage2,stage3",
        help="逗号分隔: gpt, merge, stage1, stage2, stage3",
    )
    parser.add_argument("--sleep", type=float, default=10.0, help="GPT 每条请求后的休眠秒数")
    parser.add_argument(
        "--max-per-split", type=int, default=None, help="每个 split 最多处理条数（调试用）"
    )
    parser.add_argument(
        "--minimal-output",
        action="store_true",
        help="最终 JSON 仅保留 normalized_result 与分割列表（不含原文 text）",
    )
    parser.add_argument(
        "--split-output-key",
        default="RR",
        metavar="NAME",
        help="分割列表在结果 JSON 中的字段名，例如 SR 以对齐其它流水线",
    )
    parser.add_argument(
        "--llm-timeout",
        type=float,
        default=None,
        metavar="SEC",
        help="单次 LLM 请求超时（秒），会写入 LLM_TIMEOUT；不设则读环境变量或默认 120",
    )
    parser.add_argument(
        "--check-llm",
        action="store_true",
        help="仅测试当前配置的 HTTPS + chat/completions（最小请求），不跑分割流水线；成功退出码 0",
    )
    args = parser.parse_args()

    if args.llm_timeout is not None:
        os.environ["LLM_TIMEOUT"] = str(args.llm_timeout)

    # 独立目录 api_dis_rr：工作区为本文件所在目录，不依赖上级 RRNorm_code
    root = os.path.dirname(os.path.abspath(__file__))
    if root not in sys.path:
        sys.path.insert(0, root)
    os.chdir(root)

    log(f"工作目录: {root}")

    if args.check_llm:
        rc = check_llm_connectivity()
        log("检查结束。")
        sys.exit(rc)

    if args.api_stdin or args.api_input:
        log("模式: API 响应中提取 type=dis 并跑 RR")
        if args.api_stdin:
            log(
                "正在从标准输入读取 JSON：粘贴完整内容后换行，再按 Ctrl+D 结束。"
                "若一直停在本行之后、无「已读入 JSON」提示，说明仍在等待输入结束。"
            )
            sys.stderr.flush()
            payload = json.load(sys.stdin)
            log(f"已读入 JSON，顶层键: {list(payload.keys())}")
            sys.stderr.flush()
            run_api_dis_mode(
                None,
                args.api_output,
                sleep_s=args.sleep,
                stdin_payload=payload,
            )
        else:
            run_api_dis_mode(
                args.api_input,
                args.api_output,
                sleep_s=args.sleep,
                stdin_payload=None,
            )
        log("全部完成。")
        return

    stages = {s.strip() for s in args.stages.split(",") if s.strip()}
    todo_list = ["train", "dev", "test"]
    log(f"阶段: {sorted(stages)}")
    include_text = not args.minimal_output
    split_key = args.split_output_key.strip() or "RR"

    if "gpt" in stages:
        stage_gpt(todo_list, sleep_s=args.sleep, max_per_split=args.max_per_split)
    if "merge" in stages:
        stage_merge_jsonl(todo_list)
    if "stage1" in stages:
        stage_rule_1(todo_list)
    if "stage2" in stages:
        stage_rule_2(todo_list)
    if "stage3" in stages:
        stage_rule_3(
            todo_list, include_text=include_text, split_key_out=split_key
        )

    log("全部完成。")


if __name__ == "__main__":
    main()
