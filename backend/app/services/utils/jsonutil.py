from __future__ import annotations

import json
import re
from typing import Any, Optional


def parse_json_block(text: str) -> Any:
    t = (text or "").strip()
    if t.startswith("```"):
        t = re.sub(r"^```[a-zA-Z]*\s*", "", t)
        t = re.sub(r"\s*```$", "", t).strip()
    return json.loads(t)


def _slice_balanced(s: str, start: int, open_ch: str, close_ch: str) -> Optional[str]:
    depth = 0
    in_string = False
    escape = False
    for i in range(start, len(s)):
        c = s[i]
        if escape:
            escape = False
            continue
        if c == "\\" and in_string:
            escape = True
            continue
        if c == '"' and not escape:
            in_string = not in_string
            continue
        if in_string:
            continue
        if c == open_ch:
            depth += 1
        elif c == close_ch:
            depth -= 1
            if depth == 0:
                return s[start : i + 1]
    return None


def parse_json_lenient(text: str) -> Any:
    """
    从模型输出中尽量解析 JSON（数组或对象）。
    处理：Markdown 围栏、前后说明文字、顶层非数组等。
    """
    t = (text or "").strip()
    if not t:
        raise ValueError("empty")

    # 1) 围栏块（可能有多个，逐个试）
    for m in re.finditer(r"```(?:json)?\s*([\s\S]*?)```", t, re.IGNORECASE):
        inner = m.group(1).strip()
        try:
            return parse_json_block(inner)
        except (json.JSONDecodeError, ValueError):
            continue

    # 2) 整段去围栏后再 loads
    try:
        return parse_json_block(t)
    except (json.JSONDecodeError, ValueError):
        pass

    # 3) 从首个 [ 或 { 做括号匹配切片
    brack = t.find("[")
    brace = t.find("{")
    if brace >= 0 and (brack < 0 or brace < brack):
        frag = _slice_balanced(t, brace, "{", "}")
        if frag:
            return json.loads(frag)
    if brack >= 0:
        frag = _slice_balanced(t, brack, "[", "]")
        if frag:
            return json.loads(frag)

    raise ValueError("no json found")
