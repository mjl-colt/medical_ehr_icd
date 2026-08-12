#!/usr/bin/env python3
from __future__ import annotations

import json
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.responses import Response
from pydantic import BaseModel, Field

from NRE import json_default
from test import extract_medical_entities


class ExtractRequest(BaseModel):
    text: str = Field(..., description="待处理的中文医学文本")


class HealthResponse(BaseModel):
    status: str


app = FastAPI(
    title="EHR NER API",
    version="1.0.0",
    description="对中文 EHR 文本执行医学实体抽取。",
)


@app.get("/health")
def health() -> Response:
    response_text = json.dumps({"status": "ok"}, ensure_ascii=False) + "\n"
    return Response(content=response_text, media_type="application/json")


@app.post("/extract")
def extract(payload: ExtractRequest) -> Response:
    try:
        result = extract_medical_entities(payload.text)
        safe_result = json.loads(
            json.dumps(result, ensure_ascii=False, default=json_default)
        )
        response_text = json.dumps(safe_result, ensure_ascii=False) + "\n"
        return Response(content=response_text, media_type="application/json")
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"处理失败: {exc}") from exc


def main() -> None:
    import uvicorn

    uvicorn.run("api:app", host="0.0.0.0", port=8002, reload=False)


if __name__ == "__main__":
    main()