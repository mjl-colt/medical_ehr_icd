from __future__ import annotations

import pytest

from app.services import jsonutil


def test_parse_json_lenient_plain_array():
    assert jsonutil.parse_json_lenient('[{"raw":"咳","type":"symptom"}]') == [{"raw": "咳", "type": "symptom"}]


def test_parse_json_lenient_fenced():
    s = '下面是结果：\n```json\n[{"raw":"a"}]\n```\n'
    assert jsonutil.parse_json_lenient(s) == [{"raw": "a"}]


def test_parse_json_lenient_wrapped_object():
    s = '{"entities":[{"raw":"支气管炎","type":"disease"}]}'
    assert jsonutil.parse_json_lenient(s) == {"entities": [{"raw": "支气管炎", "type": "disease"}]}


def test_parse_json_lenient_prefix_garbage():
    s = '思考完毕。\n[{"raw":"x","type":"y"}]'
    assert jsonutil.parse_json_lenient(s) == [{"raw": "x", "type": "y"}]


def test_parse_json_lenient_empty_raises():
    with pytest.raises(ValueError):
        jsonutil.parse_json_lenient("   ")
