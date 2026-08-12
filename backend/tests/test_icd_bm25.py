from __future__ import annotations

import csv
import os
from pathlib import Path
from typing import Any

import pytest

from app.services import icd_catalog


def _write_icd_csv(path: Path, rows: list[tuple[str, str]]) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["疾病诊断编码", "疾病名称"])
        writer.writerows(rows)


@pytest.fixture
def use_icd_csv(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    def install(rows: list[tuple[str, str]], filename: str = "icd10.csv") -> Path:
        path = tmp_path / filename
        _write_icd_csv(path, rows)
        monkeypatch.setattr(icd_catalog, "icd_csv_path", lambda: path)
        return path

    return install


def _search(entities: list[dict[str, Any]], **overrides: Any) -> list[dict[str, Any]]:
    options: dict[str, Any] = {
        "max_total": 24,
        "per_entity_cap": 14,
        "min_bm25_score": 0.0,
        "min_relative_score": 0.0,
        "raw_weight": 0.9,
        "dis_weight": 1.3,
        "sym_weight": 1.0,
        "entity_rrf_k": 60,
    }
    options.update(overrides)
    return icd_catalog.search_icd_entities(entities, **options)


def _entity(text: str, entity_type: str = "dis", *, raw: str | None = None) -> dict[str, str]:
    return {
        "raw": text if raw is None else raw,
        "normalized": text,
        "type": entity_type,
    }


def test_searches_disease_name_only_and_returns_compatible_candidate_shape(use_icd_csv) -> None:
    use_icd_csv(
        [
            ("Y85.900", "运输事故的后遗症，其他和未特指的"),
            ("Y85.800", "其他运输事故的后遗症"),
            ("T90.900", "头部损伤后遗症"),
            ("A00.900", "霍乱"),
        ]
    )

    rows = _search([_entity("运输事故的后遗症，其他和未特指的")])

    assert rows[0]["code"] == "Y85.900"
    assert rows[0]["name"] == "运输事故的后遗症，其他和未特指的"
    assert 0.0 <= rows[0]["score"] <= 1.0
    assert rows[0]["bm25_raw_score"] > 0.0
    assert {
        "entity",
        "code",
        "name",
        "score",
        "bm25_raw_score",
        "match_query",
        "match_weight",
        "match_reason",
        "hit_paths",
    } <= rows[0].keys()

    # ICD code is metadata. It must not be added to the BM25 document text.
    assert _search([_entity("Y85.900")], min_bm25_score=1e-9) == []


def test_absolute_and_query_relative_thresholds_drop_low_bm25_hits(use_icd_csv) -> None:
    use_icd_csv(
        [
            ("J20.900", "急性支气管炎"),
            ("J20.901", "急性支气管炎并发肺部感染"),
            ("J42.900", "慢性支气管炎"),
            ("J47.900", "支气管扩张"),
            ("K29.700", "胃炎"),
            ("E11.900", "2型糖尿病"),
        ]
    )
    query = [_entity("急性支气管炎")]
    baseline = _search(query)
    by_code = {row["code"]: row for row in baseline}

    top_score = float(by_code["J20.900"]["bm25_raw_score"])
    lower_score = float(by_code["J20.901"]["bm25_raw_score"])
    assert top_score > lower_score > 0.0

    absolute_floor = (top_score + lower_score) / 2.0
    absolute_filtered = _search(query, min_bm25_score=absolute_floor)
    absolute_codes = {row["code"] for row in absolute_filtered}
    assert "J20.900" in absolute_codes
    assert "J20.901" not in absolute_codes

    relative_floor = (1.0 + lower_score / top_score) / 2.0
    relative_filtered = _search(query, min_relative_score=relative_floor)
    relative_codes = {row["code"] for row in relative_filtered}
    assert "J20.900" in relative_codes
    assert "J20.901" not in relative_codes

    # A query whose own top hit is below the absolute floor returns nothing;
    # relative score 1.0 must not force a low-quality top hit through.
    assert _search(query, min_bm25_score=top_score + 1e-6) == []


def test_chinese_lexically_closest_disease_ranks_first(use_icd_csv) -> None:
    use_icd_csv(
        [
            ("E11.900", "2型糖尿病"),
            ("E11.210", "2型糖尿病伴糖尿病肾病"),
            ("E10.900", "1型糖尿病"),
            ("O24.419", "妊娠期糖尿病"),
            ("E03.900", "甲状腺功能减退症"),
        ]
    )

    rows = _search([_entity("2型糖尿病")])
    codes = [row["code"] for row in rows]

    assert codes[0] == "E11.900"
    assert codes.index("E11.210") < codes.index("E10.900")
    assert float(rows[0]["bm25_raw_score"]) > next(
        float(row["bm25_raw_score"]) for row in rows if row["code"] == "E10.900"
    )


@pytest.mark.parametrize("entity_type", ["dis", "disease", "sym", "symptom"])
def test_accepts_supported_entity_type_aliases(use_icd_csv, entity_type: str) -> None:
    use_icd_csv(
        [
            ("R07.400", "胸痛"),
            ("R10.400", "腹痛"),
            ("R51.900", "头痛"),
            ("A00.900", "霍乱"),
        ],
        filename=f"{entity_type}.csv",
    )

    rows = _search([_entity("胸痛", entity_type)])

    assert rows[0]["code"] == "R07.400"


def test_searches_raw_variant_and_ignores_unsupported_entity_types(use_icd_csv) -> None:
    use_icd_csv(
        [
            ("E05.900", "甲状腺功能亢进症"),
            ("E03.900", "甲状腺功能减退症"),
            ("E04.900", "非毒性甲状腺肿"),
            ("A00.900", "霍乱"),
        ]
    )
    raw_only_match = {
        "raw": "甲状腺功能亢进症",
        "normalized": "无关标准化词",
        "type": "dis",
    }

    assert _search([raw_only_match])[0]["code"] == "E05.900"
    assert _search([raw_only_match], raw_weight=0.0) == []
    assert _search([_entity("甲状腺功能亢进症", "procedure")]) == []


def test_empty_or_blank_entity_queries_return_empty(use_icd_csv) -> None:
    use_icd_csv([("E11.900", "2型糖尿病"), ("I10.x00", "高血压")])

    assert _search([]) == []
    assert _search([{"raw": " ", "normalized": "", "type": "dis"}]) == []


def test_same_disease_name_keeps_every_exact_extension_code(use_icd_csv) -> None:
    use_icd_csv(
        [
            ("M01.000", "结核性关节炎"),
            ("M01.001", "结核性关节炎"),
            ("M06.900", "类风湿关节炎"),
            ("M19.900", "骨关节炎"),
            ("A00.900", "霍乱"),
        ]
    )

    rows = _search([_entity("结核性关节炎")])
    exact_codes = {row["code"] for row in rows if row["name"] == "结核性关节炎"}

    assert exact_codes == {"M01.000", "M01.001"}


def test_bm25_index_cache_isolated_by_csv_path_and_invalidated_by_mtime(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    first = tmp_path / "first.csv"
    second = tmp_path / "second.csv"
    common_tail = [
        ("A00.900", "霍乱"),
        ("E11.900", "2型糖尿病"),
        ("I10.x00", "高血压"),
    ]
    _write_icd_csv(first, [("E05.901", "甲状腺功能亢进症"), *common_tail])
    _write_icd_csv(second, [("E05.902", "甲状腺功能亢进症"), *common_tail])
    selected = {"path": first}
    monkeypatch.setattr(icd_catalog, "icd_csv_path", lambda: selected["path"])

    query = [_entity("甲状腺功能亢进症")]
    assert _search(query)[0]["code"] == "E05.901"

    selected["path"] = second
    assert _search(query)[0]["code"] == "E05.902"

    old_stat = second.stat()
    _write_icd_csv(second, [("E05.903", "甲状腺功能亢进症"), *common_tail])
    rewritten_stat = second.stat()
    bumped_mtime = max(old_stat.st_mtime_ns, rewritten_stat.st_mtime_ns) + 2_000_000_000
    os.utime(second, ns=(bumped_mtime, bumped_mtime))

    assert second.stat().st_size == old_stat.st_size
    assert second.stat().st_mtime_ns != old_stat.st_mtime_ns
    assert _search(query)[0]["code"] == "E05.903"


def test_dis_weight_can_prioritize_disease_entities_over_symptoms(use_icd_csv) -> None:
    use_icd_csv(
        [
            ("E06.900", "甲状腺炎"),
            ("J40.x00", "支气管炎"),
            ("K29.700", "胃炎"),
            ("N30.900", "膀胱炎"),
            ("A00.900", "霍乱"),
        ]
    )
    entities = [_entity("甲状腺炎", "disease"), _entity("支气管炎", "symptom")]

    rows = _search(entities, dis_weight=2.0, sym_weight=1.0, entity_rrf_k=60)

    assert rows[0]["code"] == "E06.900"


@pytest.mark.parametrize(
    ("corpus", "expected_codes"),
    [
        ([('A00.900', '霍乱')], {"A00.900"}),
        (
            [('A00.900', '霍乱'), ('I10.x00', '高血压')],
            {"A00.900"},
        ),
        (
            [('A00.900', '霍乱'), ('A00.901', '霍乱')],
            {"A00.900", "A00.901"},
        ),
    ],
)
def test_exact_name_survives_non_positive_bm25_idf_in_tiny_corpus(
    use_icd_csv,
    corpus: list[tuple[str, str]],
    expected_codes: set[str],
) -> None:
    """Exact lookup is authoritative even when rank-bm25 yields zero/negative IDF."""

    use_icd_csv(corpus)

    rows = _search([_entity("霍乱")])
    exact_rows = [row for row in rows if row["name"] == "霍乱"]

    assert {row["code"] for row in exact_rows} == expected_codes
    assert all("bm25_raw_score" in row for row in exact_rows)


def test_catalog_with_only_blank_disease_names_returns_empty_without_error(use_icd_csv) -> None:
    use_icd_csv([("EMPTY.001", ""), ("EMPTY.002", "   ")])

    assert _search([_entity("霍乱")]) == []


def test_repeated_normalized_concept_groups_raw_variants_without_double_counting(
    use_icd_csv,
) -> None:
    use_icd_csv(
        [
            ("N00.001", "标准病名"),
            ("N00.002", "甲别名"),
            ("N00.003", "乙别名"),
            ("A00.900", "霍乱"),
            ("E11.900", "2型糖尿病"),
            ("I10.x00", "高血压"),
            ("J18.900", "肺炎"),
            ("K29.700", "胃炎"),
        ]
    )
    first_mention = {"raw": "甲别名", "normalized": "标准病名", "type": "dis"}
    second_mention = {"raw": "乙别名", "normalized": "标准病名", "type": "disease"}

    single_rows = _search([first_mention])
    repeated_rows = _search([first_mention, second_mention])
    single = {row["code"]: row for row in single_rows}
    repeated = {row["code"]: row for row in repeated_rows}

    # Both records describe one standardized concept. Adding a second raw alias
    # must not repeat the normalized contribution or dilute the first raw alias.
    assert repeated["N00.001"]["score"] == pytest.approx(single["N00.001"]["score"])
    assert repeated["N00.001"]["hit_paths"] == single["N00.001"]["hit_paths"]
    assert repeated["N00.002"]["score"] == pytest.approx(single["N00.002"]["score"])
    assert "N00.003" in repeated


def test_exact_same_name_codes_are_adjacent_with_identical_scores(use_icd_csv) -> None:
    use_icd_csv(
        [
            ("M01.000", "结核性关节炎"),
            ("M01.001", "结核性关节炎"),
            ("M06.900", "类风湿关节炎"),
            ("M19.900", "骨关节炎"),
            ("A00.900", "霍乱"),
            ("E11.900", "2型糖尿病"),
        ]
    )

    rows = _search([_entity("结核性关节炎")])
    exact_positions = [
        index for index, row in enumerate(rows) if row["name"] == "结核性关节炎"
    ]
    exact_rows = [rows[index] for index in exact_positions]

    assert len(exact_rows) == 2
    assert exact_positions[1] == exact_positions[0] + 1
    assert exact_rows[0]["score"] == exact_rows[1]["score"]
    assert exact_rows[0]["bm25_raw_score"] == exact_rows[1]["bm25_raw_score"]
