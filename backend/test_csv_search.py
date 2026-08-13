#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""测试CSV搜索功能"""

from app.services.icd import icd_catalog

# 测试查询
test_queries = [
    ("膝关节骨关节炎", 1.5),
    ("膝痛", 1.0),
    ("关节间隙变窄", 1.0),
    ("骨赘形成", 1.0),
]

print("=" * 80)
print("测试ICD CSV搜索")
print("=" * 80)

# 加载CSV数据
rows = icd_catalog.active_rows()
print(f"\n✓ 已加载 {len(rows)} 条ICD编码数据")
print(f"CSV路径: {icd_catalog.icd_csv_path()}")

# 测试单查询
print("\n" + "=" * 80)
print("测试1：单查询 '膝关节骨关节炎'")
print("=" * 80)
result1 = icd_catalog.search_icd(["膝关节骨关节炎"], max_total=5)
for item in result1:
    print(f"  {item['code']} - {item['name']} (score: {item['score']})")

# 测试多查询加权
print("\n" + "=" * 80)
print("测试2：多查询加权")
print("=" * 80)
result2 = icd_catalog.search_icd_weighted(
    test_queries,
    max_total=10,
    per_query_cap=5,
    query_limit=10,
    hit_min_score=0.008,
    supplement_min_score=0.012,
)
print(f"\n✓ 召回 {len(result2)} 条候选编码：\n")
for item in result2:
    print(f"  {item['code']} - {item['name']}")
    print(f"    score: {item['score']}, query: {item.get('match_query', '')[:40]}")
    print()

# 测试评分函数
print("\n" + "=" * 80)
print("测试3：评分函数")
print("=" * 80)
test_row = {"code": "M17.900", "name": "膝关节病", "synonyms": "膝骨关节炎", "chapter": "肌肉骨骼"}
test_terms = ["膝关节病", "膝痛", "骨关节炎", "关节间隙变窄"]
for term in test_terms:
    score = icd_catalog.score_row(term, test_row)
    print(f"  '{term}' vs M17.900: {score:.4f}")

print("\n" + "=" * 80)
print("测试完成")
print("=" * 80)
