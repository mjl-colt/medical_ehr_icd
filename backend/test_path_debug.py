#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""调试路径"""

from pathlib import Path

# 模拟 icd_catalog.py 中的路径计算
file_path = Path("e:/Agent/medical_ehr_icd/backend/app/services/icd/icd_catalog.py")
_BACKEND_ROOT = file_path.resolve().parents[2]

print(f"file_path: {file_path}")
print(f"_BACKEND_ROOT (parents[2]): {_BACKEND_ROOT}")
print()

# 测试不同配置
configs = [
    "",
    "app/data/icd10.csv",
    "data/icd10.csv",
    "e:/Agent/medical_ehr_icd/backend/app/data/icd10.csv"
]

for custom in configs:
    print(f"\n配置: '{custom}'")
    if custom:
        p = Path(custom)
        if not p.is_absolute():
            p = _BACKEND_ROOT / p
            print(f"  相对路径拼接: {p}")
            print(f"  文件存在: {p.exists()}")
        else:
            print(f"  绝对路径: {p}")
            print(f"  文件存在: {p.exists()}")
    else:
        full = _BACKEND_ROOT / "app" / "data" / "icd10.csv"
        print(f"  默认路径: {full}")
        print(f"  文件存在: {full.exists()}")
