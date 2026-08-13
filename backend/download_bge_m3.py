#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Download BGE-M3 model to custom location"""

import os
from huggingface_hub import snapshot_download

# 设置下载路径
model_name = "BAAI/bge-m3"
local_dir = "E:/agent/model/bge-m3-model"

print(f"开始下载模型: {model_name}")
print(f"目标路径: {local_dir}")
print("=" * 80)

try:
    # 下载模型到指定目录
    snapshot_download(
        repo_id=model_name,
        local_dir=local_dir,
        local_dir_use_symlinks=False,  # Windows不使用符号链接
        resume_download=True,  # 支持断点续传
    )
    
    print("\n" + "=" * 80)
    print("✅ 模型下载完成！")
    print(f"保存路径: {local_dir}")
    print("=" * 80)
    
except Exception as e:
    print(f"\n❌ 下载失败: {e}")
    exit(1)
