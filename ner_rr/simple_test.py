#!/usr/bin/env python3
"""简单的 NRE 测试脚本"""
import sys
import os
import json

# 添加当前目录到路径
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

try:
    from NRE import extract_entities_with_negated, json_default
    
    # 测试文本
    test_text = "患者3天前无明显诱因出现胸闷、气短，活动后明显，休息后可缓解。既往有高血压病史10年。"
    
    print(f"测试文本: {test_text}")
    print("=" * 60)
    
    # 执行实体抽取
    ner_items, negated_entities = extract_entities_with_negated(test_text)
    
    # 格式化输出
    result = {
        "entity_count": len(ner_items),
        "ner_items": ner_items,
        "negated_entities": negated_entities,
    }
    
    print(json.dumps(result, ensure_ascii=False, indent=2, default=json_default))
    print("=" * 60)
    print("测试成功！")
    
except Exception as e:
    print(f"测试失败: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)