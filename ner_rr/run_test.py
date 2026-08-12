#!/usr/bin/env python3
"""NRE 模块独立测试脚本"""
import sys
import os
import json

# 添加当前目录到路径
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

def main():
    try:
        print("正在导入 NRE 模块...")
        from NRE import extract_entities_with_negated, json_default
        print("NRE 模块导入成功！")
        
        # 测试文本
        test_text = "患者有高血压病史10年，平时服用硝苯地平控制血压。"
        print(f"\n测试文本: {test_text}")
        print("=" * 60)
        
        print("正在执行实体抽取...")
        # 执行实体抽取
        ner_items, negated_entities = extract_entities_with_negated(test_text)
        
        # 格式化输出
        result = {
            "entity_count": len(ner_items),
            "ner_items": ner_items,
            "negated_entities": negated_entities,
        }
        
        print("实体抽取完成！")
        print("=" * 60)
        print("结果:")
        print(json.dumps(result, ensure_ascii=False, indent=2, default=json_default))
        print("=" * 60)
        print("✅ 测试成功！NRE 模块工作正常。")
        
        return 0
        
    except Exception as e:
        print(f"❌ 测试失败: {e}")
        import traceback
        traceback.print_exc()
        return 1

if __name__ == "__main__":
    sys.exit(main())