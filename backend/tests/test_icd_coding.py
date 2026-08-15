#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Test ICD coding with SSE stream"""
import json
import requests
import time
import sys

# 设置UTF-8编码
if sys.platform == 'win32':
    import io
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8')

session_id = "a2d33f41-deb5-4259-ad0a-345b22dafb96"
ehr_text = """主诉：左膝疼痛、屈伸不利半年余，加重一周。现病史：患者近半年上下楼及久行后左膝酸痛明显，休息后可缓解，近一周出现偶发卡顿感，蹲起困难。既往未诉明显外伤史。查体：左膝轻度肿胀，内外侧关节间隙压痛，活动时可闻及摩擦音，浮髌试验阴性。辅助检查：膝关节片示关节间隙变窄、骨赘形成，关节腔内见小片状游离高密度影。处理：予止痛、护膝制动、功能锻炼指导，建议骨科随诊，必要时行关节镜进一步处理。"""

payload = {
    "session_id": session_id,
    "ehr_text": ehr_text
}

print("=" * 80)
print("开始ICD编码测试")
print("=" * 80)
print(f"\n会话ID: {session_id}")
print(f"\n病历文本长度: {len(ehr_text)} 字符")
print("\n" + "=" * 80)
print("发送请求到: http://localhost:8000/api/chat/stream")
print("=" * 80 + "\n")

start_time = time.time()

try:
    response = requests.post(
        "http://localhost:8000/api/chat/stream",
        json=payload,
        headers={"Content-Type": "application/json"},
        stream=True,
        timeout=300
    )
    
    if response.status_code != 200:
        print(f"❌ 错误: HTTP {response.status_code}")
        print(response.text)
        exit(1)
    
    entities = []
    candidates = []
    final_codes = []
    explanation_parts = []
    current_step = None
    
    print("\n[接收SSE流...]\n")
    
    for line in response.iter_lines():
        if not line:
            continue
        
        line = line.decode('utf-8')
        
        if line.startswith('event:'):
            event_type = line.split(':', 1)[1].strip()
            continue
        
        if line.startswith('data:'):
            data_str = line.split(':', 1)[1].strip()
            try:
                data = json.loads(data_str)
                
                # 处理step事件
                if 'node' in data and 'status' in data:
                    node = data['node']
                    status = data['status']
                    if status == 'running':
                        current_step = node
                        print(f">> {node} 开始...")
                    elif status == 'done':
                        print(f"[OK] {node} 完成")
                
                # 处理entities事件
                elif 'items' in data and isinstance(data['items'], list):
                    entities = data['items']
                    print(f"   [实体] 提取实体数: {len(entities)}")
                    for ent in entities[:5]:
                        print(f"      - {ent.get('raw', '')} ({ent.get('type', '')})")
                    if len(entities) > 5:
                        print(f"      ... 等 {len(entities)} 个实体")
                
                # 处理candidate事件
                elif 'code' in data and 'name' in data and 'score' in data:
                    candidates.append(data)
                    if len(candidates) <= 3 or len(candidates) % 5 == 0:
                        print(f"   [候选] {data['code']} - {data['name']}")
                
                # 处理token事件（explanation）
                elif 'text' in data:
                    text = data['text']
                    explanation_parts.append(text)
                    if len(explanation_parts) == 1:
                        print(f"\n[编码理由]:")
                    print(text, end='', flush=True)
                
                # 处理final事件
                elif 'codes' in data:
                    final_codes = data['codes']
                    print("\n\n" + "=" * 80)
                    print("[最终ICD-10编码结果]")
                    print("=" * 80)
                    for idx, code in enumerate(final_codes, 1):
                        print(f"\n{idx}. {code['code']} - {code['name']}")
                        print(f"   置信度: {code['confidence']:.2%}")
                        print(f"   理由: {code.get('reason', '')}")
                
            except json.JSONDecodeError:
                pass
    
    elapsed = time.time() - start_time
    
    print("\n" + "=" * 80)
    print("[测试完成统计]")
    print("=" * 80)
    print(f"[OK] 总耗时: {elapsed:.2f} 秒")
    print(f"[实体] 提取实体数: {len(entities)}")
    print(f"[候选] 候选编码数: {len(candidates)}")
    print(f"[结果] 最终编码数: {len(final_codes)}")
    
    if final_codes:
        print("\n[SUCCESS] ICD编码成功！")
        exit(0)
    else:
        print("\n[WARNING] 未生成最终编码")
        exit(1)
        
except requests.exceptions.Timeout:
    print("\n[ERROR] 请求超时")
    exit(1)
except Exception as e:
    print(f"\n[ERROR] 错误: {e}")
    import traceback
    traceback.print_exc()
    exit(1)
