import requests
import json

# 测试健康检查
try:
    health_response = requests.get("http://127.0.0.1:8002/health")
    print(f"健康检查: {health_response.status_code}")
    print(f"响应: {health_response.text}")
except Exception as e:
    print(f"健康检查失败: {e}")

# 测试实体抽取
test_text = "患者3天前无明显诱因出现胸闷、气短，活动后明显，休息后可缓解。既往有高血压病史10年。"
try:
    extract_response = requests.post(
        "http://127.0.0.1:8002/extract",
        json={"text": test_text},
        headers={"Content-Type": "application/json"}
    )
    print(f"\n实体抽取状态码: {extract_response.status_code}")
    print(f"响应内容:")
    print(json.dumps(extract_response.json(), ensure_ascii=False, indent=2))
except Exception as e:
    print(f"实体抽取失败: {e}")