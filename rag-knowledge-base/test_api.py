# -*- coding: utf-8 -*-
import json
from urllib.request import Request, urlopen
from urllib.error import HTTPError

# --------------------------
# 请把这里替换成你自己的API Key和模型名
# --------------------------
EMBEDDING_API_KEY =" ark-fe8cd988-3125-4045-b9b5-e378b7e9f587-ff6ef"
EMBEDDING_MODEL = "doubao-embedding-vision-251215"
EMBEDDING_URL = "https://ark.cn-beijing.volces.com/api/v3/embeddings/multimodal"

CHAT_API_KEY = "ark-723f0ed9-26b2-4412-8bd5-76cc5339f432-341dd"
CHAT_MODEL = "doubao-1-5-pro-32k"
CHAT_URL = "https://ark.cn-beijing.volces.com/api/v3/chat/completions"

def test_embedding():
    print("\n=== 测试嵌入模型 ===")
    payload = {
        "model": EMBEDDING_MODEL,
        "input": [{"type": "text", "text": "测试文本"}]
    }
    # 强制把payload转成UTF-8字节
    data = json.dumps(payload).encode("utf-8")
    req = Request(
        EMBEDDING_URL,
        data=data,
        headers={
            "Authorization": f"Bearer {EMBEDDING_API_KEY}",
            "Content-Type": "application/json; charset=utf-8"
        },
        method="POST"
    )
    try:
        with urlopen(req, timeout=30) as resp:
            print(f"✅ 嵌入模型请求成功，状态码: {resp.getcode()}")
            print(f"响应内容: {resp.read().decode('utf-8')}")
    except HTTPError as e:
        print(f"❌ 嵌入模型请求失败，状态码: {e.code}")
        print(f"错误响应: {e.read().decode('utf-8')}")
    except Exception as e:
        print(f"❌ 嵌入模型请求失败，错误类型: {type(e).__name__}, 错误信息: {str(e)}")

def test_chat():
    print("\n=== 测试对话模型 ===")
    payload = {
        "model": CHAT_MODEL,
        "messages": [{"role": "user", "content": "你好"}]
    }
    data = json.dumps(payload).encode("utf-8")
    req = Request(
        CHAT_URL,
        data=data,
        headers={
            "Authorization": f"Bearer {CHAT_API_KEY}",
            "Content-Type": "application/json; charset=utf-8"
        },
        method="POST"
    )
    try:
        with urlopen(req, timeout=30) as resp:
            print(f"✅ 对话模型请求成功，状态码: {resp.getcode()}")
            print(f"响应内容: {resp.read().decode('utf-8')}")
    except HTTPError as e:
        print(f"❌ 对话模型请求失败，状态码: {e.code}")
        print(f"错误响应: {e.read().decode('utf-8')}")
    except Exception as e:
        print(f"❌ 对话模型请求失败，错误类型: {type(e).__name__}, 错误信息: {str(e)}")

if __name__ == "__main__":
    test_embedding()
    test_chat()