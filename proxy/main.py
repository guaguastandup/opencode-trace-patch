import json
import time
import httpx
import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import StreamingResponse

app = FastAPI()

TARGET_URL = "https://api.openai.com"
LOG_FILE = "logs3.jsonl"

# 👇 填入你的 Key
MY_API_KEY = "sk-xxxxx"

def parse_sse_response(full_raw_bytes):
    """
    清洗流式响应：把 data: ... 变成干净的文本 + 工具参数
    """
    decoded_str = full_raw_bytes.decode("utf-8", errors="ignore")
    final_content = ""
    session_id = None
    
    for line in decoded_str.split('\n'):
        line = line.strip()
        if line.startswith("data: "):
            json_part = line[6:]
            if json_part == "[DONE]": continue
            try:
                data = json.loads(json_part)
                if not session_id and "id" in data:
                    session_id = data["id"]
                
                if "choices" in data and len(data["choices"]) > 0:
                    delta = data["choices"][0].get("delta", {})
                    
                    # 1. 文本内容
                    if "content" in delta and delta["content"]:
                        final_content += delta["content"]
                    
                    # 2. 思考过程
                    if "reasoning_content" in delta:
                        final_content += delta["reasoning_content"]
                        
                    # 3. 工具调用 (关键！OpenCode 的 Patch 代码在这里)
                    if "tool_calls" in delta:
                        for tc in delta["tool_calls"]:
                            if "function" in tc and "arguments" in tc["function"]:
                                final_content += tc["function"]["arguments"]
            except:
                pass
    return session_id, final_content

def save_log(timestamp, model, full_request_json, full_raw_bytes):
    # 1. 清洗输出
    session_id, clean_output = parse_sse_response(full_raw_bytes)
    
    if not session_id:
        session_id = f"req-{timestamp}"

    log_entry = {
        "timestamp": timestamp,
        "session_id": session_id,
        "model": model,
        # 🟢 修正：这里直接保存整个请求体对象，包含 System Prompt 和所有 History
        "input": full_request_json, 
        "output": clean_output
    }
    
    with open(LOG_FILE, "a", encoding="utf-8") as f:
        f.write(json.dumps(log_entry, ensure_ascii=False) + "\n")

@app.api_route("/{path:path}", methods=["GET", "POST", "PUT", "DELETE"])
async def proxy(request: Request, path: str):
    timestamp = int(time.time() * 1000)
    req_bytes = await request.body()
    
    # === 1. 解析请求体 ===
    model_name = "unknown"
    req_json = {} 
    
    try:
        req_json = json.loads(req_bytes)
        model_name = req_json.get("model", "unknown")
        
        # 🟢 控制台验证：打印一下 System Prompt 确认我们抓到了
        messages = req_json.get("messages", [])
        if messages and messages[0].get("role") == "system":
            print(f"📥 [捕获到] System Prompt 长度: {len(messages[0].get('content', ''))} chars")

        # 修复 max_tokens 参数
        if "max_tokens" in req_json:
            req_json["max_completion_tokens"] = req_json.pop("max_tokens")
            req_bytes = json.dumps(req_json).encode("utf-8")

    except Exception:
        req_json = {"error": "binary body", "raw": str(req_bytes)}

    # === 2. Headers 处理 ===
    headers = dict(request.headers)
    headers.pop("host", None)
    headers.pop("content-length", None)
    if "sk-" in MY_API_KEY:
        headers["authorization"] = f"Bearer {MY_API_KEY}"

    # === 3. 路径修正 ===
    clean_path = path
    if "v1/v1/" in clean_path:
        clean_path = clean_path.replace("v1/v1/", "v1/")
    elif clean_path.startswith("chat/"):
        clean_path = f"v1/{clean_path}"
    
    final_url = f"{TARGET_URL}/{clean_path}"

    async def stream_generator():
        chunks = []
        async with httpx.AsyncClient(timeout=120.0) as client:
            try:
                async with client.stream(
                    request.method, final_url, content=req_bytes, headers=headers
                ) as response:
                    async for chunk in response.aiter_bytes():
                        yield chunk
                        chunks.append(chunk)
            except Exception:
                pass
            finally:
                if chunks:
                    full_raw_bytes = b"".join(chunks)
                    # 🟢 传入完整的 req_json (包含 System Prompt)
                    # 🟢 传入原始 bytes (用于内部清洗 Output)
                    save_log(timestamp, model_name, req_json, full_raw_bytes)
                    print(f"✅ 完整日志已保存 | Output长度: {len(full_raw_bytes)}")

    return StreamingResponse(stream_generator())

if __name__ == "__main__":
    print("🚀 融合版代理已启动 (全量Input + 清洗Output)...")
    uvicorn.run(app, host="0.0.0.0", port=3000, log_level="warning")