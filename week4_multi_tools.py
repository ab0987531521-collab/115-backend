
import json
import os
import requests

API_URL = "https://integrate.api.nvidia.com/v1/chat/completions"
MODEL = "minimaxai/minimax-m3.1-flash"
MAX_STEPS = 6


# 工具一：HTTP GET
HTTP_GET_TOOL = {
    "type": "function",
    "function": {
        "name": "http_get",
        "description": "Fetch a URL with HTTP GET. Return status code and a short body summary.",
        "parameters": {
            "type": "object",
            "properties": {
                "url": {
                    "type": "string",
                    "description": "Absolute http(s) URL to fetch.",
                }
            },
            "required": ["url"],
        },
    },
}


# 工具二：讀取檔案
READ_FILE_SCHEMA = {
    "type": "function",
    "function": {
        "name": "read_file",
        "description": "Read a UTF-8 text file from the working directory. Return the first 200 characters.",
        "parameters": {
            "type": "object",
            "properties": {
                "path": {
                    "type": "string",
                    "description": "Path to the file, relative to the working directory.",
                }
            },
            "required": ["path"],
        },
    },
}


def http_get(url):
    resp = requests.get(url, timeout=10)

    return {
        "status_code": resp.status_code,
        "body_summary": resp.text[:120],
    }


def read_file(path):
    with open(path, encoding="utf-8") as handle:
        return {
            "path": path,
            "text": handle.read()[:200],
        }


# 工具註冊表：Schema + Handler
TOOLS = {
    "http_get": {
        "schema": HTTP_GET_TOOL,
        "handler": http_get,
    },
    "read_file": {
        "schema": READ_FILE_SCHEMA,
        "handler": read_file,
    },
}

TOOL_SCHEMAS = [tool["schema"] for tool in TOOLS.values()]


# 呼叫 NVIDIA API
def call_model(messages):
    api_key = os.environ["NVIDIA_API_KEY"]

    resp = requests.post(
        API_URL,
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
        json={
            "model": MODEL,
            "messages": messages,
            "tools": TOOL_SCHEMAS,
            "tool_choice": "auto",
            "max_tokens": 512,
            "temperature": 1,
            "top_p": 0.95,
        },
        timeout=60,
    )

    print("status:", resp.status_code)

    data = resp.json()

    if not resp.ok:
        print("error:", data.get("error", data))
        raise SystemExit(1)

    return data["choices"][0]["message"]


# 工具分派與錯誤處理
def dispatch(name, arguments):
    args = json.loads(arguments)

    if name not in TOOLS:
        return {
            "ok": False,
            "error": {
                "type": "unknown_tool",
                "message": f"Unknown tool: {name}",
            },
        }

    try:
        result = TOOLS[name]["handler"](**args)

        return {
            "ok": True,
            "result": result,
        }

    except Exception as exc:
        return {
            "ok": False,
            "error": {
                "type": type(exc).__name__,
                "message": str(exc),
            },
        }


# Agent Loop
def run(task):
    print("MAX_STEPS =", MAX_STEPS)

    messages = [
        {
            "role": "user",
            "content": task,
        }
    ]

    for step in range(MAX_STEPS):
        message = call_model(messages)

        messages.append(message)

        tool_calls = message.get("tool_calls")

        if not tool_calls:
            print("\n[final]")
            print(message.get("content"))
            return

        for tool_call in tool_calls:
            name = tool_call["function"]["name"]
            arguments = tool_call["function"]["arguments"]

            print(f"\n[tool_call] step={step + 1}")
            print("name:", name)
            print("arguments:", arguments)

            result = dispatch(name, arguments)

            print("[tool_result]")
            print(json.dumps(result, ensure_ascii=False))

            messages.append({
                "role": "tool",
                "tool_call_id": tool_call["id"],
                "content": json.dumps(result, ensure_ascii=False),
            })

    print("\n[limit] 已達到最大執行次數")


def main():
    run(
        "請先讀取不存在的 notes.txt；"
        "如果讀取失敗，就改用 http_get 抓取 https://example.com，"
        "最後說明兩次結果。"
    )


if __name__ == "__main__":
    main()
