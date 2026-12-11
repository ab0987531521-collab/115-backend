import json
import os
import requests

API_URL = "https://integrate.api.nvidia.com/v1/chat/completions"
MODEL = "minimaxai/minimax-m3.1-flash"
MAX_STEPS = 5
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
            "tools": [HTTP_GET_TOOL],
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
def http_get(url):
    resp = requests.get(url, timeout=10)

    return {
        "status_code": resp.status_code,
        "body_summary": resp.text[:120],
    }


def dispatch(name, arguments):
    if name != "http_get":
        raise ValueError(f"unknown tool: {name}")

    args = json.loads(arguments)

    return http_get(args["url"])
def run(task):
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
        "請依序抓取 https://example.com 和 https://example.org，"
        "並分別簡單介紹這兩個網站。"
    )


if __name__ == "__main__":
    main()