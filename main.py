import os
from dotenv import load_dotenv
from openai import OpenAI
import datetime

# 1. 从同级目录的 .env 文件加载环境变量
load_dotenv()

# 2. 读取配置（找不到 Key 时直接报错提醒）
api_key = os.getenv("ZHIPU_API_KEY")
if not api_key:
    raise ValueError("未读取到 ZHIPU_API_KEY，请检查 .env 文件是否存在及配置是否正确。")

base_url = os.getenv("GLM_BASE_URL", "https://open.bigmodel.cn/api/paas/v4/")
model_name = os.getenv("GLM_MODEL", "glm-5.3-flash")

client = OpenAI(api_key=api_key, base_url=base_url)
messages = [
    {"role": "system", "content": "你是一个简洁、高效的个人 AI 助手。"}
]


# 定义一个工具
def get_current_time():
    return datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")


tools = [
    {
        "type": "function",
        "function": {
            "name": "get_current_time",
            "description": "获取当前的本地日期和时间",
            "parameters": {"type": "object", "properties": {}}
        }
    }
]

print(f"助手已启动 (当前模型: {model_name})，输入 exit 退出。")
while True:
    user_input = input("\nsong: ").strip()
    if not user_input:
        continue

    if user_input.lower() in ('exit', 'quit', 'q'):
        break

    messages.append({"role": "user", "content": user_input})
    message = client.chat.completions.create(
        model=model_name,
        messages=messages,
        tools=tools
    ).choices[0].message
    print("[{}]resp: {}".format(type(message), message))

    if message.tool_calls:
        # 3. 如果触发了工具调用，执行本地函数并把结果喂回给模型
        for call in message.tool_calls:
            function = call.function
            print("[{}]开始执行函数: {}".format(type(call), function))
            if function.name == "get_current_time":
                result_call = get_current_time()
                print("result_call: {}".format(result_call))
                messages.append({
                    "role": "tool",
                    "tool_call_id": call.id,
                    "content": result_call
                })

                # 拿着工具返回值 继续调用AI
                message = client.chat.completions.create(
                    model=model_name,
                    messages=messages,
                    tools=tools
                ).choices[0].message


    reply = message.content
    print(f"AI: {reply}")

    messages.append({"role": "assistant", "content": reply})
