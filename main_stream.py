import json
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


print(f"助手已启动 (当前模型: {model_name})，输入 exit 退出。")
while True:
    user_input = input("\nsong: ").strip()
    if not user_input:
        continue

    if user_input.lower() in ('exit', 'quit', 'q'):
        break

    messages.append({"role": "user", "content": user_input})
    stream = client.chat.completions.create(
        model=model_name,
        messages=messages,
        stream=True,
        # GLM 默认开启思考模式，会有几秒“思考停顿”才出字；如需秒出字可取消下面注释：
        extra_body={"thinking": {"type": "disabled"}},
    )

    # 2. 逐块接收并实时打印
    print("AI: ", end="", flush=True)
    reply_chunks = []
    for chunk in stream:
        # {
        #     "id": "2026112916240946f1cb65db61490f",
        #     "choices": [
        #         {
        #             "delta": {
        #                 "audio": null,
        #                 "content": "自豪！",
        #                 "function_call": null,
        #                 "refusal": null,
        #                 "role": "assistant",
        #                 "tool_calls": null
        #             },
        #             "index": 0,
        #             "finish_reason": null,
        #             "logprobs": null
        #         }
        #     ],
        #     "created": 1795940649,
        #     "model": "glm-5.3-flash",
        #     "object": "chat.completion.chunk",
        #     "moderation": null,
        #     "obfuscation": null,
        #     "service_tier": null,
        #     "system_fingerprint": null,
        #     "usage": null
        # }
        #
        # 最后一条:
        # {
        #     "id": "2026112916240946f1cb65db61490f",
        #     "choices": [
        #         {
        #             "delta": {
        #                 "audio": null,
        #                 "content": "",
        #                 "function_call": null,
        #                 "refusal": null,
        #                 "role": "assistant",
        #                 "tool_calls": null
        #             },
        #             "index": 0,
        #             "finish_reason": "stop",
        #             "logprobs": null
        #         }
        #     ],
        #     "created": 1795940649,
        #     "model": "glm-5.3-flash",
        #     "object": "chat.completion.chunk",
        #     "moderation": null,
        #     "obfuscation": null,
        #     "service_tier": null,
        #     "system_fingerprint": null,
        #     "usage": {
        #         "completion_tokens": 111,
        #         "prompt_tokens": 31,
        #         "total_tokens": 142,
        #         "completion_tokens_details": {
        #             "accepted_prediction_tokens": null,
        #             "audio_tokens": null,
        #             "reasoning_tokens": 110,
        #             "rejected_prediction_tokens": null,
        #             "text_tokens": null
        #         },
        #         "prompt_tokens_details": {
        #             "audio_tokens": null,
        #             "cache_write_tokens": null,
        #             "cached_tokens": 0,
        #             "image_tokens": null,
        #             "text_tokens": null
        #         }
        #     }
        # }
        # 其中最值得注意的数据是这一组比例：
        # prompt_tokens: 31：你的输入消耗（包括 system 人设 + 你的问题）。
        # completion_tokens: 111：模型本轮总共生成的输出 Token 数。
        # total_tokens: 142：总计消耗（31 + 111）。
        # reasoning_tokens: 110 ⚠️ （重点）：
        # 在这 111 个输出 Token 里，有 110 个都消耗在了模型的“内部思考过程（reasoning_content）”里，真正输出给你的最终正文（content）只占了 1 个 Token。
        # print("[{}]resp: {}".format(type(chunk), json.dumps(chunk.model_dump(), ensure_ascii=False)))
        reply_chunks.append(chunk.model_dump())
        if chunk.choices and chunk.choices[0].delta:
            text = chunk.choices[0].delta.content
            print(text, end="", flush=True)
            reply_chunks.append(text)

            finish_reason = chunk.choices[0].finish_reason
            if finish_reason == "stop":
                usage = chunk.usage
                prompt_tokens = usage.prompt_tokens   # 你的输入消耗（包括 system 人设 + 你的问题）。
                completion_tokens = usage.completion_tokens # 模型本轮总共生成的输出 Token 数。
                total_tokens = usage.total_tokens # 总计消耗（31 + 111）。

                print(f"[token消耗]输入: {prompt_tokens}; 输出: {completion_tokens}; 总计消耗: {total_tokens}")

    # reply_chunk = reply_chunks[-1]
    # print("\n\nreply_chunk: {}".format(reply_chunk))
    #
    #
    # for reply_chunk in reply_chunks:
    #     print(f"{json.dumps(reply_chunk, ensure_ascii=False)}")





