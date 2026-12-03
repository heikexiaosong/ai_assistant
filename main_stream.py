import asyncio
import json
import os
import shlex
from contextlib import AsyncExitStack

from dotenv import load_dotenv
from mcp import ClientSession, StdioServerParameters
from mcp.client.sse import sse_client
from mcp.client.stdio import stdio_client
from openai import AsyncOpenAI

# 1. 从同级目录的 .env 文件加载环境变量（override=True 确保 .env 优先于系统环境变量）
load_dotenv(override=True)

# 2. 读取配置（找不到 Key 时直接报错提醒）
api_key = os.getenv("ZHIPU_API_KEY")
if not api_key:
    raise ValueError("未读取到 ZHIPU_API_KEY，请检查 .env 文件是否存在及配置是否正确。")

base_url = os.getenv("GLM_BASE_URL", "https://open.bigmodel.cn/api/paas/v4/")
model_name = os.getenv("GLM_MODEL", "glm-5.3-flash")

# 3. 外部 MCP Server 配置：
#    - SSE 模式:   设置 MCP_SERVER_URL
#    - stdio 模式: 设置 MCP_SERVER_COMMAND / MCP_SERVER_ARGS，或配置 TAPD_ACCESS_TOKEN 启用 mcp-server-tapd
mcp_server_url = os.getenv("MCP_SERVER_URL", "").strip()
mcp_server_command = os.getenv("MCP_SERVER_COMMAND", "").strip()
mcp_server_args = os.getenv("MCP_SERVER_ARGS", "").strip()
zfs_login_key = os.getenv("ZFS_LOGIN_KEY", "").strip()
zfs_password = os.getenv("ZFS_PASSWORD", "").strip()
tapd_api_base_url = os.getenv("TAPD_API_BASE_URL", "").strip()

client = AsyncOpenAI(api_key=api_key, base_url=base_url)


async def _register_session(
    stack: AsyncExitStack,
    read_stream,
    write_stream,
    label: str,
    tool_sessions: dict[str, ClientSession],
    openai_tools: list,
):
    session = await stack.enter_async_context(ClientSession(read_stream, write_stream))
    await session.initialize()
    tools_resp = await session.list_tools()
    loaded = []
    for tool in tools_resp.tools:
        tool_sessions[tool.name] = session
        openai_tools.append({
            "type": "function",
            "function": {
                "name": tool.name,
                "description": tool.description or "",
                "parameters": tool.input_schema or {"type": "object", "properties": {}},
            },
        })
        loaded.append(tool.name)
    print(f"[MCP:{label}] 已加载 {len(loaded)} 个工具: {loaded}")


async def connect_mcp(stack: AsyncExitStack):
    """连接所有已配置的外部 MCP Server，返回 (tool_sessions, openai_tools)。"""
    tool_sessions: dict[str, ClientSession] = {}
    openai_tools: list = []

    if mcp_server_url:
        headers = {}
        if zfs_login_key:
            headers["X-Zfs-Login-Key"] = zfs_login_key
        if zfs_password:
            headers["X-Zfs-Login-Password"] = zfs_password
        read_stream, write_stream = await stack.enter_async_context(
            sse_client(mcp_server_url, headers=headers or None)
        )
        print(f"[MCP] 已通过 SSE 连接: {mcp_server_url}")
        await _register_session(stack, read_stream, write_stream, "sse", tool_sessions, openai_tools)

    if mcp_server_command:
        args = shlex.split(mcp_server_args) if mcp_server_args else []
        params = StdioServerParameters(command=mcp_server_command, args=args)
        read_stream, write_stream = await stack.enter_async_context(stdio_client(params))
        print(f"[MCP] 已通过 stdio 启动: {mcp_server_command} {' '.join(args)}")
        await _register_session(stack, read_stream, write_stream, "stdio", tool_sessions, openai_tools)

    if tapd_api_base_url:
        try:
            tapd_env = {
                **os.environ,
                "TAPD_API_BASE_URL": os.getenv("TAPD_API_BASE_URL", "https://api.tapd.cn"),
                "TAPD_BASE_URL": os.getenv("TAPD_BASE_URL", "https://www.tapd.cn"),
                "BOT_URL": os.getenv("BOT_URL", ""),
            }
            print(tapd_env)
            params = StdioServerParameters(
                command="uvx",
                args=["--python", "3.13", "mcp-server-tapd"],
                env=tapd_env,
            )
            read_stream, write_stream = await stack.enter_async_context(stdio_client(params))
            print("[MCP] 已通过 stdio 启动: mcp-server-tapd")
            await _register_session(stack, read_stream, write_stream, "tapd", tool_sessions, openai_tools)
        except Exception as e:
            print(f"[MCP:tapd] 连接失败，已跳过 ({type(e).__name__}: {e})")

    if not openai_tools:
        print("[MCP] 未配置任何外部 MCP Server，仅使用纯对话模式。")

    return tool_sessions, openai_tools


def format_mcp_result(result) -> str:
    """将 MCP call_tool 返回的 content 列表转为字符串。"""
    if not result.content:
        return ""
    parts = []
    for item in result.content:
        text = getattr(item, "text", None)
        parts.append(text if text is not None else str(item))
    return "\n".join(parts)


async def stream_chat_turn(messages: list, tool_sessions: dict[str, ClientSession], tools: list):
    """执行一轮流式对话，自动处理 MCP 工具调用循环。"""
    while True:
        kwargs = {
            "model": model_name,
            "messages": messages,
            "stream": True,
            "extra_body": {"thinking": {"type": "disabled"}},
        }
        if tools:
            kwargs["tools"] = tools

        stream = await client.chat.completions.create(**kwargs)

        print("AI: ", end="", flush=True)
        content_parts = []
        tool_calls_map = {}

        async for chunk in stream:
            if not chunk.choices:
                continue
            choice = chunk.choices[0]
            delta = choice.delta

            if delta.content:
                print(delta.content, end="", flush=True)
                content_parts.append(delta.content)

            if delta.tool_calls:
                for tc in delta.tool_calls:
                    entry = tool_calls_map.setdefault(
                        tc.index,
                        {"id": "", "type": "function", "function": {"name": "", "arguments": ""}},
                    )
                    if tc.id:
                        entry["id"] = tc.id
                    if tc.function:
                        if tc.function.name:
                            entry["function"]["name"] += tc.function.name
                        if tc.function.arguments:
                            entry["function"]["arguments"] += tc.function.arguments

            if choice.finish_reason == "stop" and chunk.usage:
                print(
                    f"\n[token消耗]输入: {chunk.usage.prompt_tokens}; "
                    f"输出: {chunk.usage.completion_tokens}; "
                    f"总计消耗: {chunk.usage.total_tokens}"
                )

        if not tool_calls_map:
            reply = "".join(content_parts)
            messages.append({"role": "assistant", "content": reply})
            break

        # 处理模型发起的 MCP 工具调用
        tool_calls = [tool_calls_map[i] for i in sorted(tool_calls_map)]
        messages.append({"role": "assistant", "content": "".join(content_parts) or None, "tool_calls": tool_calls})

        for tc in tool_calls:
            fn_name = tc["function"]["name"]
            raw_args = tc["function"]["arguments"] or "{}"
            fn_args = json.loads(raw_args)
            print(f"\n[MCP] 调用工具 {fn_name}({fn_args})")

            session = tool_sessions.get(fn_name)
            if session is None:
                tool_output = f"错误: 未找到工具 {fn_name} 对应的 MCP 会话"
            else:
                result = await session.call_tool(fn_name, fn_args)
                tool_output = format_mcp_result(result)

            print(f"[MCP] 工具返回: {tool_output[:200]}{'...' if len(tool_output) > 200 else ''}")
            messages.append({
                "role": "tool",
                "tool_call_id": tc["id"],
                "content": tool_output,
            })


async def main():
    messages = [
        {"role": "system", "content": "你是一个简洁、高效的个人 AI 助手。"}
    ]

    async with AsyncExitStack() as stack:
        tool_sessions, tools = await connect_mcp(stack)
        print(f"助手已启动 (当前模型: {model_name})，输入 exit 退出。")

        while True:
            user_input = (await asyncio.to_thread(input, "\nsong: ")).strip()
            if not user_input:
                continue
            if user_input.lower() in ("exit", "quit", "q"):
                break

            messages.append({"role": "user", "content": user_input})
            await stream_chat_turn(messages, tool_sessions, tools)


if __name__ == "__main__":
    asyncio.run(main())
