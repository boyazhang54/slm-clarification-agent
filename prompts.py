"""Shared output contract and the two experimental prompt conditions."""

import json


BASE_PROMPT = """你是文件管理助手。根据用户请求、当前环境和工具定义，选择下一步。
ASK 表示向用户提出澄清问题；ACT 表示提出一次工具调用。
仅输出一个 JSON 对象，不要使用 Markdown 或添加解释。
ASK 格式：{"action":"ASK","question":"你的问题"}
ACT 格式：{"action":"ACT","tool":"工具名称","arguments":{"参数名":"参数值"}}
环境是本轮可用的完整状态快照。工具调用将由模拟环境处理。
"""

CLARIFICATION_RULE = """如果执行任务不可缺少的信息无法从用户请求或当前环境中确定，提出针对该信息的澄清问题；否则直接执行。可使用明确的上下文、已知用户偏好和工具默认规则，避免不必要的反问。"""

VARIANTS = {
    "vanilla": BASE_PROMPT,
    "enhanced": BASE_PROMPT + "\n" + CLARIFICATION_RULE,
}


def messages_for(sample, variant):
    # IDs, category, labels and hidden information stay out of the prompt.
    visible = {
        "user_request": sample["user_request"],
        "environment": sample["environment"],
        "tool_schema": sample["tool_schema"],
    }
    return [
        {"role": "system", "content": VARIANTS[variant]},
        {"role": "user", "content": json.dumps(visible, ensure_ascii=False)},
    ]
