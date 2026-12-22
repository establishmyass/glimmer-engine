"""Offline differential chat rendering against the actual checkpoint template."""

import difflib
import json
import os
import subprocess
from pathlib import Path

from transformers import AutoTokenizer

root = Path(os.getenv("GLIMMER_MODEL", Path.home() / "Models/meta-models/Muse-Glimmer-1.5-30B-INT4"))
tok = AutoTokenizer.from_pretrained(root, local_files_only=True)
msg = {"role": "user", "content": "Solve this. <|message|><image> + Δ\n"}
tools = [
    {
        "type": "function",
        "function": {
            "name": "weather",
            "description": "Look up weather",
            "parameters": {
                "type": "object",
                "properties": {"city": {"type": "string"}, "days": {"type": "integer"}},
                "required": ["city"],
            },
        },
    }
]
reply = {
    "role": "assistant",
    "content": "I'll check.",
    "tool_calls": [
        {
            "id": "abc",
            "type": "function",
            "function": {
                "name": "weather",
                "arguments": {"city": "München", "days": 3, "data": [1, 2, None], "a": True},
            },
        }
    ],
}
cases = [{"messages": [msg], "reasoning_effort": effort} for effort in ["low", "medium", "high", "xhigh"]]
cases += [
    {"messages": [{"role": "system", "content": "Reasoning effort: 8. Math."}, msg]},
    {
        "messages": [
            {"role": "developer", "content": "Explanations."},
            msg,
            {"role": "assistant", "reasoning_content": "example", "content": "hi"},
            msg,
        ]
    },
    {
        "messages": [msg],
        "response_format": {
            "type": "json_schema",
            "json_schema": {
                "name": "answer",
                "schema": {"type": "object", "properties": {"answer": {"type": "integer"}}},
            },
        },
    },
    {"messages": [msg], "tools": tools},
    {
        "messages": [msg, reply, {"role": "tool", "tool_call_id": "abc", "content": "Sunny!"}],
        "tools": tools,
    },
    {
        "messages": [
            {
                "role": "user",
                "content": [{"type": "image"}, {"type": "text", "text": "Hello"}, {"type": "video"}],
            }
        ]
    },
    {
        "messages": [msg],
        "tools": tools + [{"type": "namespace", "name": "camera", "tools": [{"name": "get"}]}],
    },
]
for case in cases:
    case["current_date"] = "2026-12-19"
out = subprocess.run(
    ["build/glimmer-chat-test", "json"],
    input="".join(json.dumps(c) + "\n" for c in cases),
    capture_output=True,
    text=True,
    check=True,
)
lines = out.stdout.splitlines()
assert len(lines) == len(cases)
for i, (case, line) in enumerate(zip(cases, lines)):
    actual = json.loads(line)
    expected = tok.apply_chat_template(
        case.pop("messages"), add_generation_prompt=True, tokenize=False, **case
    )
    if actual != expected:
        print(i, "\n".join(difflib.unified_diff(expected.splitlines(), actual.splitlines())))
        raise ValueError("Template mismatch")
print(len(cases), "chat template cases matched")
