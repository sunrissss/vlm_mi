import os, re
from pathlib import Path

def canonical_tag(name: str) -> str:
    # 取最后一段（去掉 org 前缀），并把非安全字符替换成-
    base = Path(name).name            # "deepseek-ai/DeepSeek-R1..." -> "DeepSeek-R1-Distill-Llama-8B"
    safe = re.sub(r'[^A-Za-z0-9._+-]+', '-', base)
    return safe

print(canonical_tag("deepseek-ai-DeepSeek-R1"))