from transformers import AutoTokenizer, AutoModelForVision2Seq,Qwen3VLForConditionalGeneration
import torch
model_path = "/home/yanzhe/MI-Peaks/Qwen3-VL-4B-Thinking"

print(f"正在从 '{model_path}' 加载模型...")

# 我们只需要模型结构，所以可以强制在CPU上加载以节省显存
model = Qwen3VLForConditionalGeneration.from_pretrained(
    "/home/yanzhe/MI-Peaks/Qwen3-VL-4B-Thinking",
    dtype=torch.float16,
    device_map="auto",
    attn_implementation="sdpa"
)

print("\n--- 模型结构 ---")
print(model)
print("--- 模型结构结束 ---\n")

# 尝试打印 model.model 的结构
if hasattr(model, 'model'):
    print("\n--- 'model.model' 的结构 ---")
    print(model.model)
    print("--- 'model.model' 结构结束 ---\n")