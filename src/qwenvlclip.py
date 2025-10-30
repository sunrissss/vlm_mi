import torch
import argparse
import pandas as pd
from transformers import AutoTokenizer, AutoModelForCausalLM,Qwen3VLForConditionalGeneration, AutoProcessor
from tqdm import tqdm
import os
from PIL import Image

# # Hook 类保持不变，它用于从模型层中提取激活值
# class Hook:
#     def __init__(self, token_position=-1):
#         self.token_position = token_position
#         self.tokens_embeddings = []

#     def __call__(self, module, module_inputs, module_outputs):
#         # output: [batch, seq_len, hidden_size]
#         hidden_states = module_outputs[0] if isinstance(module_outputs, tuple) else module_outputs
#         # 获取指定位置token的嵌入
#         emb = hidden_states[0, self.token_position].detach().cpu()
#         self.tokens_embeddings.append(emb)


def load_model(model_path):
    """
    加载多模态模型和对应的分词器
    """
    print(f"正在从 '{model_path}' 加载模型和分词器...")
    # Qwen-VL 的分词器需要设置 trust_remote_code=True
    #tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    # 使用 torch_dtype="auto" 可以自动选择最佳精度（如 bfloat16）以提高效率
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        "/home/yanzhe/MI-Peaks/Qwen3-VL-4B-Thinking",
        dtype=torch.float16,
        device_map="auto",
        attn_implementation="sdpa"
    )
    processor = AutoProcessor.from_pretrained("/home/yanzhe/MI-Peaks/Qwen3-VL-4B-Thinking")
    
    return processor, model


class Hook:
    """用于提取 forward 激活的 hook"""
    def __init__(self):
        self.outputs = []

    def __call__(self, module, module_inputs, module_outputs):
        # module_outputs shape: [B, N, D]
        hidden_states = module_outputs
        self.outputs.append(hidden_states.detach().cpu())

def get_visual_acts(input_data, processor, model, device='cuda'):
    """
    提取 Qwen3VL 模型视觉部分融合后特征（merger 输出）。
    输出与 LLM 前端输入 shape 一致。
    """
    model.eval()
    #model.to(device)

    acts = {}  # 保存每个样本的视觉特征
    hook = Hook()
    handle = model.model.visual.merger.register_forward_hook(hook)

    for idx, item in tqdm(enumerate(input_data), total=len(input_data), desc="处理图像"):
        question = item['question']
        image_path = '/home/yanzhe/MI-Peaks/' + item['image']
        if not os.path.exists(image_path):
            print(f"\n警告：找不到图片 {image_path}, 跳过 {idx} 条数据")
            continue

        # 1. 加载图片
        image = Image.open(image_path).convert("RGB")

        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": image},
                    {"type": "text", "text": ""}
                ]
            }
        ]

        inputs = processor.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=False,
            return_dict=True,
            return_tensors="pt"
        )

        pixel_values = inputs["pixel_values"].to(device)  # [B,3,H,W]

        # 3. 通过 patch_embed 得到 hidden_states
        patch_embed = model.model.visual.patch_embed(pixel_values)  # [B, num_patches, 1024]

        # 4. 送入 merger 层
        _ = model.model.visual.merger(patch_embed)

        # 5. 保存 hook 输出
        acts[idx] = hook.outputs[-1]  # shape [B, num_patches, 2560]

        # 清空 hook
        hook.outputs = []

    handle.remove()
    return acts




def main():
    parser = argparse.ArgumentParser(description="为多模态数据集生成指定层的激活值")
    # --- 模型和数据路径已更新 ---
    parser.add_argument("--model_path", default="/home/yanzhe/MI-Peaks/Qwen3-VL-4B-Thinking", help="要使用的多模态模型路径 (例如 Qwen/Qwen-VL-Chat)")
    parser.add_argument("--dataset_path", default='/home/yanzhe/MI-Peaks/Full.json', help="输入的 JSON 数据集文件路径")
    
    parser.add_argument("--layers", nargs='+',default=23, help="要提取激活值的层列表 (例如 '15 16 17')，或 '-1' 代表所有层")
    parser.add_argument("--sample_num", type=int, default=10, help="要处理的数据样本数量")
    parser.add_argument("--output_dir", default="acts", help="保存激活值文件的目录")
    args = parser.parse_args()

    # --- 关键改动：读取 JSON 文件 ---
    #print(f"正在从 '{args.dataset_path}' 读取数据...")
    # 使用 pandas 读取 JSON 文件
    data = pd.read_json(args.dataset_path)
    # 将 DataFrame 转换为字典列表，并根据 sample_num 取样
    input_data = data.to_dict(orient='records')[:args.sample_num]

    # 加载模型
    processor, model = load_model(args.model_path)
    #print(layers)
    # 解析层参数
    if args.layers == ['-1']:
        # 获取模型的总层数
        num_layers = len(model.model.layers)
        layers = list(range(num_layers))
        print(f"将提取所有 {num_layers} 层的激活值。")
    else:
        layers_arg = args.layers
        if not isinstance(layers_arg, list):
        # 如果不是列表 (例如是一个整数或字符串)，就把它变成一个包含单个元素的列表
            layers_arg = [layers_arg]
        layers = [int(layer) for layer in layers_arg]
    
    print(f"目标层: {layers}")
    path_name = "-".join(map(str, layers))

    # 获取激活值
    acts = get_visual_acts(input_data, processor, model)

    # 保存激活值
    output_folder = f'{args.output_dir}/{path_name}/reasoning_evolveclip/'
    os.makedirs(output_folder, exist_ok=True)
    
    # 文件名中包含数据集名和模型名
    dataset_name = os.path.splitext(os.path.basename(args.dataset_path))[0]
    model_name = args.model_path.split('/')[-1]
    output_file_path = f"{output_folder}/{dataset_name}_{model_name}.pth"
    
    print(f"正在将激活值保存到: {output_file_path}")
    torch.save(acts, output_file_path)
    print("保存成功！")


if __name__=='__main__':
    main()