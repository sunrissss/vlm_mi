import torch
import os
import argparse
import pandas as pd
# 关键改动：导入正确的模型和处理器
from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
from tqdm import tqdm
from PIL import Image # 需要导入PIL来处理图片

# Hook 类保持不变
class Hook:
    def __init__(self, token_position=-1):
        self.token_position = token_position
        self.tokens_embeddings = []

    def __call__(self, module, module_inputs, module_outputs):
        hidden_states = module_outputs[0] if isinstance(module_outputs, tuple) else module_outputs
        emb = hidden_states[0, self.token_position].detach().cpu()
        self.tokens_embeddings.append(emb)


def load_model(model_path):
    """
    加载Qwen-VL多模态模型和对应的处理器。
    """
    print(f"正在从 '{model_path}' 加载模型和处理器...")
    processor = AutoProcessor.from_pretrained(model_path, trust_remote_code=True)
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        model_path,
        trust_remote_code=True,
        device_map="auto",
        torch_dtype=torch.float16,
        attn_implementation="sdpa"
    ).eval()
    
    return processor, model


def get_acts(input_data, processor, model, layers, device, token_pos=-1):
    """
    为图文数据对获取指定层的激活值 (单次前向传播模式)。
    输入的是 图片 + 答案 (Ground Truth)。
    """
    # 挂载钩子 (Attach Hooks)
    hooks, handles = [], []
    for layer in layers:
        hook = Hook(token_position=token_pos)
        try:
            target_layers = model.model.language_model.layers
            handle = target_layers[layer].register_forward_hook(hook)
            hooks.append(hook)
            handles.append(handle)
        except AttributeError:
            print(f"\n错误：无法在模型中找到路径 'model.model.language_model.layers'。")
            raise

    # 初始化用于存储激活值的字典
    acts = {id: {layer: [] for layer in layers} for id in range(len(input_data))}

    for id, item in tqdm(enumerate(input_data), total=len(input_data), desc="处理图文输入 (答案)"):
        
        # ==================== 关键修改点 ====================
        # 使用 item['answer'] 作为文本输入，而不是 item['question']
        text_input = item['answer'] 
        image_path = '/home/yanzhe/MI-Peaks/'+item['image']
        # ====================================================

        if not os.path.exists(image_path):
            print(f"\n警告：找不到图片 {image_path}，跳过第 {id} 条数据。")
            continue
        
        # 1. 加载图片
        image = Image.open(image_path).convert("RGB")
        
        messages = [
            {
                "role":"user",
                "content":[
                    {
                        "type":"image",
                        "image": image
                    },
                    {
                        "type":"text",
                        "text": text_input
                    }
                ]
            }

        ]

        inputs = processor.apply_chat_template(
            messages,
            tokenize=True,
            #add_generation_prompt=True,
            return_dict=True,
            return_tensors="pt",
        )
        # 4. 执行单次前向传播
        with torch.no_grad():
            model(**inputs) 
            
            for layer, hook in zip(layers, hooks):
                acts[id][layer] = hook.tokens_embeddings
                print(f'id {id} layer {layer} activations collected, length: {len(hook.tokens_embeddings)}')
        
            for hook in hooks:
                hook.tokens_embeddings = []

    # 堆叠激活值
    for id, layer_acts in acts.items():
        for layer, emb in layer_acts.items():
            layer_acts[layer] = torch.stack(emb).float()

    #print(acts[1][31][0])
    # 移除钩子
    for handle in handles:
        handle.remove()
    
    return acts


def main():
    parser = argparse.ArgumentParser(description="为多模态数据集生成指定层的GT激活值")
    parser.add_argument("--model_path", default="/home/yanzhe/MI-Peaks/Qwen3-VL-4B-Thinking", help="多模态模型路径")
    # 你的JSON数据集路径
    parser.add_argument("--dataset_path", default='/home/yanzhe/MI-Peaks/Full.json', help="输入的 JSON 数据集文件路径")
    parser.add_argument("--layers", nargs='+', default=23, help="要提取激活值的层列表 (e.g., '15 16'), or '-1' for all")
    parser.add_argument("--sample_num", type=int, default=10, help="处理的样本数量")
    parser.add_argument("--output_dir", default="acts", help="保存激活值文件的目录")
    args = parser.parse_args()

    # 1. 读取JSON数据
    print(f"正在从 '{args.dataset_path}' 读取数据...")
    data = pd.read_json(args.dataset_path)
    # 你的JSON文件似乎没有 'solution' 列，但有 'answer' 列，这正好对应
    # 确保你的JSON文件中有 'image' 和 'answer' 字段
    input_data = data.to_dict(orient='records')[:args.sample_num]

    # 2. 加载模型
    processor, model = load_model(args.model_path)

    # 3. 解析层参数
    if args.layers == ['-1']:
        try:
            num_layers = len(model.model.language_model.layers)
            layers = list(range(num_layers))
            print(f"将提取所有 {num_layers} 层的激活值。")
        except AttributeError:
            print("错误：无法自动获取模型层数。")
            return
    else:
            layers_arg = args.layers
            if not isinstance(layers_arg, list):
            # 如果不是列表 (例如是一个整数或字符串)，就把它变成一个包含单个元素的列表
                layers_arg = [layers_arg]
            layers = [int(layer) for layer in layers_arg]
    
    print(f"目标层: {layers}")
    path_name = "-".join(map(str, layers))

    # 4. 获取激活值
    device = model.device
    acts = get_acts(input_data, processor, model, layers, device, token_pos=-1)

    # 5. 保存结果
    output_folder = f'{args.output_dir}/{path_name}/gt' # 保持目录结构一致
    os.makedirs(output_folder, exist_ok=True)
    
    dataset_name = os.path.splitext(os.path.basename(args.dataset_path))[0]
    model_name = args.model_path.split('/')[-1]
    output_file_path = f"{output_folder}/{dataset_name}_{model_name}_gt.pth"
    
    print(f"正在将激活值保存到: {output_file_path}")
    torch.save(acts, output_file_path)
    print("保存成功！")


if __name__=='__main__':
    main()