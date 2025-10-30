import torch
import argparse
import pandas as pd
from transformers import AutoTokenizer, AutoModelForCausalLM,Qwen3VLForConditionalGeneration, AutoProcessor
from tqdm import tqdm
import os
from PIL import Image

# Hook 类保持不变，它用于从模型层中提取激活值
class Hook:
    def __init__(self, token_position=-1):
        self.token_position = token_position
        self.tokens_embeddings = []

    def __call__(self, module, module_inputs, module_outputs):
        # output: [batch, seq_len, hidden_size]
        hidden_states = module_outputs[0] if isinstance(module_outputs, tuple) else module_outputs
        # 获取指定位置token的嵌入
        emb = hidden_states[0, self.token_position].detach().cpu()
        self.tokens_embeddings.append(emb)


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


def get_acts(input_data, processor, model, layers, token_pos=-1):
    hooks, handles = [], []
    for layer in layers:
        hook = Hook(token_position=token_pos)
        try:
            target_layers = model.model.language_model.layers
            handle = target_layers[layer].register_forward_hook(hook)
            hooks.append(hook)
            handles.append(handle)
        except Exception as e:
            print(f"\n错误：附加钩子时失败。确认模型结构路径 'model.model.language_model.layers' 是否正确。")
            raise e

    acts = {
        id: {
            'reps': {layer: [] for layer in layers},
            'token_ids': []
        }
        for id in range(len(input_data))
    }

    for id, item in tqdm(enumerate(input_data), total=len(input_data), desc="处理图文输入"):
        question = item['question']
        image_path = '/home/yanzhe/MI-Peaks/'+item['image']

        if not os.path.exists(image_path):
            print(f"\n警告：找不到图片 {image_path}，跳过第 {id} 条数据。")
            continue
        
        # --- 关键修改：使用 Chat Template 构建输入 ---
        # 1. 加载图片
        image = Image.open(image_path).convert("RGB")
        
        # 2. 构建符合聊天模板的消息列表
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
                        "text": question
                    }
                ]
            }

        ]

        inputs = processor.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            return_dict=True,
            return_tensors="pt",
        )

        # --- 后续逻辑保持不变 ---
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=512,
                do_sample=False,
                return_dict_in_generate=True,
                output_hidden_states=True
            )

        input_token_len = inputs.input_ids.shape[1]
        generated_tokens = outputs.sequences[0, input_token_len:-1]

        if generated_tokens.numel() == 0:
            print(f"\n警告：第 {id} 条数据没有生成有效回答，跳过。")
            for hook in hooks:
                hook.tokens_embeddings = []
            continue

        for layer, hook in zip(layers, hooks):
            acts[id]['reps'][layer] = hook.tokens_embeddings
            print(f'id {id} layer {layer} activations collected, length: {len(hook.tokens_embeddings)}')
        acts[id]['token_ids'] = generated_tokens.cpu()
        
        for hook in hooks:
            hook.tokens_embeddings = []

    print("堆叠激活值...")
    for id, layer_acts in acts.items():
        #if not layer_acts['token_ids'].numel(): continue
        for layer, emb in layer_acts['reps'].items():
            #if emb:
            layer_acts['reps'][layer] = torch.stack(emb).float()

    for handle in handles:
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
    acts = get_acts(input_data, processor, model, layers, token_pos=-1)

    # 保存激活值
    output_folder = f'{args.output_dir}/{path_name}/reasoning_evolve/'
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