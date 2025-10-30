# import argparse
# import os
# import torch
# import torch.nn.functional as F
# from tqdm import tqdm
# from mi_estimators import estimate_mi_hsic

import argparse
import os
import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F
from tqdm import tqdm
from mi_estimators import estimate_mi_hsic
def plot_and_save_mi_curve(mi_values, sample_id, layer_id, save_dir, dataset_name, test_model_name, gt_acts):
    """
    为给定的MI值列表绘制折线图并保存。

    参数:
    - mi_values (torch.Tensor or list): 包含MI值的列表。
    - sample_id (int): 当前样本的ID。
    - layer_id (int): 当前层的ID。
    - save_dir (str): 保存图片的根目录。
    - dataset_name (str): 数据集名称。
    - test_model_name (str): 测试模型的名称。
    """
    # 确保保存图片的子目录存在
    plot_save_path = os.path.join(save_dir, 'mi_plots', {gt_acts}, f'dataset_{dataset_name}', f'model_{test_model_name}', f'sample_{sample_id}')
    os.makedirs(plot_save_path, exist_ok=True)
    
    # 将Tensor转换为numpy数组以便绘图
    mi_values_np = mi_values.detach().cpu().numpy()
    
    # x轴是token序列的索引
    x_axis = range(len(mi_values_np))
    
    # 开始绘图
    plt.figure(figsize=(12, 6)) # 创建一个新的图形，设置尺寸
    plt.plot(x_axis, mi_values_np, marker='o', linestyle='-', markersize=4) # 绘制折线图
    
    # 设置图表标题和坐标轴标签
    plt.title(f'Mutual Information Curve for Sample ID: {sample_id}, Layer: {layer_id}')
    plt.xlabel('Token Sequence Position')
    plt.ylabel('MI Value (estimated by HSIC)')
    
    # 增加网格线
    plt.grid(True, which='both', linestyle='--', linewidth=0.5)
    
    # 设置y轴范围，可以根据你的MI值范围调整
    # plt.ylim(bottom=0) 
    
    # 构建文件名并保存图片
    file_name = f'layer_{layer_id}_mi_curve.png'
    full_save_path = os.path.join(plot_save_path, file_name)
    plt.savefig(full_save_path)
    
    # 关闭当前图形，释放内存，防止在循环中打开过多图形
    plt.close()
    
    # print(f"图表已保存至: {full_save_path}") # 可选：打印保存路径

def calculate_mi(acts, gt_acts, layers=[], num_samples=-1, save_dir='results/mi/', args=None):

    num_samples = len(acts) if num_samples < 0 else num_samples
    num_layers = len(acts[0]['reps'])

    mi_list = []

    all_mi_matrices_list = []

    try:
        final_mi_dict = torch.load(f'{save_dir}/{args.dataset}_gtmodel={args.gt_model}_testmodel={args.test_model}.pth')
    except:
        final_mi_dict = {
            id: {
                    'reps': {layer: [] for layer in range(num_layers)},
                    'total_tokens': -1
                }
            for id in range(num_samples)
        }

    for id in tqdm(range(0, num_samples)):  # for each query

        if final_mi_dict[id]['total_tokens'] > 0:
            print(f'id {id} has been computed, skip.')
            continue
        
        final_mi_dict[id]['total_tokens'] = acts[id]['token_ids'].shape[0]


        if len(layers) == 0:
            layers = [layer for layer in acts[id]['reps'].keys()]
        
        layer_mi_matrix = []
        for layer in layers:  
            here_num_tokens = acts[id]['reps'][layer].shape[0]  
            layer_mi_list = torch.zeros(here_num_tokens)

            for i in range(here_num_tokens):
                layer_mi_list[i] =  estimate_mi_hsic(acts[id]['reps'][layer][i], gt_acts[id][layer][0])
                print(f'loop {i} finished!')

            layer_mi_matrix.append(layer_mi_list)
            final_mi_dict[id]['reps'][layer] = layer_mi_list  
            plot_and_save_mi_curve(
                mi_values=layer_mi_list,
                sample_id=id,
                layer_id=layer,
                save_dir=save_dir,
                dataset_name='dick',
                test_model_name='qwen',
                gt_acts=gt_acts
            )

            print(f'[id={id}, layer={layer}] layer_mi_list:', layer_mi_list)
            print('total_tokens:', acts[id]['token_ids'].shape[0])
        
        all_mi_matrices_list.append(layer_mi_matrix)

        print(f'id {id} mi_matrix computation finished!')

        # save
        os.makedirs(save_dir, exist_ok=True)
        torch.save(final_mi_dict, f'{save_dir}/{args.dataset}_gtmodel={args.gt_model}_testmodel={args.test_model}.pth')

        
    return final_mi_dict



def load_reps(dataset_name, model_tag, is_gt=False, is_img=False, step_level=False):
    if is_gt:
        print(f'Loading gt activations of model [{model_tag}], on dataset [{dataset_name}]...')
    elif is_img:
        print(f'Loading img activations of model [{model_tag}], on dataset [{dataset_name}]...')
    else:
        print(f'Loading activations of model [{model_tag}], on dataset [{dataset_name}]...')

    if is_gt:
        return torch.load(f"acts/gt/{dataset_name}_{model_tag}.pth")
    elif is_img:
        return torch.load(f"acts/reasoning_evolveclip/{dataset_name}_{model_tag}.pth")
    else:
        return torch.load(f"acts/reasoning_evolve/{dataset_name}_{model_tag}.pth")


def main():

    parser = argparse.ArgumentParser(description="Generate activations for statements in a dataset")

    parser.add_argument("--gt_model", default='Qwen3-VL-4B-Thinking')
    parser.add_argument("--test_model", default='Qwen3-VL-4B-Thinking')
    parser.add_argument("--dataset", default='Full')
    parser.add_argument("--layers", nargs='*', type=int, default=[23])

    parser.add_argument("--sample_num", type=int, default=10)  


    args = parser.parse_args()

    sample_num = args.sample_num


    dataset_name = args.dataset

    gt_model = args.gt_model.split('/')[-1]
    test_model = args.test_model.split('/')[-1]
    layers = args.layers

    acts = load_reps(dataset_name=dataset_name, model_tag=test_model)
    img_acts = load_reps(dataset_name=dataset_name, model_tag=test_model, is_img=True)
    gt_acts = load_reps(dataset_name=dataset_name, model_tag=gt_model, is_gt=True)

    print(gt_acts.keys())
    save_dir = f'results/mi'
    os.makedirs(save_dir, exist_ok=True)

    final_mi_gt = calculate_mi(acts=acts, gt_acts=gt_acts, layers=layers, num_samples=args.sample_num, save_dir=save_dir, args=args)
    final_mi_img = calculate_mi(acts=acts, gt_acts=img_acts, layers=layers, num_samples=args.sample_num, save_dir=save_dir, args=args)    

    torch.save(final_mi_gt, f'{save_dir}/gt/{dataset_name}_gtmodel={gt_model}_testmodel={test_model}.pth')
    torch.save(final_mi_img, f'{save_dir}/img/{dataset_name}_gtmodel={gt_model}_testmodel={test_model}.pth')



if __name__=='__main__':
    main()
# def calculate_mi(acts, gt_acts, layers=[], num_samples=-1, save_dir='results/mi/', args=None):

#     num_samples = len(acts) if num_samples < 0 else num_samples
#     num_layers = len(acts[0]['reps'])

#     mi_list = []

#     all_mi_matrices_list = []

#     try:
#         final_mi_dict = torch.load(f'{save_dir}/{args.dataset}_gtmodel={args.gt_model}_testmodel={args.test_model}.pth')
#     except:
#         final_mi_dict = {
#             id: {
#                     'reps': {layer: [] for layer in range(num_layers)},
#                     'total_tokens': -1
#                 }
#             for id in range(num_samples)
#         }

#     for id in tqdm(range(0, num_samples)):  # for each query

#         if final_mi_dict[id]['total_tokens'] > 0:
#             print(f'id {id} has been computed, skip.')
#             continue
        
#         final_mi_dict[id]['total_tokens'] = acts[id]['token_ids'].shape[0]


#         if len(layers) == 0:
#             layers = [layer for layer in acts[id]['reps'].keys()]
        
#         layer_mi_matrix = []
#         for layer in layers:  
#             here_num_tokens = acts[id]['reps'][layer].shape[0]  
#             layer_mi_list = torch.zeros(here_num_tokens)

#             for i in range(here_num_tokens):
#                 layer_mi_list[i] =  estimate_mi_hsic(acts[id]['reps'][layer][i], gt_acts[id][layer][0])
#                 print(f'loop {i} finished!')

#             layer_mi_matrix.append(layer_mi_list)
#             final_mi_dict[id]['reps'][layer] = layer_mi_list  


#             print(f'[id={id}, layer={layer}] layer_mi_list:', layer_mi_list)
#             print('total_tokens:', acts[id]['token_ids'].shape[0])
        
#         all_mi_matrices_list.append(layer_mi_matrix)

#         print(f'id {id} mi_matrix computation finished!')

#         # save
#         os.makedirs(save_dir, exist_ok=True)
#         torch.save(final_mi_dict, f'{save_dir}/{args.dataset}_gtmodel={args.gt_model}_testmodel={args.test_model}.pth')

        
#     return final_mi_dict



# def load_reps(dataset_name, model_tag, is_gt=False, step_level=False):
#     print(f'Loading activations of model [{model_tag}], on dataset [{dataset_name}]...')

#     if is_gt:
#         return torch.load(f"acts/gt/{dataset_name}_{model_tag}.pth")
#     else:
#         return torch.load(f"acts/reasoning_evolve/{dataset_name}_{model_tag}.pth")


# def main():
#     parser = argparse.ArgumentParser(description="Generate activations for statements in a dataset")

#     parser.add_argument("--gt_model", default='Qwen3-VL-4B-Thinking')
#     parser.add_argument("--test_model", default='Qwen3-VL-4B-Thinking')
#     parser.add_argument("--dataset", default='Full')
#     parser.add_argument("--layers", nargs='*', type=int, default=[])

#     parser.add_argument("--sample_num", type=int, default=10)  


#     args = parser.parse_args()

#     sample_num = args.sample_num


#     dataset_name = args.dataset

#     gt_model = args.gt_model.split('/')[-1]
#     test_model = args.test_model.split('/')[-1]
#     layers = args.layers

#     acts = load_reps(dataset_name=dataset_name, model_tag=test_model)
#     gt_acts = load_reps(dataset_name=dataset_name, model_tag=gt_model, is_gt=True)


#     save_dir = f'results/mi'
#     os.makedirs(save_dir, exist_ok=True)

#     final_mi_dict = calculate_mi(acts=acts, gt_acts=gt_acts, layers=layers, num_samples=args.sample_num, save_dir=save_dir, args=args)
        

#     torch.save(final_mi_dict, f'{save_dir}/{dataset_name}_gtmodel={canonical_tag(gt_model)}_testmodel={canonical_tag(test_model)}.pth')


# if __name__=='__main__':
#     main()

