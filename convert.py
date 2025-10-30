import pandas as pd
import os
import io
from PIL import Image

# --- 配置 ---
# 输入的 Parquet 文件路径
parquet_file_path = '/home/yanzhe/MI-Peaks/POPE/Full/adversarial-00000-of-00001.parquet'

# 输出配置
output_json_path = 'Full.json'
output_image_folder = 'output_images' # 存放提取图片的文件夹

# 假设包含图片二进制数据的列名是 'image'
# !!! 请根据您的实际文件修改此列名 !!!
image_column_name = 'image'
# 假设图片的文件名可以基于 'question_id' 或其他唯一标识列
# !!! 如果没有唯一ID列，我们会用索引作为文件名 !!!
filename_column = 'question_id'


# --- 转换过程 ---
try:
    # 1. 确保输出图片的文件夹存在
    print(f"检查并创建图片输出文件夹: {output_image_folder}")
    os.makedirs(output_image_folder, exist_ok=True)

    # 2. 使用 pandas 读取 Parquet 文件
    print(f"正在读取 Parquet 文件: {parquet_file_path}")
    df = pd.read_parquet(parquet_file_path, engine='pyarrow')

    # 3. 准备一个新的列表来存储元数据（用于最终的JSON）
    metadata_list = []
    
    print("开始处理数据，提取图片并生成元数据...")
    # 4. 遍历 DataFrame 的每一行
    for index, row in df.iterrows():
        record = row.to_dict()

        if image_column_name in record and record[image_column_name] is not None:
            image_field_data = record[image_column_name]
            image_bytes = None

            # --- 关键修改：检查数据类型 ---
            # 情况一：字段是字典，常见于Hugging Face数据集
            if isinstance(image_field_data, dict):
                if 'bytes' in image_field_data and isinstance(image_field_data['bytes'], bytes):
                    # 从字典中提取二进制数据
                    image_bytes = image_field_data['bytes']
                else:
                    print(f"警告：第 {index} 行的图片字段是字典，但找不到有效的'bytes'键。")
            
            # 情况二：字段直接就是二进制数据
            elif isinstance(image_field_data, bytes):
                image_bytes = image_field_data

            # 如果成功获取了二进制数据，则处理并保存图片
            if image_bytes:
                try:
                    image = Image.open(io.BytesIO(image_bytes))
                    image_format = image.format if image.format else 'PNG'
                    
                    if filename_column in record and record[filename_column] is not None:
                        base_filename = record[filename_column]
                    else:
                        base_filename = f"image_{index}"
                    
                    image_filename = f"{base_filename}.{image_format.lower()}"
                    image_save_path = os.path.join(output_image_folder, image_filename)
                    
                    image.save(image_save_path)
                    
                    # 将元数据中的复杂对象替换为图片路径
                    record[image_column_name] = image_save_path
                
                except Exception as img_e:
                    print(f"警告：处理第 {index} 行的图片时发生错误: {img_e}")
                    record[image_column_name] = None
            else:
                # 无法从字段中提取图片数据
                record[image_column_name] = None
        
        metadata_list.append(record)

    # 5. 将元数据列表转换为一个新的 DataFrame
    metadata_df = pd.DataFrame(metadata_list)

    # 6. 将处理好的元数据 DataFrame 保存为 JSON 文件
    print(f"正在将元数据写入 JSON 文件: {output_json_path}")
    metadata_df.to_json(output_json_path, orient='records', indent=4, force_ascii=False)

    print("\n文件转换成功！")
    print(f"元数据已保存到: {output_json_path}")
    print(f"图片已提取到: {output_image_folder}")

except FileNotFoundError:
    print(f"错误：找不到文件 {parquet_file_path}。请检查文件路径是否正确。")
except KeyError:
    print(f"错误：在文件中找不到指定的图片列 '{image_column_name}' 或文件名列 '{filename_column}'。请检查列名是否正确。")
except Exception as e:
    print(f"转换过程中发生未知错误: {e}")