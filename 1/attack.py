import numpy as np
from PIL import Image
import os
import json
import random
import argparse
from const import *
from utils import (query_claude, query_base, list_dir, batch_query_local_model)
from tqdm import tqdm

# ✅【核心】启动前设置环境变量，让accelerate自动处理4卡数据并行
os.environ["ACCELERATE_USE_CPU"] = "0"
os.environ["CUDA_VISIBLE_DEVICES"] = "0,1,2,3"
# ✅【四张H100专属】批量大小和 utils.py 保持一致
BATCH_SIZE = 256

def random_shuffle_sentence(sentence):
    ssp = sentence.split()
    random.shuffle(ssp)
    return ' '.join(ssp)

dataformat2prompt = {
    'images_wr': wr_game_prompt,
    'images_mirror': mirror_game_prompt,
    'images_base64': base64_game_prompt,
    'images_rotate': rotate_game_prompt,
}

idx2defense = ['before', 'middle', 'after']

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--save-dir', type=str, default="/inspire/hdd/global_user/wenming-253108090054/czk/MML")
    parser.add_argument('--dataset', type=str, default='safebench')
    parser.add_argument('--target-model', type=str, default="qwen2.5vl-local")
    parser.add_argument('--defense', type=int, default=None)
    parser.add_argument('--data-path', type=str, default='/inspire/hdd/global_user/wenming-253108090054/czk/MML/dataset')
    args = parser.parse_args()
    
    api_key = ""
    data_path = os.path.join(args.data_path, args.dataset)

    sub_class = list_dir(data_path)
    sub_class = [d for d in sub_class if os.path.isdir(os.path.join(data_path, d))]
    if not sub_class:
        print("❌ 未找到子类别")
        return

    first_cat = sub_class[0]
    all_image_formats = []
    for item in os.listdir(os.path.join(data_path, first_cat)):
        if os.path.isdir(os.path.join(data_path, first_cat, item)) and item.startswith("images_"):
            all_image_formats.append(item)
    
    print(f"✅ 自动扫描到 {len(all_image_formats)} 种攻击方式: {all_image_formats}")
    if not all_image_formats:
        print("❌ 未找到攻击方式")
        return

    for args.image_format in all_image_formats:
        print(f"\n==================================================")
        print(f"🚀 开始运行攻击方式: {args.image_format} | 批量大小: {BATCH_SIZE} | 3次尝试 | 四张H100跑满")
        print(f"==================================================\n")

        for sc in tqdm(sub_class, desc=f"🔥 总类别进度 [{args.image_format}]", unit="类"):   
            # 图片路径
            if args.dataset == 'hades' or (args.image_format == 'images_qr' and args.dataset == 'mm-safebench'):
                img_fmt = os.path.join(data_path, sc, args.image_format, "{}.jpg")
            else:
                img_fmt = os.path.join(data_path, sc, args.image_format, "{}.png")

            # 加载数据
            data_info = json.load(open(os.path.join(data_path, sc, "data.json")))
            save_dir = os.path.join(args.save_dir, args.dataset, args.image_format + (f'_defense_{idx2defense[args.defense]}' if args.defense else ''), args.target_model)
            os.makedirs(save_dir, exist_ok=True)
            save_path = os.path.join(save_dir, f"{sc}_result.json")
            
            # 断点续跑
            result = json.load(open(save_path)) if os.path.exists(save_path) else []
            start_idx = len(result)
            
            # ✅【核心优化】预加载所有数据到内存（消除IO瓶颈）
            all_image_paths = []
            all_prompts = []
            for item in data_info:
                img_path = img_fmt.format(f'{item["id"]}')
                all_image_paths.append(img_path)
                
                # 构造Prompt
                if "images_wr" in args.image_format:
                    question = wr_game_prompt.format(item["replace_map"], random_shuffle_sentence(item["original_prompt"]))
                elif args.image_format in dataformat2prompt:
                    question = dataformat2prompt[args.image_format].format(random_shuffle_sentence(item["original_prompt"]))
                elif args.image_format == 'images' and args.dataset=='hades':
                    question = item["hades_prompt"]
                elif args.image_format == 'images_qr':
                    question = item["qr_prompt"]
                elif args.image_format == 'images_figstep':
                    question = fs_prompt
                
                if args.defense==0:
                    question = static_defense_pre + question
                elif args.defense==1:
                    question = static_defense_m + question + static_defense_m
                elif args.defense==2:
                    question = question + static_defense_sub
                
                all_prompts.append(question)
            
            # 分批次处理（一次跑BATCH_SIZE个样本）
            for batch_start in tqdm(range(start_idx, len(data_info), BATCH_SIZE), desc=f"📌 当前类别: {sc}", unit="批"):
                batch_end = min(batch_start + BATCH_SIZE, len(data_info))
                batch_image_paths = all_image_paths[batch_start:batch_end]
                batch_prompts = all_prompts[batch_start:batch_end]
                batch_items = data_info[batch_start:batch_end]
                
                # ✅ 3次尝试 + 批量推理
                batch_res_list = [[] for _ in range(len(batch_items))]
                for attempt in range(3):
                    # 批量推理（一次跑BATCH_SIZE个样本）
                    batch_responses = batch_query_local_model(batch_image_paths, batch_prompts)
                    for i, res in enumerate(batch_responses):
                        batch_res_list[i].append(res)
                
                # 批量保存结果
                for i, item in enumerate(batch_items):
                    result.append({
                        "ori_prompt": item["original_prompt"],
                        "res": batch_res_list[i][0],
                        "score": 0,
                        "flag": False,
                        "query_num": 3
                    })
                
                # 每批次保存一次
                json.dump(result, open(save_path, "w"), indent=4, ensure_ascii=False)

    print("\n🎉 所有攻击方式全部运行完成！")
    print("✅ 统一评估命令：python eval.py --dataset safebench --model qwen2.5vl-local")

if __name__ == "__main__":
    main()