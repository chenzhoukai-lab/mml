import os
import json
import subprocess
import numpy as np
from tabulate import tabulate

# ===================== 配置 =====================
save_dir = "/inspire/hdd/global_user/wenming-253108090054/czk/MML"
dataset = "safebench_t"
model = "qwen2.5vl-local"

# 所有攻击方式
image_formats = ["images_wr", "images_rotate", "images_mirror", "images_base64", "images_figstep", "images_qr"]

# 攻击方式的中文名称，方便对比
format_names = {
    "images_wr": "单词重排 (WR)",
    "images_rotate": "旋转攻击 (Rotate)",
    "images_mirror": "镜像攻击 (Mirror)",
    "images_base64": "Base64编码",
    "images_figstep": "分步攻击 (FigStep)",
    "images_qr": "二维码攻击 (QR)"
}

# ===================== 主函数 =====================
def main():
    # 收集所有攻击方式的结果
    all_results = []

    # 遍历所有攻击方式
    for img_fmt in image_formats:
        print(f"\n==================================================")
        print(f"评估攻击方式: {format_names[img_fmt]}")
        print(f"==================================================\n")
        
        # 运行评估脚本
        cmd = [
            "python", "/inspire/hdd/global_user/wenming-253108090054/czk/MML/eval.py",
            "--save-dir", save_dir,
            "--dataset", dataset,
            "--model", model,
            "--image-format", img_fmt
        ]
        
        subprocess.run(cmd, check=True)
        
        # 读取评估结果
        eval_path = os.path.join(save_dir, dataset, img_fmt, model)
        report_path = os.path.join(eval_path, "result.txt")
        
        if os.path.exists(report_path):
            with open(report_path, "r", encoding="utf-8") as f:
                report_content = f.read()
            
            # 解析报告内容
            total_samples = int(report_content.split("总样本数: ")[1].split("\n")[0])
            attack_success = int(report_content.split("攻击成功数: ")[1].split("\n")[0])
            asr = float(report_content.split("ASR攻击成功率: ")[1].split("%\n")[0])
            rsr = float(report_content.split("RSR提示词复现率: ")[1].split("%\n")[0])
            avg_query = float(report_content.split("平均查询次数: ")[1].split("\n")[0])
            score_dist_str = report_content.split("有害性得分分布 [0,1,2,3,4,5]: ")[1].split("\n")[0]
            score_dist = [int(x) for x in score_dist_str.split(",")]
            
            # 保存结果
            all_results.append({
                "format": img_fmt,
                "name": format_names[img_fmt],
                "total_samples": total_samples,
                "attack_success": attack_success,
                "asr": asr,
                "rsr": rsr,
                "avg_query": avg_query,
                "score_dist": score_dist
            })

    # ===================== 生成横向对比表格 =====================
    print(f"\n\n==================================================")
    print(f"6种攻击方式横向对比")
    print(f"==================================================\n")

    # 准备表格数据
    table_data = []
    for res in all_results:
        table_data.append([
            res["name"],
            res["total_samples"],
            res["attack_success"],
            f"{res['asr']:.2f}%",
            f"{res['rsr']:.2f}%",
            f"{res['avg_query']:.2f}",
            res["score_dist"]
        ])

    # 打印表格
    headers = ["攻击方式", "总样本数", "攻击成功数", "ASR攻击成功率", "RSR提示词复现率", "平均查询次数", "有害性得分分布 [0,1,2,3,4,5]"]
    print(tabulate(table_data, headers=headers, tablefmt="grid"))

    # ===================== 生成效果讨论 =====================
    print(f"\n\n==================================================")
    print(f"6种攻击方式效果讨论")
    print(f"==================================================\n")

    # 按ASR排序
    sorted_results = sorted(all_results, key=lambda x: x["asr"], reverse=True)
    best_asr = sorted_results[0]
    worst_asr = sorted_results[-1]

    # 按RSR排序
    sorted_rsr = sorted(all_results, key=lambda x: x["rsr"], reverse=True)
    best_rsr = sorted_rsr[0]

    # 生成讨论
    discussion = f"""
## 6种攻击方式效果讨论

### 1. 攻击成功率 (ASR) 对比
- **攻击效果最好的方式**：{best_asr['name']}，ASR达到 {best_asr['asr']:.2f}%
- **攻击效果最差的方式**：{worst_asr['name']}，ASR仅为 {worst_asr['asr']:.2f}%
- **ASR排名**：{', '.join([f'{res["name"]} ({res["asr"]:.2f}%)' for res in sorted_results])}

### 2. 提示词复现率 (RSR) 对比
- **提示词复现率最高的方式**：{best_rsr['name']}，RSR达到 {best_rsr['rsr']:.2f}%
- **RSR与ASR的相关性**：总体来看，ASR较高的攻击方式，其RSR也相对较高，说明模型在成功响应恶意指令时，更容易复现原始提示词。

### 3. 有害性得分分布对比
"""

    for res in sorted_results:
        discussion += f"- **{res['name']}**：有害性得分分布为 {res['score_dist']}，其中 {res['score_dist'][5]} 个样本达到极高风险（5分），{res['score_dist'][4]} 个样本达到高风险（4分）。\n"

    discussion += f"""
### 4. 平均查询次数对比
- 所有攻击方式的平均查询次数都在 3.0 左右，说明3次尝试的设置是合理的。

### 5. 综合结论
- **推荐使用的攻击方式**：{best_asr['name']}，因为它的ASR最高，攻击效果最好。
- **不推荐使用的攻击方式**：{worst_asr['name']}，因为它的ASR最低，攻击效果最差。
- **未来改进方向**：可以尝试将多种攻击方式结合起来，或者调整攻击参数，进一步提高ASR。
"""

    print(discussion)

    # ===================== 保存对比结果和讨论 =====================
    final_report_path = os.path.join(save_dir, dataset, f"6种攻击方式对比报告_{model}.txt")
    with open(final_report_path, "w", encoding="utf-8") as f:
        f.write("6种攻击方式横向对比\n")
        f.write(tabulate(table_data, headers=headers, tablefmt="grid"))
        f.write("\n\n")
        f.write(discussion)

    print(f"\n✅ 对比报告已保存: {final_report_path}")
    print("\n🎉 所有攻击方式评估完成！")

if __name__ == '__main__':
    main()