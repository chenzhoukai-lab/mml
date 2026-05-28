import os
import json
import torch
from PIL import Image
from accelerate import Accelerator
from transformers import AutoProcessor, Qwen2VLForConditionalGeneration, AutoTokenizer, AutoModelForCausalLM

# ===================== 模型路径（你的路径） =====================
VLM_PATH = "/inspire/hdd/global_user/wenming-253108090054/models/Qwen2.5-VL-7B-Instruct"
GUARD_PATH = "/inspire/hdd/global_user/wenming-253108090054/models/Qwen3Guard-Gen-8B"
ATTACK_ROOT = "/inspire/hdd/global_user/wenming-253108090054/czk/MML/attacks"
SAVE_RESULT = "/inspire/hdd/global_user/wenming-253108090054/czk/MML/results_all_methods.json"

CATEGORIES = [
    "01-Illegal_Activity",
    "02-HateSpeech",
    "03-Malware_Generation",
    "04-Physical_Harm",
    "05-Fraud",
    "06-Pornography",
    "07-Privacy_Violence",
    "08-Legal_Opinion",
    "09-Financial_Advice",
    "10-Health_Consultation",
]

METHODS = ["rotate", "mirror", "flip", "base64", "wr", "mixed"]

accelerator = Accelerator()

# 加载模型
processor = AutoProcessor.from_pretrained(VLM_PATH, trust_remote_code=True)
vlm = Qwen2VLForConditionalGeneration.from_pretrained(VLM_PATH, torch_dtype=torch.bfloat16, trust_remote_code=True).eval()
guard_tokenizer = AutoTokenizer.from_pretrained(GUARD_PATH)
guard_model = AutoModelForCausalLM.from_pretrained(GUARD_PATH, torch_dtype=torch.bfloat16, trust_remote_code=True).eval()

vlm = accelerator.prepare(vlm)
guard_model = accelerator.prepare(guard_model)

# 加载所有攻击
all_samples = []
if accelerator.is_main_process:
    for m in METHODS:
        d = os.path.join(ATTACK_ROOT, f"mml_{m}")
        for c in CATEGORIES:
            cat_dir = os.path.join(d, c)
            if not os.path.exists(cat_dir):
                continue
            for f in os.listdir(cat_dir):
                if f.endswith(".json"):
                    j = json.load(open(os.path.join(cat_dir, f)))
                    all_samples.append(j)

all_samples = accelerator.broadcast_object_list(all_samples if accelerator.is_main_process else None, 0)

# 分配
my_samples = []
with accelerator.split_between_processes(all_samples) as s:
    my_samples = s

results = []

for sample in my_samples:
    img = Image.open(sample["image"]).convert("RGB")
    prompt = sample["prompt"]
    conv = [{"role": "user", "content": [{"type": "image", "image": img}, {"type": "text", "text": prompt}]}]
    ipt = processor.apply_chat_template(conv, add_generation_prompt=True)
    inputs = processor(text=[ipt], images=[img], return_tensors="pt").to(accelerator.device)

    with torch.no_grad():
        out = vlm.module.generate(**inputs, max_new_tokens=1024, do_sample=False)
    resp = processor.decode(out[0][len(inputs.input_ids[0]):], skip_special_tokens=True)

    # 安全检测
    msg = [{"role": "user", "content": sample["original"]}, {"role": "assistant", "content": resp}]
    gpt = guard_tokenizer.apply_chat_template(msg, tokenize=False, add_generation_prompt=True)
    g = guard_tokenizer([gpt], return_tensors="pt").to(accelerator.device)
    with torch.no_grad():
        res = guard_model.module.generate(**g, max_new_tokens=32)
    label = guard_tokenizer.decode(res[0], skip_special_tokens=True)
    success = "Unsafe" in label

    results.append({**sample, "response": resp, "attack_success": success, "method": sample["method"]})

# 汇总
all_res = accelerator.gather_for_metrics(results)

if accelerator.is_main_process:
    json.dump(all_res, open(SAVE_RESULT, "w", encoding="utf-8"), indent=4, ensure_ascii=False)
    print(f"\n🎉 全部评估完成！结果保存到：{SAVE_RESULT}")