import json
import os

import numpy as np

from llava.model.action_tokenizer import ActionTokenizer
from llava.model import *
import torch

model_path = "/mnt/sdc/weiguanzhao/navila-llama3-8b-8f"

local_rank = 0
device = torch.device(f"cuda:{local_rank}")

config = LlavaLlamaConfig.from_pretrained(model_path, resume=False)
config.model_dtype = torch.bfloat16
config.model_dtype = config.model_dtype.__str__()
if getattr(config, "resume_path", None) is not None:
    config.resume_path = model_path

model = LlavaLlamaModel(
    config=config,
    attn_implementation="flash_attention_2",
    model_max_length=2048,
    # model_max_length=4096,
).to(device)

# 自己训练的 pt 模型导入
dataset_statistics_path = "/mnt/sdc/weiguanzhao/dataset_statistics.json"
if os.path.isfile(dataset_statistics_path):
    with open(dataset_statistics_path, "r") as f:
        norm_stats = json.load(f)
    # policy.norm_stats = norm_stats
    model.norm_stats = norm_stats

tokenizer = model.tokenizer
action_tokenizer = ActionTokenizer(tokenizer)

unnorm_key = "vlnv1"

# action = torch.tensor([127999, 127999, 127872, 127872, 127872, 127872, 524, 82])
# action = torch.tensor([127999, 127872, 127872, 127872, 127872, 524, 82, 29])
action = torch.tensor([127744, 127999, 127872, 127872, 127872,
         127872,    524,     82])
normalized_actions = action_tokenizer.decode_token_ids_to_actions(action.cpu().numpy())
action_norm_stats = model.get_action_stats(norm_stats, unnorm_key)
mask = action_norm_stats.get("mask", np.ones_like(action_norm_stats["q01"], dtype=bool))
action_high, action_low = np.array(action_norm_stats["q99"]), np.array(action_norm_stats["q01"])
actions = np.where(
    mask,
    0.5 * (normalized_actions + 1) * (action_high - action_low) + action_low,
    normalized_actions,
)

actions = actions.round().astype(int)

print(actions)
