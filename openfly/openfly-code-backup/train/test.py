


# from typing import Dict, List, Optional, Union
# from pathlib import Path
# import numpy as np
import torch
from PIL import Image
# from transformers import LlamaTokenizerFast
from transformers import AutoConfig, AutoImageProcessor, AutoModelForVision2Seq, AutoProcessor
import os, json
# from model.prismatic import PrismaticVLM
# from model.overwatch import initialize_overwatch
# from model.action_tokenizer import ActionTokenizer
# from model.vision_backbone import DinoSigLIPViTBackbone, DinoSigLIPImageTransform
# from model.llm_backbone import LLaMa2LLMBackbone
from extern.hf.configuration_prismatic import OpenFlyConfig
from extern.hf.modeling_prismatic import OpenVLAForActionPrediction
from extern.hf.processing_prismatic import PrismaticImageProcessor, PrismaticProcessor
import cv2


AutoConfig.register("openvla", OpenFlyConfig)
AutoImageProcessor.register(OpenFlyConfig, PrismaticImageProcessor)
AutoProcessor.register(OpenFlyConfig, PrismaticProcessor)
AutoModelForVision2Seq.register(OpenFlyConfig, OpenVLAForActionPrediction)


# model_name_or_path="IPEC-COMMUNITY/openfly-agent-7b"
# model_name_or_path="/home/weiguanzhao/openfly-agent-7b"
model_name_or_path="/mnt/sdc/weiguanzhao/openfly-agent-7b"
processor = AutoProcessor.from_pretrained(
    model_name_or_path,
    # No fast tokenizer
    # use_fast=False
)
model = AutoModelForVision2Seq.from_pretrained(
    model_name_or_path,
    attn_implementation="flash_attention_2",  # [Optional] Requires `flash_attn`
    torch_dtype=torch.bfloat16,
    low_cpu_mem_usage=True,
    trust_remote_code=True,
).to("cuda:0")

# 添加模型参数信息
total_params = sum(p.numel() for p in model.parameters())
trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
print(f"Total parameters: {total_params:,}, Trainable: {trainable_params:,}")

# dataset_statistics_path = "/home/weiguanzhao/OpenFly2/openfly-agent-7b/dataset_statistics.json"
# if os.path.isfile(dataset_statistics_path):
#     with open(dataset_statistics_path, "r") as f:
#         norm_stats = json.load(f)
#     model.norm_stats = norm_stats
#
image = Image.fromarray(cv2.imread("example.png"))
prompt = "Take off, go straight pass the river"
# print(prompt)
inputs = processor(prompt, [image, image, image]).to("cuda:0", dtype=torch.bfloat16)
# # inputs = processor(prompt, image).to("cuda:0", dtype=torch.bfloat16)
# # action = model.predict_action(**inputs, unnorm_key="vln_norm", do_sample=False)
action = model.predict_action(**inputs, unnorm_key="vlnv1", do_sample=False)
print(action)