from typing import Union, List, Dict, Any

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

import cv2
from llava.model.action_tokenizer import ActionTokenizer
from llava.model import *
from llava.model.action_tokenizer import ActionTokenizer
from llava.constants import IMAGE_TOKEN_INDEX, DEFAULT_IMAGE_TOKEN, DEFAULT_IM_START_TOKEN, DEFAULT_IM_END_TOKEN
from llava.conversation import conv_templates, SeparatorStyle


class MultiModalProcessor:
    """
    多模态处理器，包含图像处理器和文本tokenizer
    """

    def __init__(self,
                 model,
                 max_length: int = 2048,
                 **kwargs):
        """
        初始化处理器

        Args:
            image_processor_name: 图像处理器名称或路径
            tokenizer_name: tokenizer名称或路径
            max_length: 文本最大长度
            **kwargs: 其他参数
        """
        self.image_processor = model.get_vision_tower().image_processor
        self.tokenizer = model.tokenizer
        self.max_length = max_length

        # 如果tokenizer没有pad token，设置一个
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token or '[PAD]'

    def __call__(self,
                 images: Union[Image.Image, List[Image.Image], torch.Tensor],
                 texts: Union[str, List[str]] = None,
                 padding: bool = True,
                 truncation: bool = True,
                 return_tensors: str = "pt"):
        """
        处理多模态输入

        Args:
            images: 单张图像或图像列表
            texts: 单个文本或文本列表
            padding: 是否填充
            truncation: 是否截断
            return_tensors: 返回的张量类型

        Returns:
            包含处理结果的字典
        """
        # 处理图像
        pixel_values = self.image_processor(
            images,
            return_tensors=return_tensors
        )['pixel_values']


        # 处理文本（如果提供）
        inputs = self.tokenizer(
            texts,
            max_length=self.max_length,
            padding=padding,
            truncation=truncation,
            return_tensors=return_tensors
        )

        input_ids = inputs["input_ids"]
        attention_mask = inputs["attention_mask"]

        # 合并结果
        return dict(input_ids=input_ids,
                pixel_values=pixel_values,
                attention_mask=attention_mask)




model_path = "/mnt/sdc/weiguanzhao/navila-llama3-8b-8f"
# model_path = "/mnt/sdc/weiguanzhao/navila-finetune/runs/navila-llama3-8b-8f+vln_mix+b2+lr-1e-05+lora-r16+dropout-0.05"
# model_path = "/mnt/sdc/weiguanzhao/navila-finetune/runs/navila-llama3-8b-8f+vln_mix+b1+lr-0.0005+lora-r32+dropout-0.0--image_aug"  # 你的模型路径
# model_path: str = "/mnt/sdc/weiguanzhao/navila-finetune/runs/navila-llama3-8b-8f+vln_mix+b2+lr-1e-05+lora-r16+dropout-0.05"
config = LlavaLlamaConfig.from_pretrained(model_path, resume=False)
if getattr(config, "resume_path", None) is not None:
    config.resume_path = model_path

model = LlavaLlamaModel(
        config=config,
        attn_implementation="flash_attention_2",
        model_max_length=2048,
).to("cuda:0")

processor = MultiModalProcessor(model)

norm_stats = None
action_tokenizer = ActionTokenizer(model.tokenizer)

# 自己训练的 pt 模型导入
dataset_statistics_path = "/mnt/sdc/weiguanzhao/dataset_statistics.json"
if os.path.isfile(dataset_statistics_path):
    with open(dataset_statistics_path, "r") as f:
        norm_stats = json.load(f)
    # policy.norm_stats = norm_stats
    model.norm_stats = norm_stats




# model_name_or_path="IPEC-COMMUNITY/openfly-agent-7b"
# model_name_or_path="/home/weiguanzhao/openfly-agent-7b"
# processor = AutoProcessor.from_pretrained(
#     model_name_or_path,
#     # No fast tokenizer
#     # use_fast=False
# )
# model = AutoModelForVision2Seq.from_pretrained(
#     model_name_or_path,
#     attn_implementation="flash_attention_2",  # [Optional] Requires `flash_attn`
#     torch_dtype=torch.bfloat16,
#     low_cpu_mem_usage=True,
#     trust_remote_code=True,
# ).to("cuda:0")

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
image1 = Image.fromarray(cv2.imread("example.png"))
image2 = Image.fromarray(cv2.imread("example2.jpg"))
text = "Take off, go straight pass the river"

inputs1 = processor(image1, text, return_tensors="pt")
inputs2 = processor(image2, text, return_tensors="pt")
inputs1 = {k: v.to(model.device) for k, v in inputs1.items()}
inputs2 = {k: v.to(model.device) for k, v in inputs2.items()}


action1 = model.predict_action(**inputs1,
                              norm_stats=norm_stats,
                              action_tokenizer=action_tokenizer,
                              unnorm_key="vlnv1")
action2 = model.predict_action(**inputs2,
                              norm_stats=norm_stats,
                              action_tokenizer=action_tokenizer,
                              unnorm_key="vlnv1")
# print(prompt)
# inputs = processor(prompt, [image, image, image]).to("cuda:0", dtype=torch.bfloat16)
# # inputs = processor(prompt, image).to("cuda:0", dtype=torch.bfloat16)
# # action = model.predict_action(**inputs, unnorm_key="vln_norm", do_sample=False)
# action = model.predict_action(**inputs, unnorm_key="vlnv1", do_sample=False)
print(action1)
print(action2)