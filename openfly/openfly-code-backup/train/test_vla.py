# Install minimal dependencies (`torch`, `transformers`, `timm`, `tokenizers`, ...)
# > pip install -r https://raw.githubusercontent.com/openvla/openvla/main/requirements-min.txt
from transformers import AutoModelForVision2Seq, AutoProcessor
from PIL import Image
import cv2
import os, json

import torch

# Load Processor & VLA
processor = AutoProcessor.from_pretrained(
    "/mnt/sda/wgz/bri_fine/openvla-7b+bridge_orig+b8+lr-0.0005+lora-r32+dropout-0.0--image_aug", trust_remote_code=True)
vla = AutoModelForVision2Seq.from_pretrained(
    "/mnt/sda/wgz/bri_fine/openvla-7b+bridge_orig+b8+lr-0.0005+lora-r32+dropout-0.0--image_aug",
    attn_implementation="flash_attention_2",  # [Optional] Requires `flash_attn`
    torch_dtype=torch.bfloat16,
    low_cpu_mem_usage=True,
    trust_remote_code=True
).to("cuda:0")

dataset_statistics_path = "/home/weiguanzhao/OpenFly2/openfly-agent-7b/dataset_statistics.json"
if os.path.isfile(dataset_statistics_path):
    with open(dataset_statistics_path, "r") as f:
        norm_stats = json.load(f)
    vla.norm_stats = norm_stats


# Grab image input & format prompt
# image: Image.Image = get_from_camera(...)
image: Image.Image = Image.fromarray(cv2.imread("example.png"))
prompt = "In: What action should the robot take to {<INSTRUCTION>}?\nOut:"

# Predict Action (7-DoF; un-normalize for BridgeData V2)
inputs = processor(prompt, image).to("cuda:0", dtype=torch.bfloat16)
# inputs = processor(prompt, image).to(dtype=torch.bfloat16)
action = vla.predict_action(**inputs, unnorm_key="vlnv1", do_sample=False)
# action = vla.predict_action(**inputs, unnorm_key="bridge_orig", do_sample=False)
print(action)

# Execute...
# robot.act(action, ...)