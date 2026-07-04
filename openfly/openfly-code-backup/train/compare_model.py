import torch
from transformers import AutoConfig, AutoImageProcessor, AutoModelForVision2Seq, AutoProcessor

model_name_or_path1="/home/weiguanzhao/OpenFly2/openfly-agent-7b"
model_name_or_path2="/home/weiguanzhao/openvla-7b"

model1 = AutoModelForVision2Seq.from_pretrained(
    model_name_or_path1,
    attn_implementation="flash_attention_2",  # [Optional] Requires `flash_attn`
    torch_dtype=torch.bfloat16,
    low_cpu_mem_usage=True,
    trust_remote_code=True,
).to("cuda:0")

model2 = AutoModelForVision2Seq.from_pretrained(
    model_name_or_path2,
    attn_implementation="flash_attention_2",  # [Optional] Requires `flash_attn`
    torch_dtype=torch.bfloat16,
    low_cpu_mem_usage=True,
    trust_remote_code=True,
).to("cuda:0")

def get_model_modules(model):
    return {name: type(module).__name__ for name, module in model.named_modules()}

modules1 = get_model_modules(model1)
modules2 = get_model_modules(model2)

# 找出新增/删除的模块
added = set(modules2.keys()) - set(modules1.keys())
removed = set(modules1.keys()) - set(modules2.keys())
print(added)
print(removed)

state_dict1 = model1.state_dict()
state_dict2 = model2.state_dict()

keys1, keys2 = set(state_dict1.keys()), set(state_dict2.keys())
print("Only in model1:", keys1 - keys2)
print("Only in model2:", keys2 - keys1)


common_keys = keys1 & keys2
for key in common_keys:
    w1, w2 = state_dict1[key], state_dict2[key]
    if not torch.allclose(w1, w2, atol=1e-6):
        diff = torch.abs(w1 - w2).mean().item()
        print(f"Weight difference in {key}: {diff:.6f}")
