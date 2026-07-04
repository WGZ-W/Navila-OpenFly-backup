"""
finetune.py

Simple script for parameter-efficient fine-tuning of OpenVLA models loaded through the HuggingFace AutoClasses, using
HuggingFace PEFT library for low-rank adaptation (LoRA).

Notes & Benchmarks:
    - Requires PEFT (`pip install peft==0.11.1`)
    - LoRA fine-tuning (see parameters below -- no quantization, LoRA rank = 32, target_modules = all-linear):
        + One 48 GB GPU can fit a Batch Size of 12
        + One 80 GB GPU can fit a Batch Size of 24

Run with:
    - [Single Node Multi-GPU (= $K) ]: torchrun --standalone --nnodes 1 --nproc-per-node $K vla-scripts/finetune.py
    - [Override Config Values]: torchrun --standalone --nnodes 1 --nproc-per-node $K vla-scripts/finetune.py \
                                    --data_root_dir <PATH/TO/RLDS/DATASETS/DIRECTORY> \
                                    --dataset_name <DATASET_NAME> \
                                    --run_root_dir <PATH/TO/LOGS/DIR> \
                                    ...
"""

import os
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import draccus
import torch
import torch.distributed as dist
import tqdm
from llava.model import *
# from accelerate import PartialState
from peft import LoraConfig, PeftModel, get_peft_model, prepare_model_for_kbit_training
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.optim import AdamW
from torch.utils.data import DataLoader, DistributedSampler
from transformers import AutoModelForVision2Seq, AutoProcessor, BitsAndBytesConfig, training_args

from transformers.modeling_outputs import CausalLMOutputWithPast


import wandb


from llava.model.action_tokenizer import ActionTokenizer
from llava.dataset import RLDSBatchTransform, RLDSDataset
from llava.dataset.data_utils import PaddedCollatorForActionPrediction
from llava.dataset import save_dataset_statistics
from llava.training_monitor import SimpleTrainingMonitor

# Sane Defaults
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["WANDB_MODE"] = "disabled"

# 优化数据加载
os.environ['CUDA_LAUNCH_BLOCKING'] = '1'  # 更好的错误信息
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'


# # === Utilities ===
# # fmt: off
# def create_vision_transform(vla: nn.Module, input_size: int) -> Callable[[Image.Image], torch.Tensor]:
#     """Gets image transform for the vision encoder."""
#     data_cfg = timm.data.resolve_model_data_config(vla.vision_backbone)
#     data_cfg["input_size"] = (3, input_size, input_size)
#     return timm.data.create_transform(
#         input_size=data_cfg["input_size"],
#         interpolation=data_cfg["interpolation"],
#         mean=data_cfg["mean"],
#         std=data_cfg["std"],
#         crop_pct=1.0,           # Set to 1.0 to disable cropping
#         crop_mode="center",     # Default crop mode --> no-op when `crop_pct == 1.0`
#         is_training=False,      # Disable image_aug when loading transform; handled by RLDS dataloader
#     )
#
# # fmt: on


@dataclass
class FinetuneConfig:
    # fmt: off
    # vla_path: str = "/home/weiguanzhao/openvla-7b"                            # Path to OpenVLA model (on HuggingFace Hub)
    # vla_path: str = "/home/weiguanzhao/navila-llama3-8b-8f"                            # Path to OpenVLA model (on HuggingFace Hub)
    # vla_path: str = "/mnt/sdc/weiguanzhao/navila-finetune/runs/navila-llama3-8b-8f+vln_mix+b2+lr-1e-05+lora-r16+dropout-0.05"                            # Path to OpenVLA model (on HuggingFace Hub)
    vla_path: str = "/mnt/sdc/weiguanzhao/navila-llama3-8b-8f"
    # Directory Paths
    # data_root_dir: Path = Path("/mnt/sda/wgz/")        # Path to Open-X dataset directory
    # dataset_name: str = "bridge_orig"                                # Name of fine-tuning dataset (e.g., `droid_wipe`)
    # run_root_dir: Path = Path("/mnt/sda/wgz/bri_fine")                               # Path to directory to store logs & checkpoints
    # adapter_tmp_dir: Path = Path("adapter-tmp")                   # Temporary directory for LoRA weights before fusing
    data_root_dir: Path = Path("/mnt/sdc/weiguanzhao/OpenFly-rlds")         # Path to Open-X dataset directory
    # data_root_dir: Path = Path("/mnt/sda/wgz/OpenFly-rlds")         # Path to Open-X dataset directory
    dataset_name: str = "vln_mix"                                   # Name of fine-tuning dataset (e.g., `droid_wipe`)
    run_root_dir: Path = Path("/mnt/sdc/weiguanzhao/navila-finetune/runs")  # Path to directory to store logs & checkpoints
    # run_root_dir: Path = Path("/mnt/sda/wgz/navila-finetune/runs")  # Path to directory to store logs & checkpoints
    adapter_tmp_dir: Path = Path("/mnt/sdc/weiguanzhao/navila-finetune/adapter-tmp")

    # Fine-tuning Parameters
    batch_size: int = 2                                            # Fine-tuning batch size
    # batch_size: int = 16                                            # Fine-tuning batch size
    max_steps: int = 200_000                                        # Max number of fine-tuning steps
    save_steps: int = 100                                          # Interval for checkpoint saving
    # save_steps: int = 5000                                          # Interval for checkpoint saving
    # learning_rate: float = 5e-4                                     # Fine-tuning learning rate
    learning_rate: float = 1e-5                                     # Fine-tuning learning rate
    grad_accumulation_steps: int = 1                                # Gradient accumulation steps
    image_aug: bool = False                                         # Whether to train with image augmentations
    shuffle_buffer_size: int = 10_000                               # Dataloader shuffle buffer size (can reduce if OOM)
    # shuffle_buffer_size: int = 100_000                            # Dataloader shuffle buffer size (can reduce if OOM)
    save_latest_checkpoint_only: bool = True                        # Whether to save only one checkpoint per run and
                                                                    #   continually overwrite the latest checkpoint
                                                                    #   (If False, saves all checkpoints)
    resume_from_checkpoint: str = False

    # LoRA Arguments
    use_lora: bool = True                                           # Whether to use LoRA fine-tuning
    lora_rank: int = 16                                             # Rank of LoRA weight matrix
    # lora_rank: int = 32                                             # Rank of LoRA weight matrix
    # lora_dropout: float = 0.0                                      # Dropout applied to LoRA weights
    lora_dropout: float = 0.05                                       # Dropout applied to LoRA weights
    weight_decay = 0.1
    use_quantization: bool = False                                  # Whether to 4-bit quantize VLA for LoRA fine-tuning
                                                                    #   => CAUTION: Reduces memory but hurts performance

    # Tracking Parameters
    wandb_project: str = "openvla"                                  # Name of W&B project to log to (use default!)
    wandb_entity: str = "stanford-voltron"                          # Name of entity to log under
    run_id_note: Optional[str] = None                               # Extra note for logging, Weights & Biases

    # fmt: on


@draccus.wrap()
def finetune(cfg: FinetuneConfig) -> None:
    print(f"Fine-tuning OpenVLA Model `{cfg.vla_path}` on `{cfg.dataset_name}`")

    # [Validate] Ensure GPU Available & Set Device / Distributed Context
    assert torch.cuda.is_available(), "Fine-tuning assumes at least one GPU is available!"





    config = LlavaLlamaConfig.from_pretrained(cfg.vla_path, resume=False)
    config.model_dtype = torch.bfloat16
    config.model_dtype = config.model_dtype.__str__()
    if getattr(config, "resume_path", None) is not None:
        config.resume_path = cfg.vla_path

    model = LlavaLlamaModel(
        config=config,
        attn_implementation="flash_attention_2",
        model_max_length=2048,
        # model_max_length=4096,
    ).cuda()

    # 启用梯度检查点
    # model.gradient_checkpointing_enable()


    # Create Action Tokenizer and Image Processor
    tokenizer = model.tokenizer
    action_tokenizer = ActionTokenizer(tokenizer)
    image_processor = model.get_vision_tower().image_processor


    # Create Optimizer =>> note that we default to a simple constant learning rate!
    trainable_params = [param for param in model.parameters() if param.requires_grad]
    # print("Trainable Params: ", trainable_params)
    optimizer = AdamW(trainable_params, lr=cfg.learning_rate, weight_decay=cfg.weight_decay)

    batch_transform = RLDSBatchTransform(
        action_tokenizer,
        tokenizer,
        image_processor=image_processor,
    )

    vla_dataset = RLDSDataset(
        cfg.data_root_dir,
        cfg.dataset_name,
        batch_transform,
        resize_resolution=tuple([384, 384]),
        shuffle_buffer_size=cfg.shuffle_buffer_size,
        image_aug=cfg.image_aug,
        train=True,
    )


    # Create Collator and DataLoader
    collator = PaddedCollatorForActionPrediction(
        tokenizer.model_max_length, tokenizer.pad_token_id, padding_side="right"
    )

    dataloader = DataLoader(
        vla_dataset,
        batch_size=cfg.batch_size,
        sampler=None,
        collate_fn=collator,
        num_workers=0,  # Important =>> Set to 0 if using RLDS; TFDS rolls its own parallelism!
        pin_memory=False,
    )

    def emergency_training_diagnosis(model, dataloader, optimizer):
        """紧急训练诊断"""
        print("=== 紧急训练诊断 ===")

        # 1. 检查模型参数
        print("1. 检查模型参数...")
        for name, param in model.named_parameters():
            if param.requires_grad:
                has_nan = torch.isnan(param).any()
                has_inf = torch.isinf(param).any()
                param_norm = param.norm().item()

                if has_nan or has_inf:
                    print(f"❌ {name}: 包含NaN/Inf")
                if param_norm > 20.0:
                    print(f"⚠️ {name}: 参数范数过大 ({param_norm:.4f})")

        # 2. 检查梯度
        print("2. 检查梯度...")
        model.zero_grad()

        # 取一个batch测试
        batch = next(iter(dataloader))
        # batch = {k: v.cuda() if torch.cuda.is_available() else v for k, v in batch.items()}
        # 移动数据到设备
        batch = {k: v.cuda() if isinstance(v, torch.Tensor) else v
                 for k, v in batch.items()}
        batch["pixel_values"] = batch["pixel_values"].to(torch.bfloat16)

        with torch.autocast("cuda", dtype=torch.bfloat16):
            output: CausalLMOutputWithPast = model(
                input_ids=batch["input_ids"],
                attention_mask=batch["attention_mask"],
                images=batch["pixel_values"],
                labels=batch["labels"],
            )
            loss = output.loss

        # 前向传播
        # outputs = model(**batch)
        # loss = outputs.loss
        print(f"当前Loss: {loss.item():.6f}")

        # 反向传播
        loss.backward()

        # 检查梯度
        total_grad_norm = 0.0
        has_valid_grad = False
        for name, param in model.named_parameters():
            if param.requires_grad and param.grad is not None:
                grad_norm = param.grad.norm().item()
                if grad_norm > 0:
                    has_valid_grad = True
                    total_grad_norm += grad_norm ** 2
                print(f"  {name}: 梯度范数 = {grad_norm:.8f}")

        total_grad_norm = total_grad_norm ** 0.5
        print(f"总梯度范数: {total_grad_norm:.8f}")

        if not has_valid_grad:
            print("❌ 没有有效的梯度，需要重新初始化模型")
            return False

        return True

    emergency_training_diagnosis(model, dataloader, optimizer)




if __name__ == "__main__":
    finetune()
    # dist.destroy_process_group()
