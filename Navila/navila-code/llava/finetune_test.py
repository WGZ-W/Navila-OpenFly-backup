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
from llava.training_monitor import TrainingMonitor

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
    vla_path: str = "/mnt/sdc/weiguanzhao/navila-llama3-8b-8f"                            # Path to OpenVLA model (on HuggingFace Hub)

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
    batch_size: int = 4                                            # Fine-tuning batch size
    # batch_size: int = 16                                            # Fine-tuning batch size
    max_steps: int = 200_000                                        # Max number of fine-tuning steps
    save_steps: int = 5000                                          # Interval for checkpoint saving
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
    weight_decay = 0.01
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

    # 手动初始化分布式训练
    # dist.init_process_group(backend='nccl')
    # local_rank = int(os.environ['LOCAL_RANK'])
    # world_size = dist.get_world_size()
    # torch.cuda.set_device(local_rank)
    # device = torch.device(f"cuda:{local_rank}")
    local_rank = 0
    device = torch.device(f"cuda:{local_rank}")
    # device = torch.device("cpu")

    torch.cuda.empty_cache()

    # Configure Unique Experiment ID & Log Directory
    exp_id = (
        f"{cfg.vla_path.split('/')[-1]}+{cfg.dataset_name}"
        f"+b{cfg.batch_size * cfg.grad_accumulation_steps}"
        f"+lr-{cfg.learning_rate}"
    )
    if cfg.use_lora:
        exp_id += f"+lora-r{cfg.lora_rank}+dropout-{cfg.lora_dropout}"
    if cfg.use_quantization:
        exp_id += "+q-4bit"
    if cfg.run_id_note is not None:
        exp_id += f"--{cfg.run_id_note}"
    if cfg.image_aug:
        exp_id += "--image_aug"

    # Start =>> Build Directories
    run_dir, adapter_dir = cfg.run_root_dir / exp_id, cfg.adapter_tmp_dir / exp_id
    os.makedirs(run_dir, exist_ok=True)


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
    ).to(device)

    # 启用梯度检查点
    # model.gradient_checkpointing_enable()


    # Create Action Tokenizer and Image Processor
    tokenizer = model.tokenizer
    action_tokenizer = ActionTokenizer(tokenizer)
    image_processor = model.get_vision_tower().image_processor


    # [LoRA] Wrap Model w/ PEFT `LoraConfig` =>> by default we set `target_modules=all-linear`
    if cfg.resume_from_checkpoint:
        model = PeftModel.from_pretrained(model, adapter_dir, is_trainable=True)
        model.train()
        print("Resuming from checkpoint")
        model.print_trainable_parameters()
    elif cfg.use_lora:
        # 检查你的LoRA配置
        peft_config = LoraConfig(
            r=16,  # 尝试增加到16或32
            lora_alpha=32,  # 通常设为r的2-4倍
            target_modules=["q_proj", "v_proj", "k_proj", "o_proj"],  # 确保覆盖重要模块
            lora_dropout=0.1,
            bias="none",
            task_type="CAUSAL_LM",  # 根据你的任务调整
        )
        model = get_peft_model(model, peft_config)
        model.print_trainable_parameters()
        lora_config = LoraConfig(
            r=cfg.lora_rank,
            lora_alpha=min(cfg.lora_rank, 16),
            lora_dropout=cfg.lora_dropout,
            # target_modules="all-linear",
            # target_modules=[
            #     "q_proj", "k_proj", "v_proj", "o_proj",
            #     "gate_proj", "up_proj", "down_proj"
            # ],
            target_modules=[
                "q_proj", "k_proj", "v_proj", "o_proj",
            ],
            init_lora_weights="gaussian",
        )
        # model = get_peft_model(model, lora_config)
        # model.print_trainable_parameters()

    # Wrap VLA in PyTorch DDP Wrapper for Multi-GPU Training
    # model = DDP(
    #     model,
    #     device_ids=[local_rank],
    #     # output_device=local_rank,
    #     find_unused_parameters=True,
    #     gradient_as_bucket_view=True,
    # )


    # Create Optimizer =>> note that we default to a simple constant learning rate!
    trainable_params = [param for param in model.parameters() if param.requires_grad]
    if local_rank == 0:
        print("Trainable Params: ", len(trainable_params))
    optimizer = AdamW(trainable_params, lr=1e-4, weight_decay=cfg.weight_decay)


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

    if local_rank == 0:
        print(f"The size of the dataset is {len(vla_dataset)}")

    # [Important] Save Dataset Statistics =>> used to de-normalize actions for inference!
    if local_rank == 0:
        save_dataset_statistics(vla_dataset.dataset_statistics, run_dir)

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

    # Initialize Logging =>> W&B
    if local_rank == 0:
        wandb.init(entity=cfg.wandb_entity, project=cfg.wandb_project, name=f"ft+{exp_id}")

    # Deque to store recent train metrics (used for computing smoothened metrics for gradient accumulation)
    recent_losses = deque(maxlen=cfg.grad_accumulation_steps)
    recent_action_accuracies = deque(maxlen=cfg.grad_accumulation_steps)
    recent_l1_losses = deque(maxlen=cfg.grad_accumulation_steps)

    # 在训练前和训练后分别检查LoRA层的权重
    def check_lora_weights(model, prefix="lora"):
        for name, param in model.named_parameters():
            if prefix in name and param.requires_grad:
                print(f"{name}: {param.data.abs().mean().item():.6f}")

    print("训练前:")
    # check_lora_weights(model)

    # 检查一个batch的数据
    batch = next(iter(dataloader))
    batch = {k: v.to(device) if isinstance(v, torch.Tensor) else v
             for k, v in batch.items()}
    batch["images"] = batch["images"].to(torch.bfloat16)
    print("Input shapes:", {k: v.shape for k, v in batch.items()})
    print("Sample input IDs:", batch['input_ids'][0])
    print("Sample labels:", batch['labels'][0])
    print("Sample labels:", batch['labels'][1])
    print("Sample labels:", batch['labels'][2])
    print("Sample labels:", batch['labels'][3])
    #
    # 前向传播检查
    with torch.no_grad():
        outputs = model(**batch)
        print("Output logits shape:", outputs.logits.shape)
    #     print("Output sample:", outputs.logits[0, -1, :10])  # 看最后token的logits

    # 取一个小批次（2-4个样本）
    for step in range(20):
        small_batch = next(iter(dataloader))
        print(f"label {step}: {small_batch['labels']}")

    # 在这个小批次上训练100步
    model.train()
    for step in range(100):
        small_batch = {k: v.to(device) if isinstance(v, torch.Tensor) else v
                 for k, v in small_batch.items()}
        small_batch["images"] = small_batch["images"].to(torch.bfloat16)
        outputs = model(**small_batch)
        loss = outputs.loss
        loss.backward()
        optimizer.step()
        optimizer.zero_grad()

        if step % 20 == 0:
            print(f"Step {step}, Loss: {loss.item():.4f}")

    # 检查是否能过拟合这个小批次

    # 直接使用训练时的小批次数据测试生成
    model.eval()
    with torch.no_grad():
        # 使用刚才过拟合的那个小批次
        outputs = model.generate(
            small_batch['input_ids'],
            attention_mask=small_batch['attention_mask'],
            max_new_tokens=20,
            temperature=0.7,
            do_sample=True,
            pad_token_id=tokenizer.eos_token_id
        )

        print("输入:", tokenizer.decode(small_batch['input_ids'][0]))
        print("生成:", tokenizer.decode(outputs[0]))

    # 诊断代码
    print("=== 诊断开始 ===")

    # 1. 检查模型模式
    print(f"模型模式: {'eval' if not model.training else 'train'}")

    # 2. 使用过拟合的小批次测试生成
    model.eval()
    with torch.no_grad():
        test_outputs = model.generate(
            small_batch['input_ids'],
            max_new_tokens=30,
            temperature=0.8,
            do_sample=True,
            pad_token_id=tokenizer.eos_token_id
        )

        for i in range(len(test_outputs)):
            input_text = tokenizer.decode(small_batch['input_ids'][i], skip_special_tokens=True)
            output_text = tokenizer.decode(test_outputs[i], skip_special_tokens=True)
            print(f"样本 {i}:")
            print(f"  输入: {input_text}")
            print(f"  输出: {output_text}")
            print()



if __name__ == "__main__":
    finetune()

