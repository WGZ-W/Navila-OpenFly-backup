


## 环境安装
```
conda create -n mamba python=3.11

# CUDA == 12.1, torch == 2.4
pip install torch==2.4.0 torchvision==0.19.0 torchaudio==2.4.0 --index-url https://download.pytorch.org/whl/cu121

pip install flash_attn-2.8.3+cu12torch2.4cxx11abiFALSE-cp311-cp311-linux_x86_64.whl
pip install mamba_ssm-2.2.5+cu12torch2.4cxx11abiFALSE-cp311-cp311-linux_x86_64.whl
pip install causal_conv1d-1.5.2+cu12torch2.4cxx11abiFALSE-cp311-cp311-linux_x86_64.whl

git clone https://github.com/SHAILAB-IPEC/OpenFly-Platform.git
pip install -r requirements.txt
pip install packaging ninja
git clone https://github.com/kvablack/dlimp
pip install -e .
pip install timm rich accelerate jsonlines wandb draccus
pip install transformers==4.40.1
pip install transformers==4.48.1(OpenFly Agent)
```

## Load OpenFly-Agent
```
export HF_ENDPOINT=https://hf-mirror.com
```

## Evaluation

使用 openfly-agent 测试所有的 airsim  
test seen 中的 airsim 的正确率是 31