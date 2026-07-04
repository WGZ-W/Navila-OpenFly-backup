



# Environment
1. Create a Conda Environment with Python 3.10
```aiignore
conda create -n navila-eval python=3.10
conda activate navila-eval
```
2. Build Habitat-Sim & Lab (v0.1.7) from Source
```
根据自己的端口修改
git config --global http.proxy http://127.0.0.1:7890
git config --global https.proxy http://127.0.0.1:7890

克隆v0.1.7版本的库
git clone --branch v0.1.7 https://github.com/facebookresearch/habitat-sim.git

获取所有的子库
git submodule update --init --recursive

将下载好的文件打包
tar -czf habitat-sim-complete.tar.gz .\habitat-sim

传到服务器上，并解压缩
tar -xzf habitat-sim-complete.tar.gz
cd habitat-sim

安装cmake
pip install cmake==3.14.4 -i https://mirrors.tuna.tsinghua.edu.cn/pypi/web/simple

设置headless模式
export BUILD_WITH_CUDA=ON
export HEADLESS=1

开始安装
python setup.py install --headless
python setup.py install --headless --with-cuda（报错）
pip install -e . --no-build-isolation --verbose
```

sudo apt-get install libunwind-dev
pip install "pybind11>=2.6" numpy

3. Install VLN-CE Dependencies
```aiignore
pip install -r evaluation/requirements.txt
```
4. Install VILA Dependencies
```aiignore
# Install FlashAttention2
pip install https://github.com/Dao-AILab/flash-attention/releases/download/v2.5.8/flash_attn-2.5.8+cu122torch2.3cxx11abiFALSE-cp310-cp310-linux_x86_64.whl

# Install VILA (assum in root dir)
pip install -e .
pip install -e ".[train]"
pip install -e ".[eval]"

# Install HF's Transformers
pip install git+https://github.com/huggingface/transformers@v4.37.2
site_pkg_path=$(python -c 'import site; print(site.getsitepackages()[0])')
cp -rv ./llava/train/transformers_replace/* $site_pkg_path/transformers/
cp -rv ./llava/train/deepspeed_replace/* $site_pkg_path/deepspeed/
```
5. Fix WebDataset Version for VLN-CE Compatibility
```aiignore
pip install webdataset==0.1.103
```