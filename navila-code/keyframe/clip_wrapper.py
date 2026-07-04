import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import List, Dict, Tuple, Optional, Union
import os
import json
import logging
from PIL import Image
from dataclasses import dataclass
from pathlib import Path
import time
import requests
from io import BytesIO

# 设置日志
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


@dataclass
class ClipFeatureResult:
    """CLIP特征提取结果"""
    text_features: Optional[torch.Tensor] = None  # 文本特征
    image_features: Optional[torch.Tensor] = None  # 图像特征
    logits_per_text: Optional[torch.Tensor] = None  # 文本-图像相似度（文本视角）
    logits_per_image: Optional[torch.Tensor] = None  # 图像-文本相似度（图像视角）
    probs: Optional[torch.Tensor] = None  # 概率分布

    def to_dict(self):
        """转换为字典"""
        result = {}
        if self.text_features is not None:
            result['text_features'] = self.text_features.cpu().numpy()
        if self.image_features is not None:
            result['image_features'] = self.image_features.cpu().numpy()
        if self.logits_per_text is not None:
            result['logits_per_text'] = self.logits_per_text.cpu().numpy()
        if self.logits_per_image is not None:
            result['logits_per_image'] = self.logits_per_image.cpu().numpy()
        if self.probs is not None:
            result['probs'] = self.probs.cpu().numpy()
        return result


class CLIPModelWrapper:
    """CLIP模型封装类"""

    def __init__(self,
                 model_name: str = "ViT-B/32",
                 device: str = None,
                 model_path: str = None,
                 download_root: str = None,
                 jit: bool = False,
                 cache_dir: str = None):
        """
        初始化CLIP模型

        参数:
            model_name: 模型名称，支持:
                - "RN50", "RN101", "RN50x4", "RN50x16", "RN50x64"
                - "ViT-B/32", "ViT-B/16", "ViT-L/14", "ViT-L/14@336px"
            device: 设备类型，"cuda"或"cpu"，为None时自动选择
            model_path: 本地模型权重路径，如果提供则从本地加载
            download_root: 模型下载保存路径
            jit: 是否使用JIT编译版本
            cache_dir: 缓存目录，用于存储tokenizer等
        """
        self.model_name = model_name
        self.jit = jit
        self.cache_dir = cache_dir or os.path.expanduser("~/.cache/clip")

        # 设置设备
        self.device = self._get_device(device)
        logger.info(f"使用设备: {self.device}")

        # 创建缓存目录
        os.makedirs(self.cache_dir, exist_ok=True)

        # 加载模型
        self.model, self.preprocess = self._load_model(model_path, download_root)

        # 移动到设备
        self.model = self.model.to(self.device)

        # 模型信息
        self.input_size = self._get_input_size()
        logger.info(f"CLIP模型初始化完成: {model_name}, 输入尺寸: {self.input_size}")

    def _get_device(self, device_str: Optional[str]) -> torch.device:
        """获取设备"""
        if device_str is not None:
            device = torch.device(device_str)
        elif torch.cuda.is_available():
            device = torch.device("cuda")
            logger.info(f"检测到CUDA，使用GPU: {torch.cuda.get_device_name(0)}")
        else:
            device = torch.device("cpu")
            logger.info("未检测到CUDA，使用CPU")
        return device

    def _load_model(self, model_path: Optional[str], download_root: Optional[str]):
        """加载CLIP模型"""
        try:
            import clip

            # 如果提供了模型路径，尝试从本地加载
            if model_path and os.path.exists(model_path):
                logger.info(f"从本地加载模型: {model_path}")
                model, preprocess = clip.load(model_path, device=self.device, jit=self.jit)
            else:
                logger.info(f"加载CLIP模型: {self.model_name}")

                # 设置下载目录
                if download_root:
                    os.environ['CLIP_MODEL_PATH'] = download_root

                # 加载模型
                model, preprocess = clip.load(
                    self.model_name,
                    device=self.device,
                    jit=self.jit,
                    download_root=download_root
                )

            # 设置模型为评估模式
            model.eval()

            return model, preprocess

        except ImportError:
            logger.error("未安装CLIP库，请运行: pip install git+https://github.com/openai/CLIP.git")
            raise
        except Exception as e:
            logger.error(f"加载CLIP模型失败: {e}")
            raise

    def _get_input_size(self) -> Tuple[int, int]:
        """获取模型输入尺寸"""
        # CLIP模型的典型输入尺寸
        if "RN" in self.model_name:  # ResNet系列
            return (224, 224)
        elif "ViT" in self.model_name:
            if "336px" in self.model_name:
                return (336, 336)
            else:
                return (224, 224)
        else:
            return (224, 224)  # 默认

    def encode_text(self, text: Union[str, List[str]], normalize: bool = True) -> torch.Tensor:
        """
        编码文本为特征向量

        参数:
            text: 文本字符串或字符串列表
            normalize: 是否对特征进行归一化

        返回:
            文本特征向量，形状为 (batch_size, feature_dim)
        """
        if isinstance(text, str):
            text = [text]

        try:
            import clip

            # Tokenize文本
            text_tokens = clip.tokenize(text, truncate=True).to(self.device)

            # 编码文本
            with torch.no_grad():
                text_features = self.model.encode_text(text_tokens)

                # 归一化特征
                if normalize:
                    text_features = text_features / text_features.norm(dim=-1, keepdim=True)

            return text_features

        except Exception as e:
            logger.error(f"文本编码失败: {e}")
            raise

    def encode_image(self, image: Union[np.ndarray, Image.Image, List], normalize: bool = True) -> torch.Tensor:
        """
        编码图像为特征向量

        参数:
            image: 图像，可以是:
                - numpy数组 (H, W, 3) 或 (H, W) 灰度图
                - PIL.Image对象
                - 图像列表
            normalize: 是否对特征进行归一化

        返回:
            图像特征向量，形状为 (batch_size, feature_dim)
        """
        try:
            import clip

            # 确保输入是列表
            single_image = False
            if not isinstance(image, list):
                image = [image]
                single_image = True

            # 预处理图像
            processed_images = []
            for img in image:
                # 转换为PIL Image（如果需要）
                if isinstance(img, np.ndarray):
                    if len(img.shape) == 2:  # 灰度图
                        img = np.stack([img] * 3, axis=-1)
                    elif img.shape[2] == 4:  # RGBA
                        img = img[:, :, :3]
                    img = Image.fromarray(img.astype(np.uint8))
                elif isinstance(img, torch.Tensor):
                    # 假设已经是处理过的张量
                    processed_images.append(img)
                    continue

                # 应用CLIP预处理
                processed_img = self.preprocess(img).unsqueeze(0)
                processed_images.append(processed_img)

            # 合并批次
            if all(isinstance(img, torch.Tensor) for img in processed_images):
                image_tensor = torch.cat(processed_images, dim=0)
            else:
                image_tensor = torch.cat([img for img in processed_images if isinstance(img, torch.Tensor)], dim=0)

            image_tensor = image_tensor.to(self.device)

            # 编码图像
            with torch.no_grad():
                image_features = self.model.encode_image(image_tensor)

                # 归一化特征
                if normalize:
                    image_features = image_features / image_features.norm(dim=-1, keepdim=True)

            # 如果是单张图像，移除批次维度
            if single_image:
                image_features = image_features.squeeze(0)

            return image_features

        except Exception as e:
            logger.error(f"图像编码失败: {e}")
            raise

    def encode_batch(self,
                     images: Optional[List] = None,
                     texts: Optional[List[str]] = None,
                     normalize: bool = True) -> ClipFeatureResult:
        """
        批量编码图像和文本

        参数:
            images: 图像列表
            texts: 文本列表
            normalize: 是否归一化特征

        返回:
            ClipFeatureResult对象，包含编码结果和相似度
        """
        result = ClipFeatureResult()

        # 编码文本
        if texts is not None and len(texts) > 0:
            result.text_features = self.encode_text(texts, normalize)

        # 编码图像
        if images is not None and len(images) > 0:
            result.image_features = self.encode_image(images, normalize)

        # 如果两者都有，计算相似度
        if result.text_features is not None and result.image_features is not None:
            # 计算相似度矩阵
            # text_features: [n_text, dim], image_features: [n_image, dim]
            similarity = result.text_features @ result.image_features.T

            # 获取logits和概率
            logit_scale = self.model.logit_scale.exp()
            result.logits_per_text = logit_scale * similarity  # 每行是一个文本对所有图像的相似度
            result.logits_per_image = result.logits_per_text.T  # 转置得到每张图像对所有文本的相似度

            # 计算概率分布
            result.probs = result.logits_per_text.softmax(dim=1)  # 在图像维度上softmax

        return result

    def compute_similarity(self,
                           text_features: torch.Tensor,
                           image_features: torch.Tensor,
                           return_probs: bool = False) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        """
        计算文本特征和图像特征的相似度

        参数:
            text_features: 文本特征，形状为 [n_text, dim] 或 [dim]
            image_features: 图像特征，形状为 [n_image, dim] 或 [dim]
            return_probs: 是否返回概率

        返回:
            相似度矩阵，形状为 [n_text, n_image]
            如果return_probs=True，同时返回概率
        """
        # 确保是二维张量
        if text_features.dim() == 1:
            text_features = text_features.unsqueeze(0)
        if image_features.dim() == 1:
            image_features = image_features.unsqueeze(0)

        # 计算相似度
        similarity = text_features @ image_features.T

        # 应用logit缩放
        logit_scale = self.model.logit_scale.exp()
        logits = logit_scale * similarity

        if return_probs:
            # 计算概率
            probs = logits.softmax(dim=-1)
            return logits, probs

        return similarity

    def predict(self,
                image: Union[np.ndarray, Image.Image, List],
                text_options: List[str],
                return_probs: bool = True) -> Dict:
        """
        预测图像最匹配的文本

        参数:
            image: 输入图像
            text_options: 候选文本列表
            return_probs: 是否返回概率

        返回:
            包含预测结果的字典
        """
        # 编码图像和文本
        result = self.encode_batch(images=[image], texts=text_options)

        if result.logits_per_image is None:
            raise ValueError("编码失败，无法计算相似度")

        # 获取预测结果
        logits = result.logits_per_image[0]  # 第一张图像对所有文本的logits
        probs = result.probs[0] if result.probs is not None else None

        # 找到最匹配的文本
        if probs is not None:
            top_probs, top_indices = probs.topk(min(5, len(text_options)))
        else:
            top_probs, top_indices = logits.topk(min(5, len(text_options)))

        # 构建结果
        predictions = []
        for prob, idx in zip(top_probs, top_indices):
            predictions.append({
                "text": text_options[idx],
                "probability": float(prob),
                "logit": float(logits[idx])
            })

        result_dict = {
            "predictions": predictions,
            "top_prediction": predictions[0] if predictions else None,
            "logits": logits.cpu().numpy(),
            "probs": probs.cpu().numpy() if probs is not None else None
        }

        return result_dict

    def compute_similarity_single(self, text: str, image: Union[np.ndarray, Image.Image]) -> float:
        """
        计算单个文本和单个图像的相似度

        参数:
            text: 文本
            image: 图像

        返回:
            相似度得分 (0-100)
        """
        # 编码文本和图像
        text_features = self.encode_text(text)
        image_features = self.encode_image(image)

        # 计算相似度
        similarity = self.compute_similarity(text_features, image_features)

        # 转换为标量
        if similarity.dim() == 2 and similarity.shape[0] == 1 and similarity.shape[1] == 1:
            similarity = similarity[0, 0]

        # 将相似度缩放到0-100
        similarity_score = (similarity.item() + 1) * 50  # 假设相似度在-1到1之间

        return min(max(similarity_score, 0), 100)

    def extract_image_features_batch(self,
                                     image_paths: List[str],
                                     batch_size: int = 32,
                                     show_progress: bool = True) -> torch.Tensor:
        """
        批量提取图像特征

        参数:
            image_paths: 图像路径列表
            batch_size: 批处理大小
            show_progress: 是否显示进度

        返回:
            所有图像的特征，形状为 [n_images, feature_dim]
        """
        all_features = []

        # 计算批次数
        n_batches = (len(image_paths) + batch_size - 1) // batch_size

        if show_progress:
            from tqdm import tqdm
            pbar = tqdm(total=len(image_paths), desc="提取图像特征")

        for i in range(0, len(image_paths), batch_size):
            batch_paths = image_paths[i:i + batch_size]

            try:
                # 加载图像
                batch_images = []
                for img_path in batch_paths:
                    try:
                        img = Image.open(img_path).convert("RGB")
                        batch_images.append(img)
                    except Exception as e:
                        logger.warning(f"无法加载图像 {img_path}: {e}")
                        # 使用黑色图像作为占位符
                        batch_images.append(Image.new("RGB", (self.input_size[0], self.input_size[1]), (0, 0, 0)))

                # 提取特征
                batch_features = self.encode_image(batch_images)
                all_features.append(batch_features.cpu())

                if show_progress:
                    pbar.update(len(batch_images))

            except Exception as e:
                logger.error(f"批次 {i // batch_size} 处理失败: {e}")
                # 添加零特征作为占位符
                placeholder = torch.zeros(len(batch_paths), batch_features.shape[1]).cpu()
                all_features.append(placeholder)
                if show_progress:
                    pbar.update(len(batch_images))

        if show_progress:
            pbar.close()

        # 合并所有特征
        if all_features:
            return torch.cat(all_features, dim=0)
        else:
            return torch.tensor([])

    def extract_text_features_batch(self,
                                    texts: List[str],
                                    batch_size: int = 128,
                                    show_progress: bool = True) -> torch.Tensor:
        """
        批量提取文本特征

        参数:
            texts: 文本列表
            batch_size: 批处理大小
            show_progress: 是否显示进度

        返回:
            所有文本的特征，形状为 [n_texts, feature_dim]
        """
        all_features = []

        # 计算批次数
        n_batches = (len(texts) + batch_size - 1) // batch_size

        if show_progress:
            from tqdm import tqdm
            pbar = tqdm(total=len(texts), desc="提取文本特征")

        for i in range(0, len(texts), batch_size):
            batch_texts = texts[i:i + batch_size]

            try:
                # 提取特征
                batch_features = self.encode_text(batch_texts)
                all_features.append(batch_features.cpu())

                if show_progress:
                    pbar.update(len(batch_texts))

            except Exception as e:
                logger.error(f"批次 {i // batch_size} 处理失败: {e}")
                # 添加零特征作为占位符
                if all_features:
                    placeholder = torch.zeros(len(batch_texts), all_features[0].shape[1]).cpu()
                else:
                    placeholder = torch.zeros(len(batch_texts), 512).cpu()  # 假设维度为512
                all_features.append(placeholder)
                if show_progress:
                    pbar.update(len(batch_texts))

        if show_progress:
            pbar.close()

        # 合并所有特征
        if all_features:
            return torch.cat(all_features, dim=0)
        else:
            return torch.tensor([])

    def save_features(self,
                      features: torch.Tensor,
                      file_path: str,
                      metadata: Optional[Dict] = None):
        """
        保存特征到文件

        参数:
            features: 特征张量
            file_path: 文件路径
            metadata: 元数据
        """
        data = {
            "features": features.cpu().numpy(),
            "metadata": metadata or {}
        }

        if file_path.endswith(".npy"):
            np.save(file_path, data)
        elif file_path.endswith(".npz"):
            np.savez(file_path, **data)
        elif file_path.endswith(".pt"):
            torch.save(data, file_path)
        else:
            # 默认使用npy
            np.save(file_path, data)

        logger.info(f"特征已保存到: {file_path}")

    def load_features(self, file_path: str) -> Dict:
        """
        从文件加载特征

        参数:
            file_path: 文件路径

        返回:
            包含特征和元数据的字典
        """
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"特征文件不存在: {file_path}")

        if file_path.endswith(".npy"):
            data = np.load(file_path, allow_pickle=True).item()
        elif file_path.endswith(".npz"):
            data = dict(np.load(file_path, allow_pickle=True))
        elif file_path.endswith(".pt"):
            data = torch.load(file_path, map_location="cpu")
        else:
            raise ValueError(f"不支持的文件格式: {file_path}")

        # 转换为张量
        if "features" in data and isinstance(data["features"], np.ndarray):
            data["features"] = torch.from_numpy(data["features"])

        return data

    def get_model_info(self) -> Dict:
        """获取模型信息"""
        info = {
            "model_name": self.model_name,
            "device": str(self.device),
            "input_size": self.input_size,
            "jit": self.jit,
            "cache_dir": self.cache_dir
        }

        # 添加模型参数信息
        if hasattr(self.model, 'visual'):
            visual_params = sum(p.numel() for p in self.model.visual.parameters())
            info["visual_params"] = visual_params

        if hasattr(self.model, 'transformer'):
            text_params = sum(p.numel() for p in self.model.transformer.parameters())
            info["text_params"] = text_params

        total_params = sum(p.numel() for p in self.model.parameters())
        info["total_params"] = total_params

        return info

    def warmup(self, n_iterations: int = 10):
        """
        预热模型（运行几次推理以初始化）

        参数:
            n_iterations: 预热迭代次数
        """
        logger.info(f"预热模型 ({n_iterations} 次迭代)...")

        # 创建虚拟输入
        dummy_text = ["a photo of a cat", "a picture of a dog"]
        dummy_image = np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8)

        for i in range(n_iterations):
            try:
                # 编码文本和图像
                text_features = self.encode_text(dummy_text)
                image_features = self.encode_image(dummy_image)

                # 计算相似度
                _ = self.compute_similarity(text_features, image_features)

                if i % 5 == 0:
                    logger.debug(f"预热迭代 {i + 1}/{n_iterations}")

            except Exception as e:
                logger.warning(f"预热迭代 {i + 1} 失败: {e}")

        logger.info("模型预热完成")


# 高级功能：零样本分类器
class ZeroShotClassifier:
    """基于CLIP的零样本分类器"""

    def __init__(self, clip_model: CLIPModelWrapper):
        """
        初始化零样本分类器

        参数:
            clip_model: CLIP模型包装器
        """
        self.clip_model = clip_model
        self.class_names = None
        self.text_features = None

    def set_classes(self, class_names: List[str], template: str = "a photo of a {}"):
        """
        设置分类类别

        参数:
            class_names: 类别名称列表
            template: 文本模板，用于生成类别描述
        """
        self.class_names = class_names

        # 使用模板生成类别描述
        class_descriptions = [template.format(cls) for cls in class_names]

        # 提取文本特征
        self.text_features = self.clip_model.encode_text(class_descriptions)

        logger.info(f"设置了 {len(class_names)} 个类别")

    def classify(self, image: Union[np.ndarray, Image.Image], top_k: int = 5) -> Dict:
        """
        对图像进行分类

        参数:
            image: 输入图像
            top_k: 返回前k个预测结果

        返回:
            分类结果字典
        """
        if self.text_features is None:
            raise ValueError("请先使用 set_classes() 设置类别")

        # 提取图像特征
        image_features = self.clip_model.encode_image(image)

        # 计算相似度
        similarity = self.clip_model.compute_similarity(self.text_features, image_features)

        # 计算概率
        logit_scale = self.clip_model.model.logit_scale.exp()
        logits = logit_scale * similarity

        if similarity.dim() == 2 and similarity.shape[0] > 1 and similarity.shape[1] == 1:
            logits = logits.squeeze(1)

        probs = F.softmax(logits, dim=0)

        # 获取top-k预测
        top_probs, top_indices = probs.topk(min(top_k, len(self.class_names)))

        # 构建结果
        predictions = []
        for prob, idx in zip(top_probs, top_indices):
            predictions.append({
                "class_name": self.class_names[idx],
                "probability": float(prob),
                "class_idx": int(idx)
            })

        return {
            "predictions": predictions,
            "top_prediction": predictions[0] if predictions else None,
            "probs": probs.cpu().numpy()
        }

    def classify_batch(self, images: List, top_k: int = 5) -> List[Dict]:
        """
        批量分类图像

        参数:
            images: 图像列表
            top_k: 返回前k个预测结果

        返回:
            分类结果列表
        """
        results = []
        for img in images:
            result = self.classify(img, top_k)
            results.append(result)

        return results


# 使用示例
if __name__ == "__main__":
    print("=== CLIP模型集成测试 ===")

    # 创建CLIP模型包装器
    try:
        clip_wrapper = CLIPModelWrapper(
            model_name="ViT-B/32",
            device="cuda" if torch.cuda.is_available() else "cpu"
        )

        # 获取模型信息
        model_info = clip_wrapper.get_model_info()
        print("模型信息:")
        for key, value in model_info.items():
            print(f"  {key}: {value}")

        # 测试文本编码
        print("\n1. 测试文本编码...")
        texts = ["a cat", "a dog", "a car", "a tree"]
        text_features = clip_wrapper.encode_text(texts)
        print(f"  文本特征形状: {text_features.shape}")

        # 创建测试图像
        print("\n2. 创建测试图像...")
        test_image = np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8)

        # 测试图像编码
        print("   测试图像编码...")
        image_features = clip_wrapper.encode_image(test_image)
        print(f"   图像特征形状: {image_features.shape}")

        # 测试相似度计算
        print("\n3. 测试相似度计算...")
        similarity = clip_wrapper.compute_similarity(text_features, image_features)
        print(f"   相似度矩阵形状: {similarity.shape}")

        # 测试预测
        print("\n4. 测试预测...")
        prediction = clip_wrapper.predict(test_image, texts)
        print(f"   预测结果: {prediction['top_prediction']}")

        # 测试零样本分类
        print("\n5. 测试零样本分类...")
        classifier = ZeroShotClassifier(clip_wrapper)
        class_names = ["cat", "dog", "bird", "car", "tree", "house"]
        classifier.set_classes(class_names)

        classification = classifier.classify(test_image)
        print(f"   分类结果: {classification['top_prediction']}")

        print("\n✅ 所有测试通过!")

    except Exception as e:
        print(f"❌ 测试失败: {e}")
        import traceback

        traceback.print_exc()

        print("\n依赖安装指南:")
        print("1. 安装CLIP库: pip install git+https://github.com/openai/CLIP.git")
        print("2. 安装PyTorch: 根据你的CUDA版本从 https://pytorch.org 安装")
        print("3. 其他依赖: pip install numpy pillow tqdm")




# 在你的关键帧选择器中集成CLIP
class EnhancedKeyframeSelector:
    def __init__(self, clip_model_path=None):
        # 初始化CLIP模型
        self.clip_model = CLIPModelWrapper(
            model_name="ViT-B/32",
            model_path=clip_model_path,
            device="cuda" if torch.cuda.is_available() else "cpu"
        )

        # 预热模型
        self.clip_model.warmup()

    def extract_noun_features(self, nouns_list):
        """为名词列表提取CLIP特征"""
        texts = [noun["text"] for noun in nouns_list]
        text_features = self.clip_model.encode_text(texts)

        # 将特征添加到名词字典中
        for i, noun in enumerate(nouns_list):
            noun["clip_feature"] = text_features[i]

        return nouns_list

    def compute_frame_similarity(self, frame_features, noun_features):
        """计算帧特征和名词特征的相似度"""
        # 假设frame_features形状为 [n_frames, feature_dim]
        # noun_features形状为 [n_nouns, feature_dim]
        similarity = self.clip_model.compute_similarity(noun_features, frame_features)
        return similarity

    def detect_objects_in_frame(self, frame, detector, clip_model):
        """检测帧中的物体并提取CLIP特征"""
        # 使用YOLO检测物体
        detections = detector.detect(frame, extract_crops=True)

        object_features = []
        object_info = []

        for det in detections:
            if det.cropped_image is not None:
                # 提取物体图像的CLIP特征
                obj_feature = clip_model.encode_image(det.cropped_image)
                object_features.append(obj_feature)

                object_info.append({
                    "bbox": det.bbox,
                    "class_name": det.class_name,
                    "confidence": det.confidence,
                    "feature": obj_feature
                })

        if object_features:
            object_features = torch.stack(object_features, dim=0)

        return object_features, object_info