import cv2
import numpy as np
import torch
import torchvision
from typing import List, Dict, Tuple, Optional, Union
import os
import sys
from dataclasses import dataclass
from PIL import Image
import time
from pathlib import Path


@dataclass
class DetectionResult:
    """检测结果数据类"""
    bbox: List[int]  # [x1, y1, x2, y2]
    confidence: float  # 置信度
    class_id: int  # 类别ID
    class_name: str  # 类别名称
    cropped_image: Optional[np.ndarray] = None  # 裁剪的图像区域

    def __post_init__(self):
        # 确保边界框坐标为整数
        self.bbox = [int(coord) for coord in self.bbox]


class YOLODetector:
    def __init__(self,
                 model_type: str = "yolov8",
                 model_path: Optional[str] = None,
                 device: str = "cuda",
                 conf_threshold: float = 0.5,
                 iou_threshold: float = 0.45,
                 max_detections: int = 100,
                 class_names: Optional[List[str]] = None):
        """
        初始化YOLO检测器

        参数:
            model_type: 模型类型，支持 "yolov5" 或 "yolov8"
            model_path: 模型权重文件路径，如果为None则使用默认模型
            device: 设备类型，"cuda" 或 "cpu"
            conf_threshold: 置信度阈值
            iou_threshold: IOU阈值（NMS用）
            max_detections: 最大检测数量
            class_names: 自定义类别名称列表
        """
        self.model_type = model_type.lower()
        self.model_path = model_path
        self.device = self._get_device(device)
        self.conf_threshold = conf_threshold
        self.iou_threshold = iou_threshold
        self.max_detections = max_detections

        # COCO数据集的默认类别名称（80类）
        self.default_coco_classes = [
            'person', 'bicycle', 'car', 'motorcycle', 'airplane', 'bus', 'train', 'truck', 'boat',
            'traffic light', 'fire hydrant', 'stop sign', 'parking meter', 'bench', 'bird', 'cat',
            'dog', 'horse', 'sheep', 'cow', 'elephant', 'bear', 'zebra', 'giraffe', 'backpack',
            'umbrella', 'handbag', 'tie', 'suitcase', 'frisbee', 'skis', 'snowboard', 'sports ball',
            'kite', 'baseball bat', 'baseball glove', 'skateboard', 'surfboard', 'tennis racket',
            'bottle', 'wine glass', 'cup', 'fork', 'knife', 'spoon', 'bowl', 'banana', 'apple',
            'sandwich', 'orange', 'broccoli', 'carrot', 'hot dog', 'pizza', 'donut', 'cake',
            'chair', 'couch', 'potted plant', 'bed', 'dining table', 'toilet', 'tv', 'laptop',
            'mouse', 'remote', 'keyboard', 'cell phone', 'microwave', 'oven', 'toaster', 'sink',
            'refrigerator', 'book', 'clock', 'vase', 'scissors', 'teddy bear', 'hair drier', 'toothbrush'
        ]

        # 使用自定义类别名称或默认COCO类别
        self.class_names = class_names if class_names else self.default_coco_classes

        # 模型和预处理器
        self.model = None
        self.preprocess = None

        # 加载模型
        self._load_model()

        # 性能统计
        self.inference_time = 0
        self.frame_count = 0

        print(f"YOLO检测器初始化完成 - 类型: {self.model_type}, 设备: {self.device}")

    def _get_device(self, device_str: str) -> torch.device:
        """获取可用的PyTorch设备"""
        if device_str.lower() == "cuda" and torch.cuda.is_available():
            device = torch.device("cuda")
            print(f"使用CUDA设备: {torch.cuda.get_device_name(0)}")
            print(f"CUDA内存: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB")
        else:
            device = torch.device("cpu")
            print("使用CPU设备")
        return device

    def _load_model(self):
        """加载YOLO模型"""
        print(f"正在加载 {self.model_type} 模型...")

        try:
            if self.model_type == "yolov8":
                self._load_yolov8()
            elif self.model_type == "yolov5":
                self._load_yolov5()
            else:
                raise ValueError(f"不支持的模型类型: {self.model_type}，支持: 'yolov5' 或 'yolov8'")

            # 设置模型为评估模式
            self.model.eval()

            # 将模型移动到指定设备
            self.model.to(self.device)

            # 预热模型（运行一次推理以初始化）
            self._warmup_model()

            print(f"{self.model_type} 模型加载成功")

        except Exception as e:
            print(f"模型加载失败: {e}")
            # 尝试从本地文件加载
            if self.model_path and os.path.exists(self.model_path):
                print(f"尝试从本地文件加载: {self.model_path}")
                try:
                    # 尝试使用PyTorch加载自定义权重
                    if self.model_type == "yolov5":
                        self._load_custom_yolov5()
                    else:
                        self._load_custom_yolov8()
                except Exception as e2:
                    print(f"从本地文件加载也失败: {e2}")
                    raise
            else:
                raise

    def _load_yolov8(self):
        """加载YOLOv8模型"""
        try:
            from ultralytics import YOLO

            if self.model_path:
                # 从指定路径加载模型
                model = YOLO(self.model_path)
            else:
                # 加载预训练模型
                model = YOLO('yolov8n.pt')  # 也可以选择 yolov8s.pt, yolov8m.pt, yolov8l.pt, yolov8x.pt

            # 获取模型
            self.model = model.model

            # YOLOv8没有单独的前处理，我们创建自己的
            self.input_size = 640  # YOLOv8默认输入尺寸
            self.preprocess = self._create_preprocessor()

        except ImportError:
            print("未安装ultralytics库，请运行: pip install ultralytics")
            raise

    def _load_yolov5(self):
        """加载YOLOv5模型"""
        try:
            import yolov5

            if self.model_path:
                # 从指定路径加载模型
                model = yolov5.load(self.model_path, device=self.device)
            else:
                # 加载预训练模型
                model = yolov5.load('yolov5s.pt',
                                    device=self.device)  # 也可以选择 yolov5n.pt, yolov5m.pt, yolov5l.pt, yolov5x.pt

            self.model = model

            # YOLOv5自动处理预处理
            # 但我们还是创建自己的以保持一致性
            self.input_size = 640  # YOLOv5默认输入尺寸
            self.preprocess = self._create_preprocessor()

        except ImportError:
            print("未安装yolov5库，请运行: pip install yolov5")

            # 尝试使用torch hub加载
            try:
                print("尝试使用torch hub加载YOLOv5...")
                model = torch.hub.load('ultralytics/yolov5', 'yolov5s', pretrained=True)
                self.model = model
                self.input_size = 640
                self.preprocess = self._create_preprocessor()
            except Exception as e:
                print(f"Torch hub加载也失败: {e}")
                raise

    def _load_custom_yolov5(self):
        """加载自定义YOLOv5模型"""
        try:
            # 尝试多种方式加载
            if self.model_path.endswith('.pt'):
                # PyTorch权重文件
                model = torch.load(self.model_path, map_location=self.device)

                # 检查是否是YOLOv5模型
                if isinstance(model, dict) and 'model' in model:
                    # 这是YOLOv5的训练检查点
                    from models.yolo import Model

                    # 需要YOLOv5的模型定义，这里简化处理
                    # 实际应用中应该使用yolov5库
                    self.model = model['model']
                else:
                    # 假设是直接的模型权重
                    self.model = model

                self.input_size = 640
                self.preprocess = self._create_preprocessor()

            else:
                raise ValueError(f"不支持的模型文件格式: {self.model_path}")

        except Exception as e:
            print(f"自定义YOLOv5模型加载失败: {e}")
            raise

    def _load_custom_yolov8(self):
        """加载自定义YOLOv8模型"""
        try:
            if self.model_path.endswith('.pt'):
                # 使用ultralytics加载
                from ultralytics import YOLO
                model = YOLO(self.model_path)
                self.model = model.model
                self.input_size = 640
                self.preprocess = self._create_preprocessor()
            else:
                raise ValueError(f"不支持的模型文件格式: {self.model_path}")

        except Exception as e:
            print(f"自定义YOLOv8模型加载失败: {e}")
            raise

    def _create_preprocessor(self):
        """创建图像预处理器"""

        def preprocess(image: np.ndarray) -> Tuple[np.ndarray, Tuple[float, float], Tuple[int, int]]:
            """
            预处理图像

            返回:
                processed_image: 处理后的图像
                scale_factor: (width_scale, height_scale)
                original_size: (original_height, original_width)
            """
            # 获取原始尺寸
            original_height, original_width = image.shape[:2]
            original_size = (original_height, original_width)

            # 转换颜色空间 BGR -> RGB
            image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

            # 调整大小并保持宽高比
            target_size = self.input_size
            h, w = image_rgb.shape[:2]

            # 计算缩放因子
            scale = min(target_size / h, target_size / w)
            new_h, new_w = int(h * scale), int(w * scale)

            # 调整大小
            resized = cv2.resize(image_rgb, (new_w, new_h), interpolation=cv2.INTER_LINEAR)

            # 创建画布并填充
            canvas = np.full((target_size, target_size, 3), 114, dtype=np.uint8)
            canvas[:new_h, :new_w] = resized

            # 归一化
            canvas = canvas.astype(np.float32) / 255.0

            # 转换通道顺序 HWC -> CHW
            canvas = canvas.transpose(2, 0, 1)

            # 添加批次维度
            canvas = np.expand_dims(canvas, axis=0)

            # 计算缩放因子
            width_scale = original_width / new_w
            height_scale = original_height / new_h
            scale_factor = (width_scale, height_scale)

            return canvas, scale_factor, original_size

        return preprocess

    def _warmup_model(self):
        """预热模型（运行一次推理以初始化）"""
        print("正在预热模型...")
        dummy_input = torch.randn(1, 3, self.input_size, self.input_size).to(self.device)
        with torch.no_grad():
            if self.model_type == "yolov8":
                # YOLOv8的输出格式
                _ = self.model(dummy_input)
            else:
                # YOLOv5的输出格式
                _ = self.model(dummy_input)
        print("模型预热完成")

    def detect(self, image: Union[np.ndarray, str],
               extract_crops: bool = True,
               return_image: bool = False) -> List[DetectionResult]:
        """
        检测图像中的物体

        参数:
            image: 输入图像（numpy数组）或图像文件路径
            extract_crops: 是否提取裁剪图像
            return_image: 是否在结果中包含图像

        返回:
            检测结果列表
        """
        # 记录开始时间
        start_time = time.time()

        # 加载图像（如果是文件路径）
        if isinstance(image, str):
            if not os.path.exists(image):
                raise FileNotFoundError(f"图像文件不存在: {image}")
            image = cv2.imread(image)
            if image is None:
                raise ValueError(f"无法读取图像文件: {image}")

        # 确保图像是BGR格式
        if len(image.shape) == 2:  # 灰度图
            image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
        elif image.shape[2] == 4:  # RGBA
            image = cv2.cvtColor(image, cv2.COLOR_RGBA2BGR)
        elif image.shape[2] == 3:  # 假设是BGR或RGB
            # 检查是否是RGB（PIL格式）
            if image[:, :, 0].mean() > image[:, :, 2].mean():
                # 可能是RGB，转换为BGR
                image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)

        original_image = image.copy()

        # 预处理
        processed_image, scale_factor, original_size = self.preprocess(image)

        # 转换为Tensor
        input_tensor = torch.from_numpy(processed_image).to(self.device)

        # 推理
        with torch.no_grad():
            if self.model_type == "yolov8":
                outputs = self.model(input_tensor)
                detections = self._process_yolov8_outputs(outputs, scale_factor, original_size)
            else:
                outputs = self.model(input_tensor)
                detections = self._process_yolov5_outputs(outputs, scale_factor, original_size)

        # 应用NMS和置信度阈值过滤
        detections = self._filter_detections(detections)

        # 提取裁剪图像
        if extract_crops:
            self._extract_crops(detections, original_image)

        # 更新性能统计
        self.inference_time += time.time() - start_time
        self.frame_count += 1

        # 准备返回结果
        results = []
        for det in detections:
            result = DetectionResult(
                bbox=det["bbox"],
                confidence=det["confidence"],
                class_id=det["class_id"],
                class_name=self.class_names[det["class_id"]] if det["class_id"] < len(
                    self.class_names) else f"class_{det['class_id']}"
            )

            if extract_crops and "crop" in det:
                result.cropped_image = det["crop"]

            results.append(result)

        # 如果需要返回图像，可以添加
        if return_image:
            # 在图像上绘制检测框
            annotated_image = self.draw_detections(original_image, results)
            return results, annotated_image

        return results

    def _process_yolov8_outputs(self, outputs, scale_factor, original_size):
        """处理YOLOv8输出"""
        detections = []

        # YOLOv8的输出格式: (batch, num_detections, 5 + num_classes)
        if isinstance(outputs, (list, tuple)):
            # 可能是多尺度输出
            if len(outputs) > 0:
                outputs = outputs[0]

        if isinstance(outputs, torch.Tensor):
            # 移除批次维度
            if outputs.dim() == 3 and outputs.shape[0] == 1:
                outputs = outputs.squeeze(0)

            # 输出形状: (num_detections, 5 + num_classes)
            for det in outputs:
                # 前4个是边界框: x_center, y_center, width, height (归一化到0-1)
                # 第5个是置信度
                # 后面是类别概率

                # 获取类别概率
                class_probs = det[5:]
                if len(class_probs) > 0:
                    # 获取最大概率的类别
                    class_conf, class_id = torch.max(class_probs, 0)

                    # 计算总置信度
                    conf = det[4] * class_conf

                    # 过滤低置信度检测
                    if conf < self.conf_threshold:
                        continue

                    # 反归一化边界框
                    x_center, y_center, w, h = det[:4].cpu().numpy()

                    # 转换为绝对坐标
                    img_h, img_w = original_size
                    scale_w, scale_h = scale_factor

                    # 注意：YOLO输出是相对于输入图像的归一化坐标，需要先缩放到预处理后的图像尺寸
                    # 然后调整回原始图像尺寸

                    # 预处理后的图像尺寸
                    prep_h, prep_w = self.input_size, self.input_size

                    # 缩放边界框到预处理图像尺寸
                    x_center *= prep_w
                    y_center *= prep_h
                    w *= prep_w
                    h *= prep_h

                    # 转换为(x1, y1, x2, y2)格式
                    x1 = x_center - w / 2
                    y1 = y_center - h / 2
                    x2 = x_center + w / 2
                    y2 = y_center + h / 2

                    # 调整到原始图像尺寸（考虑填充）
                    x1 = max(0, x1 * scale_w)
                    y1 = max(0, y1 * scale_h)
                    x2 = min(img_w, x2 * scale_w)
                    y2 = min(img_h, y2 * scale_h)

                    # 确保边界框有效
                    if x2 <= x1 or y2 <= y1:
                        continue

                    detections.append({
                        "bbox": [x1, y1, x2, y2],
                        "confidence": float(conf),
                        "class_id": int(class_id)
                    })

        return detections

    def _process_yolov5_outputs(self, outputs, scale_factor, original_size):
        """处理YOLOv5输出"""
        detections = []

        # YOLOv5的输出格式: (batch, num_detections, 6)
        # 每行: [x1, y1, x2, y2, confidence, class_id]

        if isinstance(outputs, torch.Tensor):
            # 移除批次维度
            if outputs.dim() == 3 and outputs.shape[0] == 1:
                outputs = outputs.squeeze(0)

            for det in outputs:
                x1, y1, x2, y2, conf, class_id = det[:6]

                # 过滤低置信度
                if conf < self.conf_threshold:
                    continue

                # 反归一化边界框
                # YOLOv5输出已经是相对于预处理图像的绝对坐标
                img_h, img_w = original_size
                scale_w, scale_h = scale_factor

                # 调整到原始图像尺寸
                x1 = max(0, float(x1) * scale_w)
                y1 = max(0, float(y1) * scale_h)
                x2 = min(img_w, float(x2) * scale_w)
                y2 = min(img_h, float(y2) * scale_h)

                # 确保边界框有效
                if x2 <= x1 or y2 <= y1:
                    continue

                detections.append({
                    "bbox": [x1, y1, x2, y2],
                    "confidence": float(conf),
                    "class_id": int(class_id)
                })

        return detections

    def _filter_detections(self, detections):
        """过滤检测结果（NMS和置信度阈值）"""
        if not detections:
            return []

        # 按置信度排序
        detections.sort(key=lambda x: x["confidence"], reverse=True)

        # 执行简单的NMS
        filtered = []
        while detections:
            # 选择置信度最高的检测
            best = detections.pop(0)
            filtered.append(best)

            # 移除与当前检测重叠度高的检测
            i = 0
            while i < len(detections):
                current = detections[i]
                iou = self._calculate_iou(best["bbox"], current["bbox"])

                # 如果IOU超过阈值，移除该检测
                if iou > self.iou_threshold:
                    detections.pop(i)
                else:
                    i += 1

        # 限制最大检测数量
        filtered = filtered[:self.max_detections]

        return filtered

    def _calculate_iou(self, box1, box2):
        """计算两个边界框的IOU"""
        x1 = max(box1[0], box2[0])
        y1 = max(box1[1], box2[1])
        x2 = min(box1[2], box2[2])
        y2 = min(box1[3], box2[3])

        # 计算交集面积
        inter_area = max(0, x2 - x1) * max(0, y2 - y1)

        # 计算并集面积
        box1_area = (box1[2] - box1[0]) * (box1[3] - box1[1])
        box2_area = (box2[2] - box2[0]) * (box2[3] - box2[1])
        union_area = box1_area + box2_area - inter_area

        # 计算IOU
        iou = inter_area / union_area if union_area > 0 else 0

        return iou

    def _extract_crops(self, detections, image):
        """从图像中提取检测区域的裁剪"""
        for det in detections:
            bbox = det["bbox"]
            x1, y1, x2, y2 = [int(coord) for coord in bbox]

            # 确保边界框在图像范围内
            h, w = image.shape[:2]
            x1 = max(0, x1)
            y1 = max(0, y1)
            x2 = min(w, x2)
            y2 = min(h, y2)

            # 提取裁剪
            if x2 > x1 and y2 > y1:
                crop = image[y1:y2, x1:x2]
                det["crop"] = crop

    def draw_detections(self, image: np.ndarray, detections: List[DetectionResult]) -> np.ndarray:
        """
        在图像上绘制检测结果

        参数:
            image: 原始图像
            detections: 检测结果列表

        返回:
            绘制了检测框的图像
        """
        # 创建颜色映射
        colors = self._generate_colors(len(self.class_names))

        # 复制图像
        result = image.copy()

        for det in detections:
            bbox = det.bbox
            class_name = det.class_name
            confidence = det.confidence

            # 颜色
            color = colors[det.class_id % len(colors)]

            # 绘制边界框
            x1, y1, x2, y2 = bbox
            cv2.rectangle(result, (x1, y1), (x2, y2), color, 2)

            # 创建标签文本
            label = f"{class_name}: {confidence:.2f}"

            # 计算文本大小
            font = cv2.FONT_HERSHEY_SIMPLEX
            font_scale = 0.5
            thickness = 1

            # 获取文本大小
            (text_width, text_height), baseline = cv2.getTextSize(label, font, font_scale, thickness)

            # 绘制文本背景
            cv2.rectangle(result,
                          (x1, y1 - text_height - 10),
                          (x1 + text_width, y1),
                          color, -1)

            # 绘制文本
            cv2.putText(result, label,
                        (x1, y1 - 5),
                        font, font_scale, (255, 255, 255), thickness)

        return result

    def _generate_colors(self, n):
        """生成n个颜色"""
        import colorsys
        colors = []
        for i in range(n):
            hue = i / n
            rgb = colorsys.hsv_to_rgb(hue, 1.0, 1.0)
            color = tuple(int(c * 255) for c in rgb)
            colors.append(color)
        return colors

    def get_performance_stats(self):
        """获取性能统计信息"""
        if self.frame_count == 0:
            return {
                "total_frames": 0,
                "total_time": 0,
                "avg_fps": 0,
                "avg_inference_time": 0
            }

        avg_inference_time = self.inference_time / self.frame_count
        avg_fps = 1.0 / avg_inference_time if avg_inference_time > 0 else 0

        return {
            "total_frames": self.frame_count,
            "total_time": self.inference_time,
            "avg_fps": avg_fps,
            "avg_inference_time": avg_inference_time * 1000  # 转换为毫秒
        }

    def reset_stats(self):
        """重置性能统计"""
        self.inference_time = 0
        self.frame_count = 0

    def get_model_info(self):
        """获取模型信息"""
        if self.model is None:
            return "模型未加载"

        info = {
            "model_type": self.model_type,
            "device": str(self.device),
            "input_size": self.input_size,
            "num_classes": len(self.class_names),
            "conf_threshold": self.conf_threshold,
            "iou_threshold": self.iou_threshold
        }

        # 添加模型参数数量
        if hasattr(self.model, 'parameters'):
            total_params = sum(p.numel() for p in self.model.parameters())
            trainable_params = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
            info["total_params"] = total_params
            info["trainable_params"] = trainable_params

        return info


# 使用示例
if __name__ == "__main__":
    # 测试图像路径
    test_image_path = "1.jpg"  # 替换为实际图像路径

    # 检查图像是否存在
    if not os.path.exists(test_image_path):
        print(f"测试图像不存在: {test_image_path}")
        print("创建测试图像...")
        # 创建一个简单的测试图像
        test_image = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
        cv2.imwrite(test_image_path, test_image)

    print("=== YOLO物体检测器测试 ===")

    # 创建检测器（使用默认模型）
    # print("\n1. 创建YOLOv8检测器...")
    # try:
    #     detector = YOLODetector(model_type="yolov8",
    #                             model_path="/mnt/sdc/weiguanzhao/yolo/yolov8n.pt",
    #                             device="cuda", conf_threshold=0.25)
    #
    #     # 检测图像
    #     print(f"\n2. 检测图像: {test_image_path}")
    #     results = detector.detect(test_image_path, extract_crops=True, return_image=True)
    #
    #     if isinstance(results, tuple) and len(results) == 2:
    #         detections, annotated_image = results
    #         print(f"\n3. 检测到 {len(detections)} 个物体:")
    #
    #         for i, det in enumerate(detections):
    #             print(f"   {i + 1}. {det.class_name} (置信度: {det.confidence:.2f}), "
    #                   f"边界框: {det.bbox}")
    #
    #         # 显示结果
    #         # cv2.imshow("检测结果", annotated_image)
    #         # cv2.waitKey(0)
    #         # cv2.destroyAllWindows()
    #
    #         # 保存结果
    #         output_path = "detection_result.jpg"
    #         cv2.imwrite(output_path, annotated_image)
    #         print(f"\n4. 结果保存到: {output_path}")
    #
    #         # 显示性能统计
    #         stats = detector.get_performance_stats()
    #         print(f"\n5. 性能统计:")
    #         for key, value in stats.items():
    #             print(f"   {key}: {value}")
    #
    #         # 显示模型信息
    #         model_info = detector.get_model_info()
    #         print(f"\n6. 模型信息:")
    #         for key, value in model_info.items():
    #             print(f"   {key}: {value}")
    #
    #     else:
    #         print("检测失败或返回格式不正确")

    # except Exception as e:
    #     print(f"YOLOv8检测失败: {e}")
    #     print("\n尝试使用YOLOv5...")

    try:
        detector = YOLODetector(model_type="yolov5",
                                model_path="/mnt/sdc/weiguanzhao/yolo/yolov5s.pt",
                                device="cpu", conf_threshold=0.1)

        # 检测图像
        results = detector.detect(test_image_path, extract_crops=False)

        print(f"\n检测到 {len(results)} 个物体:")
        for i, det in enumerate(results):
            print(f"  {i + 1}. {det.class_name} (置信度: {det.confidence:.2f})")

    except Exception as e2:
        print(f"YOLOv5检测也失败: {e2}")
        print("\n请确保已安装必要的依赖:")
        print("  pip install ultralytics  # 用于YOLOv8")
        print("  pip install yolov5       # 用于YOLOv5")
        print("或使用torch hub:")
        print("  pip install torch torchvision")