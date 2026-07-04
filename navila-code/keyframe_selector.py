import numpy as np
from typing import List, Dict, Tuple, Set
import torch
import torch.nn.functional as F


class KeyframeSelector:
    def __init__(self, clip_model, detector_model, threshold=0.3):
        """
        初始化关键帧选择器

        参数:
            clip_model: 预训练的CLIP模型
            detector_model: 物体检测模型
            threshold: 相似度阈值，默认0.3
        """
        self.clip_model = clip_model
        self.detector_model = detector_model
        self.threshold = threshold

    def extract_nouns_from_text(self, instruction_text: str) -> List[Dict]:
        """
        步骤1: 名词提取与处理
        从指令文本中提取名词短语，并区分场景和物体

        参数:
            instruction_text: 指令文本

        返回:
            nouns_list: 名词字典列表，每个字典包含名词文本、类型和CLIP特征
        """
        # 这里需要实际的名词提取实现
        # 伪代码：解析指令文本，区分场景和物体
        nouns_list = []

        # 示例：模拟名词提取结果
        # 实际实现可能需要使用NLP工具（如spaCy、NLTK等）
        # nouns_list = [
        #     {"text": "park", "type": "scene", "feature": clip_feature_1},
        #     {"text": "dog", "type": "object", "feature": clip_feature_2},
        #     {"text": "ball", "type": "object", "feature": clip_feature_3},
        # ]

        return nouns_list

    def encode_nouns(self, nouns_list: List[Dict]) -> List[Dict]:
        """
        为每个名词编码CLIP特征

        参数:
            nouns_list: 名词字典列表

        返回:
            添加了CLIP特征的名词列表
        """
        for noun in nouns_list:
            # 使用CLIP文本编码器获取文本特征
            # 这里需要根据实际CLIP模型实现
            # text_features = self.clip_model.encode_text([noun["text"]])
            # noun["feature"] = text_features[0]
            pass

        return nouns_list

    def process_video_frames(self, video_path: str, frame_interval: int = 1) -> List[Dict]:
        """
        步骤2: 视频帧处理
        解码视频并提取每帧的特征

        参数:
            video_path: 视频文件路径
            frame_interval: 帧采样间隔

        返回:
            frames_data: 帧数据列表，每帧包含整图特征和检测到的物体特征
        """
        frames_data = []

        # 这里需要实际的视频解码实现
        # 可以使用OpenCV、decord等库

        # 伪代码步骤：
        # 1. 解码视频，获取帧列表 F = {f1, f2, ..., fN}
        # 2. 为每帧预计算：
        #    - 整图CLIP特征 v_img_i
        #    - 使用检测器检测物体，得到物体列表 O_i
        #    - 为每个检测物体提取CLIP特征 v_obj_ij

        # 示例结构：
        # frame_data = {
        #     "frame_idx": i,
        #     "image_feature": v_img_i,  # 整图CLIP特征
        #     "detected_objects": [
        #         {"bbox": [x1, y1, x2, y2], "feature": v_obj_i1},
        #         {"bbox": [x1, y1, x2, y2], "feature": v_obj_i2},
        #         ...
        #     ]
        # }

        return frames_data

    def compute_cosine_similarity(self, feature1: np.ndarray, feature2: np.ndarray) -> float:
        """
        计算两个特征的余弦相似度

        参数:
            feature1: 特征向量1
            feature2: 特征向量2

        返回:
            余弦相似度得分
        """
        # 归一化特征向量
        norm1 = np.linalg.norm(feature1)
        norm2 = np.linalg.norm(feature2)

        if norm1 == 0 or norm2 == 0:
            return 0.0

        similarity = np.dot(feature1, feature2) / (norm1 * norm2)
        return float(similarity)

    def compute_similarity_matrix(self, nouns_list: List[Dict], frames_data: List[Dict]) -> np.ndarray:
        """
        步骤3: 名词-帧相似度矩阵计算

        参数:
            nouns_list: 名词列表（已编码特征）
            frames_data: 帧数据列表

        返回:
            similarity_matrix: M×N相似度矩阵，M为名词数，N为帧数
        """
        M = len(nouns_list)  # 名词数量
        N = len(frames_data)  # 帧数量

        # 初始化相似度矩阵
        similarity_matrix = np.zeros((M, N))

        for k, noun in enumerate(nouns_list):
            noun_feature = noun["feature"]
            noun_type = noun["type"]  # "scene" 或 "object"

            for i, frame_data in enumerate(frames_data):
                if noun_type == "scene":
                    # 场景名词：与整图特征计算相似度
                    frame_feature = frame_data["image_feature"]
                    similarity = self.compute_cosine_similarity(noun_feature, frame_feature)
                    similarity_matrix[k, i] = similarity

                else:  # 物体名词
                    # 初始化最高分
                    max_similarity = 0

                    # 遍历帧中检测到的所有物体
                    for obj in frame_data.get("detected_objects", []):
                        obj_feature = obj["feature"]
                        similarity = self.compute_cosine_similarity(noun_feature, obj_feature)

                        if similarity > max_similarity:
                            max_similarity = similarity

                    similarity_matrix[k, i] = max_similarity

        return similarity_matrix

    def select_keyframes(self, nouns_list: List[Dict], similarity_matrix: np.ndarray, frames_data: List[Dict]) -> List[
        int]:
        """
        步骤4: 为每个名词选择关键帧

        参数:
            nouns_list: 名词列表
            similarity_matrix: 相似度矩阵
            frames_data: 帧数据列表

        返回:
            keyframe_indices: 关键帧索引列表（按时间顺序，非重复）
        """
        selected_frames = {}  # 存储名词对应的最佳帧索引和得分

        for k, noun in enumerate(nouns_list):
            # 获取该名词在所有帧上的得分序列
            scores = similarity_matrix[k, :]

            # 找到最大得分及其帧索引
            max_score = np.max(scores)
            max_index = np.argmax(scores)

            # 检查是否达到阈值
            if max_score >= self.threshold:
                # 存储帧索引和得分
                selected_frames[noun["text"]] = {
                    "frame_idx": max_index,
                    "score": max_score
                }
                print(f"名词 '{noun['text']}': 选择帧 {max_index}, 得分 {max_score:.3f}")
            else:
                print(f"名词 '{noun['text']}': 得分 {max_score:.3f} 低于阈值 {self.threshold}, 丢弃")

        # 提取所有选中的帧索引
        frame_indices = [info["frame_idx"] for info in selected_frames.values()]

        # 去重并按照时间顺序排序
        unique_sorted_indices = sorted(set(frame_indices))

        return unique_sorted_indices

    def process_video(self, video_path: str, instruction_text: str) -> List[int]:
        """
        完整的处理流程

        参数:
            video_path: 视频文件路径
            instruction_text: 指令文本

        返回:
            关键帧索引列表
        """
        print("步骤1: 名词提取与处理...")
        # 提取名词
        nouns_list = self.extract_nouns_from_text(instruction_text)

        # 为名词编码CLIP特征
        nouns_list = self.encode_nouns(nouns_list)
        print(f"提取到 {len(nouns_list)} 个名词")

        print("步骤2: 视频帧处理...")
        # 处理视频帧
        frames_data = self.process_video_frames(video_path)
        print(f"处理了 {len(frames_data)} 帧")

        print("步骤3: 计算相似度矩阵...")
        # 计算相似度矩阵
        similarity_matrix = self.compute_similarity_matrix(nouns_list, frames_data)

        print("步骤4: 选择关键帧...")
        # 选择关键帧
        keyframe_indices = self.select_keyframes(nouns_list, similarity_matrix, frames_data)

        print(f"最终选择 {len(keyframe_indices)} 个关键帧: {keyframe_indices}")
        return keyframe_indices


# 使用示例
if __name__ == "__main__":
    # 假设已经加载了CLIP模型和检测器模型
    # clip_model = load_clip_model()
    # detector_model = load_detector_model()

    # 创建关键帧选择器
    # selector = KeyframeSelector(clip_model, detector_model, threshold=0.3)

    # 处理视频
    # video_path = "path/to/video.mp4"
    # instruction_text = "在公园里有一只狗在追球"
    # keyframes = selector.process_video(video_path, instruction_text)

    # 输出结果
    # print("关键帧索引:", keyframes)

    print("代码框架已实现，请根据实际模型填充具体实现")