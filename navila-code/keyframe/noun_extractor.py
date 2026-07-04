import spacy
from typing import List, Dict, Tuple
import re
from collections import Counter



class EnglishNounExtractor:
    def __init__(self, model_name="en_core_web_sm"):
        """
        初始化英文名词提取器

        参数:
            model_name: spaCy英文模型名称，默认使用 en_core_web_sm
        """
        try:
            self.nlp = spacy.load(model_name)
        except OSError:
            print(f"未找到模型 {model_name}，正在下载...")
            import subprocess
            subprocess.run(["python", "-m", "spacy", "download", model_name])
            self.nlp = spacy.load(model_name)

        # 预定义场景词汇（英文）
        self.scene_keywords = {
            "scene", "place", "location", "environment", "background", "setting", "area",
            "park", "street", "room", "office", "school", "mall", "restaurant",
            "beach", "forest", "mountain", "river", "city", "countryside", "indoor", "outdoor",
            "day", "night", "rainy", "sunny", "winter", "summer", "kitchen", "bedroom",
            "garden", "office", "classroom", "stadium", "theater", "hospital"
        }

        # 预定义物体词汇（英文）
        self.object_keywords = {
            "object", "item", "thing", "entity", "object",
            "dog", "cat", "car", "ball", "table", "chair", "computer", "phone",
            "book", "flower", "tree", "house", "person", "clothes", "food", "water",
            "cup", "pen", "key", "bag", "shoe", "hat", "glasses", "watch"
        }

        # 场景指示词
        self.scene_indicators = {
            "in", "at", "on", "inside", "outside", "under", "over",
            "beside", "near", "between", "among", "around",
            "location", "place", "scene", "setting"
        }

        # 物体指示词
        self.object_indicators = {
            "with", "has", "have", "holding", "wearing", "using",
            "seeing", "looking", "finding", "carrying", "object", "item"
        }

    def extract_nouns(self, instruction_text: str) -> List[Dict]:
        """
        从英文指令文本中提取名词短语，并区分场景和物体

        参数:
            instruction_text: 英文指令文本

        返回:
            nouns_list: 名词字典列表，每个字典包含：
                - text: 名词文本
                - type: "scene" 或 "object"
                - pos: 词性标注
                - dependency: 依存关系
                - confidence: 置信度得分
        """
        # 使用spaCy处理文本
        doc = self.nlp(instruction_text)

        # 提取所有名词短语
        noun_phrases = self._extract_noun_phrases(doc)

        # 分类每个名词短语
        classified_nouns = []
        for phrase, head in noun_phrases:
            noun_type, confidence = self._classify_noun_phrase(phrase, head, doc)

            classified_nouns.append({
                "text": phrase,
                "type": noun_type,
                "pos": head.pos_,
                "dependency": head.dep_,
                "confidence": confidence,
                "head_token": head.text
            })

        # 去重：合并相同或相似的名词
        unique_nouns = self._deduplicate_nouns(classified_nouns)

        # 根据上下文调整分类
        refined_nouns = self._refine_classification(unique_nouns, doc)

        # 过滤掉代词和抽象名词
        filtered_nouns = self._filter_nouns(refined_nouns)

        return filtered_nouns

    def _extract_noun_phrases(self, doc) -> List[Tuple[str, spacy.tokens.Token]]:
        """
        从文档中提取名词短语

        返回:
            列表，每个元素是(名词短语文本, 中心词)
        """
        noun_phrases = []

        # 方法1：使用名词块 (noun chunks) - spaCy内置功能
        for chunk in doc.noun_chunks:
            # 过滤掉过长的短语
            if len(chunk.text.split()) <= 5:
                noun_phrases.append((chunk.text, chunk.root))

        # 方法2：提取命名实体
        for ent in doc.ents:
            if ent.label_ in ["LOC", "GPE", "ORG", "FAC", "PRODUCT", "PERSON"]:
                noun_phrases.append((ent.text, ent.root))

        # 方法3：提取名词和专有名词
        for token in doc:
            if token.pos_ in ["NOUN", "PROPN"]:
                # 获取以该词为中心的短语
                phrase_tokens = self._get_noun_phrase_tokens(token)
                phrase_text = " ".join([t.text for t in phrase_tokens])
                if phrase_text and phrase_text not in [p[0] for p in noun_phrases]:
                    noun_phrases.append((phrase_text, token))

        return noun_phrases

    def _get_noun_phrase_tokens(self, head_token):
        """
        获取以名词为中心的名词短语的所有token
        """
        phrase_tokens = [head_token]

        # 向前查找修饰词（在英文中通常在名词前）
        for child in head_token.children:
            if child.dep_ in ["amod", "det", "poss", "nummod", "compound"]:
                phrase_tokens.append(child)
            elif child.dep_ == "advmod" and child.head == head_token:
                # 副词修饰形容词的情况
                for grandchild in child.children:
                    if grandchild.dep_ == "amod":
                        phrase_tokens.append(grandchild)
                        phrase_tokens.append(child)

        # 按原始顺序排序
        phrase_tokens.sort(key=lambda t: t.i)

        return phrase_tokens

    def _classify_noun_phrase(self, phrase: str, head_token, doc) -> Tuple[str, float]:
        """
        分类名词短语为场景或物体

        返回:
            (名词类型, 置信度)
        """
        confidence = 0.5  # 初始置信度

        # 转换为小写进行比较
        phrase_lower = phrase.lower()

        # 检查预定义关键词
        if phrase_lower in self.scene_keywords:
            return "scene", 0.9
        if phrase_lower in self.object_keywords:
            return "object", 0.9

        # 基于词性标注
        if head_token.pos_ == "PROPN":  # 专有名词通常是地点
            return "scene", 0.7
        elif head_token.pos_ == "PRON":  # 代词通常是物体
            return "object", 0.6

        # 基于实体标签
        if hasattr(head_token, 'ent_type_') and head_token.ent_type_:
            if head_token.ent_type_ in ["LOC", "GPE", "FAC"]:  # 地点实体
                return "scene", 0.8
            elif head_token.ent_type_ in ["PRODUCT", "ORG", "PERSON"]:  # 物体或人物实体
                return "object", 0.7

        # 基于WordNet检查语义类别
        wordnet_type = self._get_wordnet_category(head_token.text.lower())
        if wordnet_type == "location":
            return "scene", 0.75
        elif wordnet_type == "object":
            return "object", 0.75

        # 基于依存关系
        if head_token.dep_ == "nsubj":  # 主语通常是物体
            confidence += 0.1
        elif head_token.dep_ == "pobj":  # 介词宾语
            # 检查介词
            if head_token.head.text.lower() in ["in", "at", "on", "inside", "outside"]:
                return "scene", 0.7
        elif head_token.dep_ == "dobj":  # 直接宾语通常是物体
            confidence += 0.15

        # 基于上下文窗口
        context_window = self._get_context_window(head_token, doc, window_size=3)
        context_text = " ".join([t.text.lower() for t in context_window])

        # 检查上下文中的指示词
        scene_indicator_count = sum(1 for indicator in self.scene_indicators if indicator in context_text)
        object_indicator_count = sum(1 for indicator in self.object_indicators if indicator in context_text)

        if scene_indicator_count > object_indicator_count:
            confidence = 0.6 + 0.1 * scene_indicator_count
            return "scene", min(confidence, 0.9)
        elif object_indicator_count > scene_indicator_count:
            confidence = 0.6 + 0.1 * object_indicator_count
            return "object", min(confidence, 0.9)

        # 基于语义规则
        # 检查是否包含场景相关的后缀
        scene_suffixes = ["room", "house", "park", "school", "store", "office", "station"]
        for suffix in scene_suffixes:
            if phrase_lower.endswith(suffix):
                return "scene", 0.7

        # 默认分类（基于统计或规则）
        # 单数名词通常是物体，复数可能表示场景
        if head_token.tag_ == "NNS" or head_token.tag_ == "NNPS":  # 复数名词
            return "scene", 0.6
        else:
            return "object", 0.6

    def _get_wordnet_category(self, word: str) -> str:
        """
        使用WordNet获取单词的语义类别
        """
        try:
            synsets = wordnet.synsets(word)
            if not synsets:
                return "unknown"

            # 检查最常见的synset
            synset = synsets[0]

            # 检查是否是位置
            if any(lemma.name() in self.scene_keywords for lemma in synset.lemmas()):
                return "location"

            # 检查hypernyms（上位词）
            hypernyms = synset.hypernyms()
            for hypernym in hypernyms:
                hypernym_name = hypernym.name().split('.')[0]
                if hypernym_name in self.scene_keywords:
                    return "location"
                elif hypernym_name in self.object_keywords:
                    return "object"

            return "unknown"
        except:
            return "unknown"

    def _get_context_window(self, token, doc, window_size=3):
        """获取token的上下文窗口"""
        start = max(0, token.i - window_size)
        end = min(len(doc), token.i + window_size + 1)
        return doc[start:end]

    def _deduplicate_nouns(self, nouns_list: List[Dict]) -> List[Dict]:
        """
        去重名词列表

        策略：
        1. 完全相同的文本
        2. 包含关系（如"big dog"包含"dog"）
        3. 语义相似（基于简单规则）
        """
        if not nouns_list:
            return []

        # 按置信度降序排序
        sorted_nouns = sorted(nouns_list, key=lambda x: x["confidence"], reverse=True)

        unique_nouns = []
        seen_texts = set()

        for noun in sorted_nouns:
            text = noun["text"].lower()

            # 检查是否被已有名词包含或包含已有名词
            is_duplicate = False
            for seen_text in list(seen_texts):
                if text in seen_text or seen_text in text:
                    # 检查是否真的是重复（而不是巧合包含）
                    words1 = set(text.split())
                    words2 = set(seen_text.split())
                    if len(words1.intersection(words2)) >= min(len(words1), len(words2)) * 0.5:
                        is_duplicate = True
                        break

            # 检查是否完全相同
            if text in seen_texts:
                is_duplicate = True

            if not is_duplicate:
                unique_nouns.append(noun)
                seen_texts.add(text)

        return unique_nouns

    def _refine_classification(self, nouns_list: List[Dict], doc) -> List[Dict]:
        """
        根据整个文档的上下文细化名词分类
        """
        if not nouns_list:
            return nouns_list

        # 统计类型分布
        type_counts = Counter([noun["type"] for noun in nouns_list])

        # 如果场景名词过少，提升一些可能为场景的名词的置信度
        if type_counts.get("scene", 0) < 1 and len(nouns_list) >= 2:
            for noun in nouns_list:
                if noun["type"] == "object" and noun["confidence"] < 0.7:
                    # 检查是否有地点相关的介词
                    for token in doc:
                        if token.text.lower() == noun["head_token"].lower():
                            if token.head.text.lower() in ["in", "at", "on", "inside"]:
                                noun["type"] = "scene"
                                noun["confidence"] = min(noun["confidence"] + 0.2, 0.9)
                                break

        return nouns_list

    def _filter_nouns(self, nouns_list: List[Dict]) -> List[Dict]:
        """
        过滤掉不合适的名词
        """
        filtered_nouns = []

        for noun in nouns_list:
            # 过滤掉代词
            if noun["pos"] == "PRON":
                continue

            # 过滤掉抽象名词（基于一些常见抽象名词列表）
            abstract_nouns = {"time", "way", "year", "work", "government", "day",
                              "man", "world", "life", "hand", "part", "child",
                              "eye", "woman", "place", "case", "point", "company"}

            if noun["text"].lower() in abstract_nouns:
                continue

            # 过滤掉过短的词（除非是常见缩写）
            if len(noun["text"]) < 3 and noun["text"].lower() not in {"car", "dog", "cat"}:
                continue

            filtered_nouns.append(noun)

        return filtered_nouns



# 使用示例
if __name__ == "__main__":
    # 创建英文名词提取器
    extractor = EnglishNounExtractor()

    # 测试英文文本
    test_texts = [
        # "A dog is chasing a ball in the park",
        # "There is a computer and a phone on the office desk",
        # "People are holding umbrellas on the rainy street",
        # "In the summer beach, people are wearing swimsuits and sunbathing",
        # "Looking for keys and wallets in the room",
        # "There is a deer eating grass on the mountain",
        "Advance forward to a large gray building with a rectangular flat roof ; then , slightly turn left slightly and proceed to it . Afterwards , shift left towards a large stadium encompassed by green and brown colors , highlighting an open field with a surrounding sports track . Walk straight to a small sports field , green in color , with a rectangular layout and a red border . Finally , slightly turn left and move ahead to a medium - sized sports facility distinguished by a curved white and beige roof structure ."
    ]

    for text in test_texts:
        print(f"\nInstruction text: {text}")
        print("-" * 50)

        nouns = extractor.extract_nouns(text)
        print("Nouns extracted (full method):")
        for noun in nouns:
            print(f"  - '{noun['text']}' ({noun['type']}, confidence: {noun['confidence']:.2f})")
