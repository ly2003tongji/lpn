"""补充文本生成指标: CIDEr 和 METEOR。

论文附录 Table A1: 标准 NLG 指标作为解释质量的补充评估。
使用简化实现，不依赖 Java（标准 METEOR 需要 Java）。
"""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from typing import Dict, List


# ---------- N-gram 工具 ----------


def _get_ngrams(text: str, n: int) -> Counter:
    """提取 n-gram 计数。"""
    words = text.lower().strip().split()
    return Counter(
        tuple(words[i : i + n]) for i in range(len(words) - n + 1)
    )


# ---------- BLEU (辅助) ----------


def compute_bleu(
    predictions: List[str],
    references: List[str],
    max_n: int = 4,
) -> Dict[str, float]:
    """计算 BLEU-1 到 BLEU-4。"""
    precisions = []
    for n in range(1, max_n + 1):
        match_total = 0
        count_total = 0
        for pred, ref in zip(predictions, references):
            pred_ngrams = _get_ngrams(pred, n)
            ref_ngrams = _get_ngrams(ref, n)
            clipped = {
                ng: min(c, ref_ngrams.get(ng, 0))
                for ng, c in pred_ngrams.items()
            }
            match_total += sum(clipped.values())
            count_total += max(sum(pred_ngrams.values()), 1)
        precisions.append(match_total / max(count_total, 1))

    # 长度惩罚
    pred_len = sum(len(p.split()) for p in predictions)
    ref_len = sum(len(r.split()) for r in references)
    bp = math.exp(1 - ref_len / max(pred_len, 1)) if pred_len < ref_len else 1.0

    results: Dict[str, float] = {}
    for n in range(1, max_n + 1):
        log_avg = sum(
            math.log(max(precisions[i], 1e-10)) for i in range(n)
        ) / n
        results[f"BLEU-{n}"] = bp * math.exp(log_avg)

    return results


# ---------- CIDEr ----------


def compute_cider(
    predictions: List[str],
    references: List[str],
    max_n: int = 4,
) -> float:
    """计算 CIDEr-D 分数（简化版）。

    CIDEr 使用 TF-IDF 加权的 n-gram 匹配。
    """
    num_docs = len(references)
    if num_docs == 0:
        return 0.0

    # 计算 IDF（文档频率的逆）
    doc_freq: Dict[int, Counter] = {}
    for n in range(1, max_n + 1):
        df: Counter = Counter()
        for ref in references:
            ngrams = set(_get_ngrams(ref, n).keys())
            for ng in ngrams:
                df[ng] += 1
        doc_freq[n] = df

    def _tfidf_vec(text: str, n: int) -> Dict[tuple, float]:
        ngrams = _get_ngrams(text, n)
        total = max(sum(ngrams.values()), 1)
        vec = {}
        for ng, count in ngrams.items():
            tf = count / total
            idf = math.log(max(num_docs / max(doc_freq[n].get(ng, 0), 1), 1.0))
            vec[ng] = tf * idf
        return vec

    def _cosine_sim(v1: Dict, v2: Dict) -> float:
        common = set(v1.keys()) & set(v2.keys())
        dot = sum(v1[k] * v2[k] for k in common)
        norm1 = math.sqrt(sum(x * x for x in v1.values())) or 1e-10
        norm2 = math.sqrt(sum(x * x for x in v2.values())) or 1e-10
        return dot / (norm1 * norm2)

    # 对每个 n-gram 长度计算平均 cosine 相似度
    total_score = 0.0
    for n in range(1, max_n + 1):
        n_score = 0.0
        for pred, ref in zip(predictions, references):
            pred_vec = _tfidf_vec(pred, n)
            ref_vec = _tfidf_vec(ref, n)
            n_score += _cosine_sim(pred_vec, ref_vec)
        total_score += n_score / max(num_docs, 1)

    # CIDEr = 均值 * 10（标准 CIDEr 乘 10）
    return 10.0 * total_score / max_n


# ---------- METEOR (简化版) ----------


def compute_meteor(
    predictions: List[str],
    references: List[str],
) -> float:
    """计算 METEOR 分数（简化版，仅 exact match）。

    标准 METEOR 包含 exact/stem/synonym/paraphrase 匹配，
    这里仅实现 exact match 以避免外部依赖。
    """
    total_score = 0.0
    alpha = 0.9   # precision 权重
    gamma = 0.5   # fragmentation 惩罚
    beta = 3.0    # fragmentation 指数

    for pred, ref in zip(predictions, references):
        pred_words = pred.lower().strip().split()
        ref_words = ref.lower().strip().split()

        if not pred_words or not ref_words:
            continue

        # Exact match
        pred_set = set(pred_words)
        ref_set = set(ref_words)
        matches = len(pred_set & ref_set)

        precision = matches / max(len(pred_words), 1)
        recall = matches / max(len(ref_words), 1)

        if precision + recall == 0:
            continue

        f_mean = (precision * recall) / (alpha * precision + (1 - alpha) * recall)

        # 碎片化惩罚（简化）
        # 计算匹配词在预测中的连续性
        chunks = 0
        in_chunk = False
        for w in pred_words:
            if w in ref_set:
                if not in_chunk:
                    chunks += 1
                    in_chunk = True
            else:
                in_chunk = False

        frag = chunks / max(matches, 1) if matches > 0 else 1.0
        penalty = gamma * (frag ** beta)

        total_score += f_mean * (1 - penalty)

    return total_score / max(len(predictions), 1)


# ---------- 聚合接口 ----------


def compute_text_metrics(
    predictions: List[str],
    references: List[str],
) -> Dict[str, float]:
    """计算所有补充文本指标。

    Returns:
        {"BLEU-1": ..., "BLEU-4": ..., "CIDEr": ..., "METEOR": ...}
    """
    bleu = compute_bleu(predictions, references)
    cider = compute_cider(predictions, references)
    meteor = compute_meteor(predictions, references)

    return {
        **bleu,
        "CIDEr": cider,
        "METEOR": meteor,
    }


def format_text_metrics(metrics: Dict[str, float]) -> str:
    """格式化文本指标。"""
    lines = []
    for key in ["BLEU-1", "BLEU-2", "BLEU-3", "BLEU-4", "CIDEr", "METEOR"]:
        if key in metrics:
            lines.append(f"  {key:>8s}: {metrics[key]:.4f}")
    return "\n".join(lines)
