"""Paraphrase Robustness 评估。

论文 Table 5: 对解释文本生成语义等价改写，重新计算 CR，
验证 CR 指标对文本表达方式的鲁棒性。

规则改写策略:
1. 同义词替换（accelerating → speeding up）
2. 语序调整（going straight → straight going）
3. 冗余添加（for car ahead → for a car ahead of us）
4. 省略细节（maintaining speed going straight → maintaining speed）
5. 被动语态（stopping for pedestrian → being stopped due to pedestrian）
"""

from __future__ import annotations

import re
from typing import Dict, List, Tuple

import numpy as np

from drivenarrate.evaluation.metrics import (
    _check_lateral_contradiction,
    _check_longitudinal_contradiction,
    _extract_lateral_from_text,
    _extract_lateral_from_trajectory,
    _extract_longitudinal_from_text,
    _extract_longitudinal_from_trajectory,
)


# ---------- 改写规则 ----------

# 策略 1: 同义词替换
_SYNONYM_MAP = {
    "accelerating": "speeding up",
    "decelerating": "slowing down",
    "maintaining speed": "keeping speed",
    "stopping": "coming to a stop",
    "going straight": "proceeding straight",
    "turning left": "making a left turn",
    "turning right": "making a right turn",
    "ahead": "in front",
    "on clear road": "with clear road ahead",
}

# 策略 2: 语序调整（保持关键词不变）
_REORDER_MAP = {
    "accelerating going straight": "going straight accelerating",
    "decelerating going straight": "going straight decelerating",
    "maintaining speed going straight": "going straight maintaining speed",
    "stopping going straight": "going straight stopping",
    "accelerating turning left": "turning left accelerating",
    "decelerating turning left": "turning left decelerating",
    "accelerating turning right": "turning right accelerating",
    "decelerating turning right": "turning right decelerating",
}

# 策略 3: 冗余添加
_VERBOSE_MAP = {
    "for car": "for a car that is",
    "for truck": "for a truck that is",
    "for pedestrian": "for a pedestrian who is",
    "for bus": "for a bus that is",
    "for bicycle": "for a bicycle that is",
    "for motorcycle": "for a motorcycle that is",
    "on clear road": "on a clear and open road",
}


def paraphrase_synonym(text: str) -> str:
    """策略 1: 同义词替换。"""
    result = text
    for orig, repl in _SYNONYM_MAP.items():
        result = result.replace(orig, repl)
    return result


def paraphrase_reorder(text: str) -> str:
    """策略 2: 语序调整。"""
    result = text
    for orig, repl in _REORDER_MAP.items():
        if orig in result:
            result = result.replace(orig, repl)
            return result
    return result


def paraphrase_verbose(text: str) -> str:
    """策略 3: 冗余添加。"""
    result = text
    for orig, repl in _VERBOSE_MAP.items():
        result = result.replace(orig, repl)
    return result


def paraphrase_abbreviate(text: str) -> str:
    """策略 4: 省略次要信息。"""
    # 移除位置描述
    result = re.sub(r"\s+(ahead|in front|on the left|on the right|nearby)", "", text)
    return result


def paraphrase_passive(text: str) -> str:
    """策略 5: 被动语态变体。"""
    result = text
    result = result.replace("stopping for", "being stopped by")
    result = result.replace("decelerating for", "being slowed by")
    result = result.replace("accelerating on", "gaining speed on")
    return result


_PARAPHRASE_FUNCS = {
    "synonym": paraphrase_synonym,
    "reorder": paraphrase_reorder,
    "verbose": paraphrase_verbose,
    "abbreviate": paraphrase_abbreviate,
    "passive": paraphrase_passive,
}


def compute_paraphrase_robustness(
    pred_trajectories: List[np.ndarray],
    pred_explanation_texts: List[str],
) -> Dict[str, Dict[str, float]]:
    """对预测解释做各种改写，计算改写后的 CR。

    如果 CR 对改写稳定（改写前后 CR 差异 < 2%），
    则证明 CR 指标是文本表达无关的。

    Args:
        pred_trajectories: 预测轨迹列表，每个 (T, 2)
        pred_explanation_texts: 预测解释文本列表

    Returns:
        {
            "original": {"CR": ..., "CR_lon": ..., "CR_lat": ...},
            "synonym": {"CR": ..., ...},
            ...
        }
    """
    results: Dict[str, Dict[str, float]] = {}

    # 原始 CR
    results["original"] = _compute_cr_for_texts(
        pred_trajectories, pred_explanation_texts
    )

    # 各改写策略
    for name, func in _PARAPHRASE_FUNCS.items():
        paraphrased = [func(t) for t in pred_explanation_texts]
        results[name] = _compute_cr_for_texts(pred_trajectories, paraphrased)

    return results


def _compute_cr_for_texts(
    trajectories: List[np.ndarray],
    texts: List[str],
) -> Dict[str, float]:
    """计算一组轨迹-文本对的 CR。"""
    n = len(trajectories)
    cr_lon_count = 0
    cr_lat_count = 0

    for traj, text in zip(trajectories, texts):
        traj_lon = _extract_longitudinal_from_trajectory(traj)
        traj_lat = _extract_lateral_from_trajectory(traj)
        text_lon = _extract_longitudinal_from_text(text)
        text_lat = _extract_lateral_from_text(text)
        cr_lon_count += int(_check_longitudinal_contradiction(traj_lon, text_lon))
        cr_lat_count += int(_check_lateral_contradiction(traj_lat, text_lat))

    return {
        "CR": 100.0 * (cr_lon_count + cr_lat_count) / (2 * max(n, 1)),
        "CR_lon": 100.0 * cr_lon_count / max(n, 1),
        "CR_lat": 100.0 * cr_lat_count / max(n, 1),
    }


def format_paraphrase_results(
    results: Dict[str, Dict[str, float]]
) -> str:
    """格式化改写鲁棒性结果。"""
    lines = [
        f"{'Strategy':>14s}  {'CR%':>6s}  {'CR_lon%':>7s}  {'CR_lat%':>7s}  {'ΔCR':>6s}",
        "-" * 50,
    ]
    orig_cr = results["original"]["CR"]
    for name in ["original"] + list(_PARAPHRASE_FUNCS.keys()):
        r = results[name]
        delta = r["CR"] - orig_cr
        delta_str = f"{delta:+.1f}" if name != "original" else "  ---"
        lines.append(
            f"{name:>14s}  {r['CR']:6.1f}  {r['CR_lon']:7.1f}  "
            f"{r['CR_lat']:7.1f}  {delta_str:>6s}"
        )
    return "\n".join(lines)
