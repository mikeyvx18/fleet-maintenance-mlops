"""Shared numerical promotion gate; approval is a separate operator action."""
import math


def promotion_conditions(recall, gain, lower, upper, minimum_recall):
    values = (recall, gain, lower, upper, minimum_recall)
    if not all(math.isfinite(value) for value in values):
        raise ValueError("Non-finite promotion evidence.")
    if not 0 <= recall <= 1 or not 0 <= minimum_recall <= 1:
        raise ValueError("Recall must be between zero and one.")
    if not -1 <= lower <= upper <= 1 or not -1 <= gain <= 1:
        raise ValueError("Invalid F1 gain or confidence interval.")
    return {
        "minimum_recall_met": bool(recall >= minimum_recall),
        "f1_improved": bool(gain > 0),
        "positive_confidence_interval": bool(lower > 0),
    }
