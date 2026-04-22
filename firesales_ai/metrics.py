"""Evaluation metrics: AUC, R^2, Pearson and Spearman correlations.

We implement these directly (without sklearn/scipy) so the package has no
heavy runtime dependencies beyond PyTorch.
"""

from __future__ import annotations

import torch


def pearson_corr(x: torch.Tensor, y: torch.Tensor) -> float:
    x = x.float().flatten()
    y = y.float().flatten()
    xm = x - x.mean()
    ym = y - y.mean()
    denom = (xm.pow(2).sum().sqrt() * ym.pow(2).sum().sqrt()).clamp_min(1e-12)
    return float((xm * ym).sum() / denom)


def r_squared(y_true: torch.Tensor, y_pred: torch.Tensor) -> float:
    """Out-of-sample R^2 = 1 - SSE / TSS.

    Uses the global mean of y_true as the baseline, matching the definition
    used in the paper's trade prediction tables.
    """
    y_true = y_true.float().flatten()
    y_pred = y_pred.float().flatten()
    sse = (y_true - y_pred).pow(2).sum()
    tss = (y_true - y_true.mean()).pow(2).sum().clamp_min(1e-12)
    return float(1.0 - sse / tss)


def auc_roc(y_true: torch.Tensor, scores: torch.Tensor) -> float:
    """Area under the ROC curve for binary labels `y_true` in {0, 1}.

    Computed via the Mann-Whitney U statistic identity, which is
    numerically stable for ties and requires a single sort.
    """
    y_true = (y_true.float().flatten() > 0).long()
    scores = scores.float().flatten()
    if y_true.numel() == 0:
        return float("nan")
    n_pos = int(y_true.sum())
    n_neg = int(y_true.numel() - n_pos)
    if n_pos == 0 or n_neg == 0:
        return float("nan")

    order = torch.argsort(scores)
    ranks = torch.empty_like(scores)
    ranks[order] = torch.arange(1, scores.numel() + 1, dtype=scores.dtype, device=scores.device)

    # Average ranks for ties
    sorted_scores = scores[order]
    ties_start = torch.cat(
        [torch.tensor([True], device=scores.device), sorted_scores[1:] != sorted_scores[:-1]]
    )
    group_ids = ties_start.cumsum(0) - 1
    group_rank_sum = torch.zeros(int(group_ids.max()) + 1, device=scores.device, dtype=scores.dtype)
    group_count = torch.zeros_like(group_rank_sum)
    group_rank_sum.index_add_(0, group_ids, ranks[order])
    group_count.index_add_(0, group_ids, torch.ones_like(ranks[order]))
    group_avg = group_rank_sum / group_count
    ranks[order] = group_avg[group_ids]

    pos_rank_sum = ranks[y_true == 1].sum().item()
    auc = (pos_rank_sum - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)
    return float(auc)
