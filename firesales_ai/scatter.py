"""Minimal scatter primitives used by the graph-attention message passing.

We avoid a hard dependency on `torch_scatter` / `torch_geometric` by
implementing segment-softmax and segment-sum directly on top of
`torch.scatter_reduce` / `torch.index_add`.
"""

from __future__ import annotations

import torch


def _broadcast_index(index: torch.Tensor, like: torch.Tensor) -> torch.Tensor:
    """Broadcast a 1-D index tensor to match the shape of a feature tensor."""
    shape = [index.shape[0]] + [1] * (like.dim() - 1)
    return index.view(shape).expand_as(like)


def scatter_sum(src: torch.Tensor, index: torch.Tensor, num_segments: int) -> torch.Tensor:
    """Sum entries of `src` into groups defined by `index`.

    Args:
        src: (E, ...) feature tensor.
        index: (E,) long tensor of segment ids in [0, num_segments).
        num_segments: output dimension along the first axis.

    Returns:
        (num_segments, ...) tensor of summed features.
    """
    out_shape = (num_segments,) + tuple(src.shape[1:])
    out = src.new_zeros(out_shape)
    out.index_add_(0, index, src)
    return out


def scatter_softmax(
    src: torch.Tensor,
    index: torch.Tensor,
    num_segments: int,
) -> torch.Tensor:
    """Softmax restricted to groups of entries sharing the same segment id.

    For our graph-attention use case, `src` holds scores per edge, `index`
    is the destination node of each edge, and the softmax is normalised over
    the neighbourhood of each destination node (see equation (A.2)).
    """
    # Stability: subtract the per-segment max before exponentiating.
    max_init = torch.full(
        (num_segments,) + tuple(src.shape[1:]),
        float("-inf"),
        dtype=src.dtype,
        device=src.device,
    )
    idx_expanded = _broadcast_index(index, src)
    seg_max = max_init.scatter_reduce(
        0, idx_expanded, src, reduce="amax", include_self=True
    )
    # Segments that received no entries end up with -inf; replace with 0 so
    # that the subtraction below is safe (they will be masked out anyway).
    seg_max = torch.where(
        torch.isneginf(seg_max), torch.zeros_like(seg_max), seg_max
    )
    src_centered = src - seg_max[index]
    src_exp = src_centered.exp()

    denom = scatter_sum(src_exp, index, num_segments)
    return src_exp / (denom[index] + 1e-16)
