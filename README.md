# Fire-Sales AI: Graph Transformer for Holdings Data

Python implementation of the graph-transformer architecture described in
Clayton & Coppola (February 2026), *Financial Regulation and AI: A Faustian
Bargain?* The model learns latent representations of investors and assets
by attention-based message passing on the bipartite holdings graph, and
is trained to forecast the cross-section of next-quarter trades
conditional on an aggregate financial-stress scalar.

## Architecture overview

The model closely follows Section 3 and Appendix B of the paper:

- **Feature embedding `phi`** maps each node's mixed numerical + categorical
  characteristics `x_v` into an initial hidden state `h_v^(0) in R^{d_h}`.
- **`L = 3` message-passing layers**, each composed of:
  - a per-node message function `M^(l)` (feed-forward, GELU),
  - a multi-head attention aggregation with `S_A = 4` heads that uses the
    normalised edge exposure `log(w~_vu)` as an additive bias
    (equations A.1-A.3), and
  - an update function `U^(l)` feed-forward over `[h_v^(l-1); m_v^(l)]`.
- **Readout `rho`** projects the final hidden state to an embedding of
  dimension `d_e = 128`.
- **Two heads**:
  - a masked-autoencoder head `f_AE(e_i, e_a) -> g(w_hat_ia)` for
    pretraining, where `g(x) = sgn(x) * log(|x|)`;
  - a hurdle trade-prediction head producing `(c_hat, m_hat)` with
    combined prediction `y_hat = sigma(c_hat) * m_hat` (equation 9).

All learnable functions are parameter-shared across nodes, so the model is
fully inductive and permutation-invariant.

## Training

Training proceeds in two sequential phases (`firesales_ai/train.py`):

1. **MAE pretraining** (50 epochs, 35 % edge mask rate).
2. **Supervised hurdle fine-tuning** (up to 500 epochs, early-stopping
   patience 5 on validation regression correlation).

Both phases use AdamW (`lr = 1e-3`, `wd = 1e-2`) with `ReduceLROnPlateau`.
Mixed-precision is enabled by default on CUDA. Targets
`y_{ia,t+1} = log(q_{ia,t+1} / q_{ia,t})` are clipped to `[-5, 5]`.

Hyperparameters (Table 2) are collected in `firesales_ai.config` and can
be overridden per-run.

## Wiring in your data

The user supplies quarterly snapshots as `HoldingsSnapshot` objects
(`firesales_ai/data.py`). Each snapshot carries investor and asset
feature tensors (numerical + categorical), the edge list
`(investor_idx, asset_idx)` with market-value `w` and notional `q`, the
next-quarter trade targets, and the scalar aggregate stress index
`zeta_{t+1}`. `FeatureSchema` declarations specify the numerical column
order and categorical cardinalities; the same schemas are reused across
quarters because the architecture is fully inductive.

The training CLI accepts a user-provided data module:

```
python scripts/train.py --data-module my_data --checkpoint-dir ./ckpt
```

where `my_data.py` exposes `train_snapshots`, `val_snapshots`,
`investor_schema`, `asset_schema`, and optionally `aggregate_state_dim`.

## Other pieces

- `firesales_ai/conformal.py` -- split conformal prediction intervals in
  the three variants reported in Section 4.7 (static split, locally
  adaptive, rolling window).
- `firesales_ai/systemic_risk.py` -- realised and predicted selling
  intensity `S_i` and `S_hat_i` (equation 12).
- `firesales_ai/metrics.py` -- AUC, R^2, Pearson correlation (no
  scikit-learn dependency).

## Requirements

`pip install -r requirements.txt` (PyTorch 2.1+ and NumPy). The model is
designed to run on CUDA GPUs (the paper trains on four NVIDIA H100s).

## Quick sanity check

`python scripts/smoke_test.py` generates a handful of tiny synthetic
quarters, builds the model, runs two pretraining epochs and three
supervised epochs, and prints the resulting metrics. Intended to
exercise the wiring, not to test statistical performance.
