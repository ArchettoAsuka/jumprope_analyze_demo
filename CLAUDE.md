# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

Research project: predict student physical fitness scores (vital capacity, 50m sprint, standing long jump, etc.) from 3D skeleton sequences captured during a 1-minute jump rope session. The roadmap follows three stages — baseline → soft physiological priors → adaptive gating (LeAP-inspired) → fused model. Full architecture and rationale are in `structure.md`.

## Environment

- **Conda environment**: `jump_analyze` — activate with `conda activate jump_analyze` before running anything.
- **Hardware**: single GPU expected; code should be multi-GPU compatible.
- Python dependencies (PyTorch, etc.) need to be installed into the `jump_analyze` environment as modules are built.

## Key Constraints from structure.md

- All models inherit `nn.Module`; `forward()` returns `(pred_dict, aux_dict)` where `aux_dict` carries gate values, disentangled vectors, etc. for later analysis.
- Configuration via YAML files in `configs/`, never hardcoded.
- Data loading uses `torch.utils.data.DataLoader`; augmentation only in training.
- All random seeds must be settable for reproducibility.
- Data is split **by student ID** (group-level), not by sample — all records for one student go into the same fold.
- The raw data directory (`data/raw/`) has one subdirectory per student ID, each containing `.ndjson` skeleton file(s).

## Current State

No Python code exists yet. The repo contains:
- `structure.md` — detailed technical design (read this first when implementing anything)
- `体测结果1.CSV` — sample physical test results (32 students)
- `数据文件格式及跳绳计数规则.docx` — raw data format spec and jump rope counting rules

Start implementation following the steps in `structure.md` §5: data preprocessing → baseline → soft prior → adaptive gate → fused model.

---

## Reference: DSTA (Decoupled Space-Time Aggregation)

> Paper: arXiv 2403.19926v2 | Code: `../DSTA/DSTA-main/DSTA-main/`

### 1. What DSTA Does

DSTA is a **regression-based multi-frame human pose estimation** method. Unlike traditional heatmap-based approaches that produce per-joint likelihood heatmaps (high computation/storage), DSTA directly regresses joint coordinates from video frames. It processes a short video clip `[t-T, ..., t, ..., t+T]` and outputs the pose at the center frame `t`.

**Core insight**: The spatial structure of a pose (adjacent joints' relationships) and the temporal dynamics of each joint (its trajectory over time) have fundamentally different dependency patterns and **should not be conflated** into a single attention operation.

### 2. Architecture (3 modules)

```
Video clip → Backbone (CNN) → JFD (joint tokens) → STD (decoupled attention) → Regression heads
```

#### 2.1 Joint-centric Feature Decoder (JFD)
- **Purpose**: Convert the backbone's global feature maps into per-joint feature embeddings ("tokens").
- **How**: For ResNet backbones: `AdaptiveAvgPool2d → FC(2048, n_joints × 32)` → reshape to `(B, n_joints, 32)`. Each joint gets a 32-dim token.
- For HRNet: `1×1 Conv (n_joints kernels) → flatten → shared FFN → 32-dim token`.
- **Design choice**: Token size=32 (ablation showed plateau beyond 16; 32 chosen for safety).

#### 2.2 Space-Time Decoupling (STD) — the core contribution

STD applies **separate self-attention** for spatial and temporal dimensions:

**Temporal Decoupling `TD`**: For each joint `j`, run self-attention **only over its own tokens across frames** `[t-T, t+T]`:
```
T̃_i^j = ⟨F_i^j(t-T), ..., F_i^j(t), ..., F_i^j(t+T)⟩  →  S-ATT →  Ḟ_i^j(t)
```
Each joint is processed independently — joint-0's trajectory never attends to joint-1's trajectory.

**Spatial Decoupling `SD`**: Group joints into `K` semantic groups (e.g., head, torso, left-arm, right-arm, legs), run self-attention **within each group** at the center frame only:
```
For group k: {F_i^j(t)}_{j∈G(k)}  →  S-ATT →  {F̈_i^j(t)}_{j∈G(k)}
```
5 groups used: head(2), torso(3), left-arm(3), right-arm(3), legs(4) for PoseTrack's 15 joints.

**Aggregation**: `f_i^j(t) = concat(Ḟ_i^j(t), F̈_i^j(t))` → each joint now has spatio-temporal fused token (64 dims), then fed through a 2×1 convolution weighted mean to fuse to 32 dims, then a joint-wise FFN regresses coordinates.

#### 2.3 Self-Attention Block
- Standard Transformer block × 4 layers:
  - Multi-head self-attention (8 heads)
  - MLP (ratio=2, GELU activation)
  - LayerNorm, DropPath (stochastic depth rate 0.1)
  - Learnable positional embeddings for both spatial and temporal dimensions

### 3. Loss: Residual Log-likelihood Estimation (RLE)

From RLE (ICCV 2021). Instead of L1/L2 loss, learns a flow-based generative model `RealNVP` to model the error distribution:
```
L_rle = -log P_θ,φ(ground_truth | video_clip)
     = log(σ) - log φ( (pred - gt) / σ ) + constant
```
- `φ` is a normalizing flow (RealNVP with 2 masks) that deforms a Gaussian prior into the true error distribution.
- The flow model is **only used during training** (discarded at inference).
- Output includes both `coord` (mean) and `sigma` (predicted uncertainty per joint).

### 4. Key Design Decisions & Numbers

| Aspect | Setting |
|--------|---------|
| Temporal span `T` | 1 (1 frame before + 1 after = 3 frames total), or 2 for SOTA |
| Joint token dim | 32 |
| Attention layers | 4 |
| Attention heads | 8 |
| Spatial groups `K` | 5 |
| Optimizer | AdamW, lr=2e-4, weight_decay=0.01 |
| LR schedule | Step decay at epoch 20, 30 (total 40 epochs) |
| Augmentation | Random rotation ±45°, scale [0.65,1.35], half-body truncation, flip |

### 5. Computational Efficiency

Compared to heatmap-based methods with the same ResNet-50 backbone:
- Heatmap head: ~90.3 GFLOPs; DSTA regression head: **0.01 GFLOPs** (~9030× reduction)
- Total params: 24.6M (ResNet-50 backbone included)
- Time complexity of local-awareness attention: `O(4nT² + 4nT + n + n²/K)` vs global `O(4n²T² + 4n²T + n²)`

### 6. What to Reuse for Our Project

Our `BaseEncoder` in `structure.md` is directly inspired by DSTA. Key adaptations for skeleton sequences:

1. **JFD → Direct token construction**: Unlike DSTA which needs CNN backbone + JFD to extract tokens from images, our skeleton data already comes as joint coordinates `(T, V, C)`. Each joint is already a distinct entity → we can directly project each joint's coordinate sequence into a token via a learned linear projection. No CNN needed.

2. **TD (Temporal Decoupling)**: Apply directly — each landmark's trajectory across the 1-minute sequence is independent. Run per-joint temporal self-attention.

3. **SD (Spatial Decoupling)**: Group skeleton landmarks physiologically:
   - Lower body: ankles, knees, hips
   - Core/torso: pelvis, spine, shoulders
   - Upper body: wrists, elbows
   - Head (if available)
   Apply within-group spatial attention at each timestep.

4. **Two-branch design**: `encoder.py` should have:
   - A temporal branch: per-joint self-attention over time
   - A spatial branch: within-group self-attention at each frame
   - Fusion: concatenate or weighted-sum the two branch outputs
   - Global pooling → project to latent `z ∈ R²⁵⁶`

5. **RLE loss concept**: For our multi-task regression (predicting fitness scores), we could use the RLE framework — learn the error distribution per task via a flow model during training. This is particularly valuable with small datasets (32 students).

6. **Position embeddings**: Use learnable spatial embeddings for joint groups and learnable temporal embeddings for time indices (or sinusoidal).

### 7. Code Patterns from DSTA

- **Block class** (`dsta_std_resnet50.py:68-85`): Standard Transformer block with LayerNorm → Attention → DropPath → LayerNorm → MLP → DropPath. Each branch (spatial/temporal) has its own stack of Blocks.
- **Two separate norm layers** for spatial and temporal branches.
- **Weighted mean fusion**: A 2-channel→1-channel 1×1 conv to fuse the concatenated spatial+temporal features, rather than simple addition.
- **Joint ordering**: DSTA defines a `joint_ordor` list to reorder joint output to match the dataset format — we should similarly define a canonical joint order and a mapping.

---

## Reference: LeAP (Learnable Adaptive Permutation)

> Paper: arXiv 2606.01111v2 (Bilibili, ECML-PKDD style) | Code: `../LeAP/LeAP-main/LeAP-main/`

### 1. What LeAP Does

LeAP is a **model-agnostic feature selection plug-in module** designed for industrial recommender systems with thousands of heterogeneous, sparse features. It transforms the traditionally expensive permutation-based feature importance evaluation into an **end-to-end learnable gating mechanism** that runs in `O(1)` forward passes instead of `O(N)`.

**Core insight**: Instead of sequentially permuting each feature and re-running inference to measure importance (costly), LeAP learns a per-feature gate `g_i ∈ (0,1)` that interpolates between the original feature `x_i` and a batch-shuffled (permuted) version `x_i'`. The gate value reveals how much the model "cares" about that feature. An adaptive regularization term based on the L2 distance between `x_i` and `x_i'` (permutation divergence) ensures fair competition between features of different dimensionalities and sparsity levels.

### 2. Core Mechanism

#### 2.1 Learnable Permutation Gate

For each feature field `i` with representation `x_i ∈ R^{d_i}`:

1. **Shuffle**: Create `x_i'` by shuffling `x_i` along the batch dimension (breaks feature-label correlation, preserves marginal distribution).
2. **Gate**: `g_i = σ(θ_i / τ)` where `θ_i` is a learnable scalar, `τ` is temperature (default 1/5 = 0.2).
3. **Fuse**: `x̃_i = g_i · x_i + (1 - g_i) · sg(x_i')`
   - `sg()` = stop-gradient on the shuffled branch; gradients only flow through `g_i` to the original path.

Interpretation:
- `g_i → 1`: Model relies on the original feature (important).
- `g_i → 0`: Model is fine with noise (feature is redundant).

#### 2.2 Adaptive Regularization via Permutation Divergence

This is the key innovation. Instead of uniform L1 penalty `λ Σ g_i`:

1. For each feature, compute the permutation divergence: `Δ_i = (1/B) Σ ||x_i^(b) - x_i'^(b)||₂`
2. Smooth with EMA: `Δ̄_i^(t) = β · Δ̄_i^(t-1) + (1-β) · Δ_i^(t)`
3. Adaptive penalty: `λ_i = α · Δ̄_i` where `α` is global sparsity strength.
4. Total loss: `L_total = L_task + Σ λ_i · g_i`

**Why this works**:
- **Dimensional normalization**: A 256D embedding shuffled produces a much larger L2 divergence than a 1D scalar → automatically gets a larger penalty, offsetting its higher capacity to "hide" noise.
- **Sparsity tolerance**: A feature that's 99% zeros — shuffling mostly swaps zeros with zeros → `Δ̄_i ≈ 0` → negligible penalty → not unfairly pruned just for being sparse.

#### 2.3 Theoretical Guarantee — Gate Polarization

Under convexity assumption, if a feature's signal strength `ΔJ = J(0) - J(1)` (the loss increase after shuffling) exceeds `λ_i`, the total gradient `∂J_total/∂g_i < 0`, pushing `g_i → 1`. If redundant (`ΔJ ≈ 0`), `∂J_total/∂g_i ≈ λ_i > 0`, pushing `g_i → 0`. This produces naturally polarized gates.

### 3. Key Hyperparameters

| Parameter | Value | Purpose |
|-----------|-------|---------|
| `τ` (temperature) | 5 (inverse: 0.2) | Controls sigmoid steepness |
| `α` (global sparsity) | `fs_weight` | Overall regularization strength |
| `β` (EMA momentum) | Paper default ~0.9-0.99 | Smooths permutation divergence |
| Gate init | `θ_i ~ N(0, 1)` | Starts near sigmoid(0) = 0.5 |

### 4. Deployment Pipeline (3 steps)

1. **Plug-in & Evaluate**: Insert LeAP after feature concatenation, train normally with online data, accumulate EMA statistics and gate values.
2. **Hard Prune**: Converged gates polarize → threshold at 0.5 (or keep top-K%). Remove features with `g_i < τ`.
3. **Fine-tune & Serve**: Remove LeAP module, fine-tune the pruned model briefly, deploy.

### 5. What to Reuse for Our Project

LeAP's adaptive gate is the direct inspiration for our **Stage 3 (AdaptiveGateModule)** in `structure.md`. The mapping is:

#### 5.1 For Skeleton Feature Groups (spatial/temporal)

Our features are groups of skeleton keypoints segmented by:
- **Time**: 60s split into N segments (e.g., 9 segments × 10s each)
- **Joint groups**: upper body / lower body / core

Each feature group `i` produces a feature vector `x_i` (e.g., the pooled features from that spatiotemporal chunk). LeAP gates can select which chunks matter:
```
x_i' = shuffle(x_i, dim=batch)
g_i = sigmoid(θ_i / τ)
x̃_i = g_i · x_i + (1 - g_i) · sg(x_i')
```

#### 5.2 Adaptive Gate Module Implementation

```python
class AdaptiveGateModule(nn.Module):
    def __init__(self, num_groups, temperature=5.0, alpha=0.01, ema_momentum=0.99):
        # θ_i: learnable logit per group
        self.theta = nn.Parameter(torch.zeros(num_groups))
        self.tau = temperature
        self.alpha = alpha
        self.beta = ema_momentum
        self.register_buffer('ema_delta', torch.zeros(num_groups))

    def forward(self, x_list):
        # x_list: list of [B, d_i] tensors (one per group)
        gates = []
        fused = []
        deltas = []
        for i, x_i in enumerate(x_list):
            g_i = torch.sigmoid(self.theta[i] / self.tau)
            x_i_shuffled = x_i[torch.randperm(x_i.size(0))]
            delta = (x_i - x_i_shuffled).pow(2).sum(-1).sqrt().mean()
            # EMA update (in train mode)
            if self.training:
                self.ema_delta[i] = self.beta * self.ema_delta[i] + (1-self.beta) * delta.detach()
            fused.append(g_i * x_i + (1 - g_i) * x_i_shuffled.detach())
            gates.append(g_i)
            deltas.append(delta)
        return fused, gates, self.ema_delta.clone()
    
    def regularization_loss(self):
        return self.alpha * (self.ema_delta * torch.sigmoid(self.theta / self.tau)).sum()
```

#### 5.3 Key Implementation Details

1. **Stop-gradient on shuffled branch**: Critical — without `detach()`, noise gradients would disrupt upstream features.
2. **EMA buffers are NOT parameters**: Register with `register_buffer()` so they're saved in state_dict but not optimized.
3. **EMA only updates in training**: During eval, use accumulated EMA values for consistent regularization.
4. **Temperature scheduling**: Can anneal `τ` from high → low during training to encourage initial exploration then sharp polarization.
5. **Feature group design**: Our spatiotemporal groups map naturally — treat each (time_segment, joint_group) pair as one "feature" to gate.

#### 5.4 Integration with Adaptive Gate Loss (Stage 4)

In Stage 4 (FusedModel), LeAP's adaptive regularization adds to total loss:
```
L_total = L_mse (main) + L_aux (decoupling) + L_corr (correlation) + L_prior (distribution) + α * Σ(Δ̄_i · g_i)
```

The EMA-smoothed permutation divergence automatically handles:
- Different group sizes (64-dim vs 16-dim) → fair penalty
- Sparse segments (e.g., minimal movement in first few seconds) → low divergence, not unfairly penalized
- High-amplitude groups (e.g., legs during jumping) → high divergence, large penalty unless genuinely useful

#### 5.5 Post-training Analysis

After convergence:
1. Sort feature groups by `g_i` → identify which body parts and time windows matter most.
2. Visualize gate distribution → should be bimodal (near 0 and 1) if polarization worked.
3. Optionally prune groups with `g_i < 0.5` for a leaner model.
4. Enable interpretation: "the model mainly watches legs in the first 30s and arms in the last 10s."

### 6. Code Patterns from LeAP

- **`shuffle_features_across_batch_v2`** (`utils.py:139-162`): Efficient batch shuffling using `torch.rand` + `argsort` — simpler than `randperm` for multi-feature tensors.
- **`compute_polar_metric`** (`utils.py:40-41`): `mean(|w - mean(w)|)` — measures how bimodal the gates are; higher = better polarization.
- **Optimizer separation**: The backbone model and the feature selector (FS) use separate optimizers with different update logic (FS gates updated with validation batch to avoid overfitting to training grad).

---

## Reference: PAVE-Net (Pose-Aware Video Transformer Network)

> Paper: arXiv 2511.13208v2 (Hikvision, ICCV style) | Code: `../PAVENet/PAVENet-master/PAVENet-master/`

### 1. What PAVE-Net Does

PAVE-Net is the first **end-to-end multi-person 2D pose estimation** method for videos. Traditional methods use a two-stage pipeline: (1) detect individuals per frame, (2) apply temporal pose estimation per individual. PAVE-Net eliminates handcrafted operations like RoI cropping, tracking, and NMS by directly predicting all poses from a short video clip using an encoder-decoder Transformer architecture.

**Core insight**: To leverage temporal information efficiently without an expensive spatiotemporal encoder over all frames, PAVE-Net:
1. Uses a **per-frame spatial encoder** (lightweight, reusable outputs)
2. Uses **learnable pose queries** with a **pose-aware attention** mechanism that tracks the same individual across frames
3. Refines at the **joint level** with a joint decoder

This design shifts the expensive cross-frame fusion from the encoder to the decoder, where it's focused only on the poses (not all pixels).

### 2. Architecture

```
Video frames → Backbone → Spatial Encoder (per-frame) → ST Pose Decoder → ST Joint Decoder → Poses
                                                            ↑
                                                      Pose Queries
```

#### 2.1 Spatial Encoder (SE)
- Processes each frame **independently** (no cross-frame attention).
- 6 deformable attention layers + FFN blocks.
- Output can be **reused** across different frame sequences (e.g., frame `t`'s features reused for windows centered at `t-2` through `t+2`).
- Complexity = same as single-frame encoder (much cheaper than full spatiotemporal encoder).

#### 2.2 Spatiotemporal Pose Decoder (STPD) — the core innovation

- `M` learnable pose query tokens `Q^p ∈ R^{M×D}` (initialized via `nn.Embedding(num_query, embed_dims*2)`).
- Each query predicts a **reference pose** from the current frame `t`'s features, then uses that reference to locate the same person in adjacent frames.
- **Pose-aware attention**: For each pose query `q_i^p`, a token-wise FFN predicts **relative offsets** `ΔP_i(t')` for each frame `t'`. The query then attends to feature tokens at positions `P_i^0(t) + ΔP_i(t')` in each frame, effectively tracking the same person.
- 3 decoder layers with progressive refinement: `P_i^l(t') = P_i^{l-1}(t') + ΔP_i^l(t')`.
- Each layer: self-attention among queries (pose-to-pose) → deformable cross-attention (feature-to-pose).

#### 2.3 Spatiotemporal Joint Decoder (STJD)
- For each predicted pose, refines individual joints.
- Uses `J` learnable joint query tokens `Q^o ∈ R^{J×D}`.
- Same progressive refinement pattern as STPD but at joint level.
- 3 decoder layers: self-attention among joints (joint-to-joint) → deformable cross-attention (feature-to-joint).
- Captures kinematic constraints between joints (e.g., wrist-elbow-shoulder chain).

### 3. Multi-Task Head Design (shared + task-specific)

The FFN layers that regress from query tokens to outputs follow a **shared trunk + task-specific tower** pattern that we should adopt for our **MultiTaskRegressor**:

```
Query token (D dims) → Shared FFN (D→512→512...ReLU) → Task-specific Linear Head (512→output_dim)
```

Specifically, PAVE-Net has:
- **Shared**: 2-layer FFN (Linear→ReLU→Linear→ReLU)
- **Task-specific branches**:
  - `cls_branches`: `Linear(D, num_classes)` — classification confidence
  - `kpt_branches`: `Linear(512, 2*K)` — pose coordinates (K joints × 2)
  - `dec_fc_sigma_branches`: `Linear(D, 2*K)` — uncertainty sigma per joint (for RLE loss)
  - `pre_kpt_branches`, `next_kpt_branches`: frame-relative offset predictions
  - `refine_kpt_branches`: joint-level refinement

All branches receive the same shared query embedding but produce different outputs.

### 4. Loss Design

- **RLE Loss** (same as DSTA): Flow-based regression loss with RealNVP normalizing flow.
- **Focal Loss**: For pose confidence classification.
- **Hungarian matching**: One-to-one assignment between predicted and ground-truth poses using joint cost (classification + keypoint L1 + OKS).

### 5. Key Design Decisions

| Aspect | Setting |
|--------|---------|
| Frames | 3 (T=1) or 5 (T=2) |
| Pose queries `M` | 100 |
| Joint queries `J` | 15 (PoseTrack) |
| Embed dim `D` | 256 |
| Encoder layers | 6 (deformable attention) |
| Decoder layers | 3 (pose) + 3 (joint) |
| Backbone | ResNet-50 |

### 6. What to Reuse for Our Project

PAVE-Net's architecture directly informs our `MultiTaskRegressor` and overall encoder-regressor design:

#### 6.1 MultiTaskRegressor Design (from `regressor.py`)

Following PAVE-Net's shared-trunk + task-specific-tower pattern:
```python
class MultiTaskRegressor(nn.Module):
    def __init__(self, latent_dim=256, hidden_dim=512, tasks=['肺活量','50m跑','立定跳远',...]):
        # Shared trunk (like PAVE-Net's FFN before task heads)
        self.shared = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
        )
        # Task-specific towers (like PAVE-Net's kpt_branches per decoder layer)
        self.task_heads = nn.ModuleDict({
            task: nn.Linear(hidden_dim, 1) for task in tasks
        })
        # Optional: per-task uncertainty logits (like PAVE-Net's sigma branches)
        self.log_sigma = nn.ModuleDict({
            task: nn.Linear(hidden_dim, 1) for task in tasks
        })

    def forward(self, z):
        shared = self.shared(z)
        preds = {task: self.task_heads[task](shared) for task in self.task_heads}
        sigmas = {task: F.softplus(self.log_sigma[task](shared)) for task in self.log_sigma}
        return preds, sigmas
```

#### 6.2 Learnable Query Concept

PAVE-Net's pose queries → Our project could use **fitness queries**: learnable tokens that attend to specific aspects of the skeleton sequence. For Stage 3+ (adaptive gate), this could be the mechanism for feature group aggregation.

#### 6.3 Progressive Refinement

PAVE-Net refines poses layer-by-layer. For our regressor, this translates to:
- Start with population-mean fitness prediction
- Refine based on encoder features in successive layers
- Each layer predicts residuals (not absolute values)

#### 6.4 Output Pattern → `(pred_dict, aux_dict)`

PAVE-Net returns predictions at multiple stages (encoder output, each decoder layer). We follow the same spirit:
- `pred_dict`: Final fitness predictions (possibly with confidence intervals)
- `aux_dict`: Intermediate predictions, gate values, disentangled vectors for analysis

### 7. Code Patterns from PAVE-Net

- **`_get_clones(module, N)`** (`pave_head_mul_frames.py:175-176`): Makes N deep copies — used to create per-decoder-layer copies of prediction heads.
- **`query_embedding = nn.Embedding(num_query, embed_dims*2)`**: Learnable query initialization (×2 because half goes to content, half to position).
- **`inverse_sigmoid(reference)`**: References are in [0,1] (normalized coords); use `inverse_sigmoid` before adding to FFN output for numerical stability.
- **Separate flow models for encoder and decoder**: `self.enc_flow` and `self.dec_flow` — each stage has its own error distribution model.
- **`Linear_with_norm`** (`pave_head_mul_frames.py:1520-1537`): Linear layer with output normalization by input norm — used for sigma branches to stabilize training.

---

## Reference: TAR-ViTPose (Temporal Aggregate-and-Restore ViT Pose)

> Paper: arXiv 2603.05929v1 | Code: `../TARViTPose/TARViTPose-main/TARViTPose-main/`

### 1. What TAR-ViTPose Does

TAR-ViTPose is a **plug-and-play temporal module** that upgrades the static image-based ViTPose into a video-based pose estimator. Unlike DSTA (regression-based) or PAVE-Net (end-to-end detection), TAR-ViTPose is **heatmap-based** and follows the top-down paradigm (detect first, then pose per person). 

**Core insight**: ViTPose is a strong static pose estimator — don't redesign it. Instead, insert a lightweight temporal module between the ViT encoder and the heatmap decoder that aggregates features from adjacent frames in a joint-aware manner, then restores the enriched features back to the current frame.

### 2. Architecture

```
Video clip → ViT Encoder (per-frame) → JTA → GRA → Lightweight Decoder → Heatmaps
                                          ↑
                                   Joint Query Tokens
```

#### 2.1 ViT Encoder (frozen or fine-tuned)
- Standard ViTPose backbone: plain ViT (e.g., ViT-B, ViT-L, ViT-H).
- Each frame processed independently through the ViT.
- Output: feature maps `F_i^out(τ) ∈ R^{H/d × W/d × C}` per frame.

#### 2.2 Joint-centric Temporal Aggregation (JTA) — the core module

**Key idea**: Assign `N` learnable joint query tokens `Q ∈ R^{N×C}` (one per keypoint). Each query selectively attends to the corresponding keypoint's spatial regions across all frames using **masked cross-attention**.

Pipeline per JTA layer (6 layers total):
1. **Mask-aware Feature-to-Joint Cross-Attention**: Joint queries attend to feature tokens from all frames, guided by joint-specific binary masks.
2. **Joint-to-Joint Self-Attention**: Queries interact with each other (captures kinematic constraints).
3. **FFN**: Token-wise feed-forward with residual connection.

**Mask generation**: Run the lightweight decoder on each frame's features → get rough heatmaps → threshold at 0.2 → binary masks → downsample to match feature map resolution. These masks are **detached** (no gradients through the mask generation path into JTA).

```
For each joint j at each frame τ:
    mask^j_τ[x,y] = 0     if heatmap^j_τ[x,y] ≥ 0.2
                     -∞    otherwise
```

The mask is added to the cross-attention scores before softmax, forcing each joint query to only attend to relevant spatial regions.

#### 2.3 Global Restoring Attention (GRA)

Single cross-attention layer that injects aggregated temporal info back into the current frame:
```
F̂_i^out(t) = CrossAttn(query=F_i^out(t), key=Q̃, value=Q̃)
```
- `F_i^out(t)`: Current frame's feature tokens (spatial context).
- `Q̃`: Updated joint query tokens (temporal context from JTA).

The output `F̂_i^out(t)` then goes through the standard ViTPose lightweight decoder (2 deconv layers + 1×1 conv) to produce final heatmaps.

### 3. Key Design Decisions

| Aspect | Setting |
|--------|---------|
| Frames | 3 (T=1) or 5 (T=2) |
| JTA layers | 6 (cross-attn → self-attn → FFN) |
| GRA layers | 1 (single cross-attention) |
| Joint queries | N = #keypoints (15 for PoseTrack) |
| Embed dim | 768 (ViT-B) / 1024 (ViT-L) |
| Attention heads | 4–8 |
| Mask threshold | 0.2 |
| Added FLOPs | Only ~0.3% over ViTPose baseline |
| Decoder | ViTPose lightweight (2 deconv layers) |

### 4. Plug-and-Play Design Pattern

TAR-ViTPose exemplifies the **"insert temporal module, keep everything else"** approach:
```
Original ViTPose:  ViT Encoder → Decoder → Heatmaps
TAR-ViTPose:       ViT Encoder → [JTA → GRA] → Decoder → Heatmaps
                                     ↑
                              (new, plug-in module)
```
- ViT backbone: loaded from pretrained ViTPose checkpoint.
- Decoder: identical to original ViTPose (no changes).
- Only JTA and GRA are trained from scratch (or everything fine-tuned end-to-end).

### 5. What to Reuse for Our Project

#### 5.1 Joint-Centric Query Design (for our Encoder)

This is the most relevant concept. Our encoder can adopt TAR-ViTPose's pattern:
- **Learnable landmark queries**: One per skeleton keypoint (e.g., 33 for MediaPipe).
- Each query explicitly tracks its corresponding landmark's trajectory across time.
- This is complementary to DSTA's approach: DSTA projects each joint to a token from features; TAR-ViTPose uses learnable queries to *retrieve* joint-specific features via cross-attention.

#### 5.2 Mask-Aware Attention for Skeleton Sequences

Our skeleton data naturally provides joint positions — we don't need heatmaps. Instead, we can use:
- **Spatial proximity masking**: Each joint query only attends to skeleton frames where that joint is near a predicted position.
- **Kinematic masking**: Each query only attends to its own + adjacent joints based on the skeleton graph.

#### 5.3 Two-Stage Encoder Design

Inspired by TAR-ViTPose's JTA + GRA:
1. **Stage 1 (JTA-like)**: Joint queries aggregate temporal features via cross-attention over the full skeleton sequence.
2. **Stage 2 (GRA-like)**: A global pooling/restoring step that merges aggregated joint features into a holistic latent representation `z`.

#### 5.4 Intermediate Supervision

TAR-ViTPose uses the decoder to generate rough heatmaps for mask creation. For our project, we could:
- Add an intermediate regression head that predicts fitness scores from early features.
- Use these intermediate predictions as "soft guidance" for later layers.

#### 5.5 Efficiency Pattern

TAR-ViTPose adds only 0.3% FLOPs over ViTPose. This demonstrates that temporal modeling can be **extremely lightweight** when done at the token level (not pixel level). Our encoder should follow the same principle: process full skeleton sequences cheaply at the embedding level, not at the raw coordinate level.

### 6. Code Patterns from TAR-ViTPose

- **`query_feat + query_pe`** (`TAR_ViTPose.py:94-97`): Learnable query tokens split into content (`query_feat`) and position (`query_pe`) embeddings — combined by addition.
- **Mask generation with detach** (line 133): `attn_mask = attn_mask.detach()` — critical to prevent gradients from flowing through the mask generation path.
- **Layer stacking pattern** (`TAR_ViTPose.py:165-179`): 6 identical layers of CrossAttention → SelfAttention → FFN (with residual + LayerNorm in each sub-module).
- **Flatten-and-reshape for multi-frame** (lines 157-162): All frame features concatenated along the token dimension: `[B, num_frames, N_tokens, D] → [B, num_frames*N_tokens, D]` for a single cross-attention over the full spatiotemporal set.
- **Center frame extraction** (line 159): `center_frame = x[:, num_frames // 2]` — temporal module processes all frames but only the center frame's features are enhanced and passed to the decoder.
