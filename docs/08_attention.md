# Attention

Self-attention lets every token in a sequence attend to other tokens via scaled dot products of queries (`Q`), keys (`K`), and values (`V`). In StakML, attention is composed from small differentiable ops in `include/stakml/ops.hpp` and wrapped by `nn::MultiHeadAttention` in `include/stakml/nn.hpp`.

## Primitive ops

### `ops::reshape`

Zero-copy shape change on a contiguous tensor (`x->reshape(new_shape)`). Backward accumulates `grad_out` flat into `x->grad()` in parallel over `num_elements()`.

### `ops::transpose_last2`

Swaps the last two dimensions of a contiguous 3-D tensor from `(B, M, N)` to `(B, N, M)`, returning a contiguous copy so batched 3-D `matmul` can consume it directly.

- **Forward:**

```math
Y_{b,j,i} = X_{b,i,j}
```

- **Backward:**

```math
g_{X,b,i,j} += g_{Y,b,j,i}
```

  Both forward and backward run in parallel across batch index `b`.

### `ops::causal_mask`

Prevents a token at position `i` from attending to future positions `j > i` in a `(B, T, T)` score tensor.

- **Forward:**

```math
Y_{b,i,j} = \begin{cases} X_{b,i,j} & j \le i \\ -10^9 & j > i \end{cases}
```

- **Backward:**

```math
g_{X,b,i,j} += \begin{cases} g_{Y,b,i,j} & j \le i \\ 0 & j > i \end{cases}
```

  After `ops::softmax`, entries with `j > i` evaluate to `0` and each row still sums to `1`.

### `ops::split_heads` and `ops::merge_heads`

Splitting and merging heads requires a true dimension **permutation**, not a flat reshape:

- **`ops::split_heads(x, n_heads)`**: views `(B, T, H * d)` as `(B, T, H, d)`, permutes axes to `(B, H, T, d)`, and returns contiguous shape `(B * H, T, d)`.
- **`ops::merge_heads(x, B, n_heads)`**: inverse permutation `(B, H, T, d) -> (B, T, H, d)`, returning contiguous shape `(B, T, H * d)`.
- **Backward:** each op's backward is the inverse permutation accumulated (`+=`) into `x->grad()`.

Why a flat reshape would be wrong: viewing `(B, T, H * d)` directly as `(B * H, T, d)` mixes elements from different time steps and different heads in the same slice. Permuting `(b, t, h, d)` to `(b * H + h, t, d)` keeps each head's full `T x d` sequence matrix contiguous for batched 3-D `matmul`.

## Scaled dot-product attention

`ops::scaled_dot_product_attention(Q, K, V, causal = false)` takes contiguous 3-D tensors `Q` of shape `(B, Tq, dk)`, `K` of shape `(B, Tk, dk)`, and `V` of shape `(B, Tk, dv)` and returns shape `(B, Tq, dv)`. Causal masking requires `Tq == Tk`.

```math
\text{Attention}(Q, K, V) = \text{softmax}\left(\frac{Q K^T}{\sqrt{d_k}} + M\right) V
```

Here $M$ is omitted when `causal == false` and applied via `ops::causal_mask` when `causal == true`.

Because every step uses an existing graph op (`transpose_last2`, `matmul`, `mul_scalar`, optional `causal_mask`, 3-D `softmax`, `matmul`), StakML derives the backward pass through `Q`, `K`, and `V` automatically via `backward()`.

## Multi-head self-attention (`nn::MultiHeadAttention`)

`nn::MultiHeadAttention(d_model, n_heads, causal = false)` requires `d_model % n_heads == 0` with `head_dim = d_model / n_heads`, and owns four `nn::Linear(d_model, d_model)` layers: `Wq`, `Wk`, `Wv`, and `Wo` (8 parameter tensors total).

For input `x` of shape `(B, T, d_model)`:

1. Reshape `x` to `(B * T, d_model)`, project `Q`, `K`, `V` via `Wq`, `Wk`, `Wv`, and reshape back to `(B, T, d_model)`.
2. Call `ops::split_heads` on `Q`, `K`, `V` to permute `(B, T, H, d) -> (B, H, T, d)` with shape `(B * H, T, d)`.
3. Run `ops::scaled_dot_product_attention(Qh, Kh, Vh, causal)` → `(B * H, T, d)`.
4. Call `ops::merge_heads` to permute back `(B, H, T, d) -> (B, T, H, d)` with shape `(B, T, d_model)`.
5. Reshape to `(B * T, d_model)`, project through `Wo`, and reshape back to `(B, T, d_model)`.

## Worked shape trace

For `B = 2, T = 3, d_model = 4, n_heads = 2` (`head_dim = 2`):

- `x`: `(2, 3, 4)`
- `Q`, `K`, `V` after projection: `(2, 3, 4)`
- `Qh`, `Kh`, `Vh` after `split_heads`: `(4, 3, 2)`
- `scores = Qh @ Kh.T`: `(4, 3, 3)`
- `weights = softmax(scaled)`: `(4, 3, 3)`
- `attn = weights @ Vh`: `(4, 3, 2)`
- `merged` after `merge_heads`: `(2, 3, 4)`
- Output after `Wo`: `(2, 3, 4)`

`test_mha_matches_per_head_forward` verifies this produces the exact same output as slicing each head `h`, running single-head `scaled_dot_product_attention` independently, concatenating along `d_model`, and applying `Wo`.
