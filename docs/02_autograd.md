# Autograd

## The problem

Training a neural network means computing $\frac{\partial L}{\partial W}$ for every weight $W$ — how much does the loss change if we nudge $W$ slightly? With a tiny network you could derive this by hand. With a real one (dozens of layers, millions of parameters) you need the computer to do it automatically.

That's what autograd is: automatic differentiation via a dynamically-built computation graph.

## The computation graph

Every time you call an `ops::` function, it does two things:

1. Computes the output value (the forward pass result)
2. Records *what operation produced this output* and *which tensors were its inputs*

This recording is just two fields on the result `Tensor`:

```cpp
result.op_name_ = "matmul";       // what happened
result.inputs_  = {a, b};         // who the parents are (shared_ptr)
```

After a full forward pass, these links form a directed acyclic graph (DAG) — the computation graph. Leaf tensors (weights, inputs) have empty `inputs_`. Intermediate tensors point back to whoever created them.

![Autograd computation graph from x, W, b through matmul, add_bias, relu, log_softmax, and nll_loss](images/autograd_graph.svg)

## The backward pass

`tensor.backward()` (in `include/stakml/tensor.hpp`) does three things:

**Step 1: Seed the gradient if needed.** If `grad_` is null or all zeros, `backward()` sets `grad_ = Tensor(shape_, 1.0f)` to seed $\frac{\partial L}{\partial L} = 1$. If a non-zero upstream gradient is already present (e.g. seeded by `ops::nll_loss` or a weighted gradcheck), it is left untouched.

**Step 2: Topological sort.** Starting from the root tensor, walk the graph recursively following `inputs_`. Collect nodes in post-order, then reverse it. The result is a sequence where every node appears *before* its parents — i.e., consumers before producers.

```cpp
std::function<void(Tensor*)> build_topo = [&](Tensor* t) {
    if (visited.count(t)) return;
    visited.insert(t);
    for (auto& inp : t->inputs_)
        build_topo(inp.get());
    topo.push_back(t);
};
build_topo(this);
std::reverse(topo.begin(), topo.end());
```

**Step 3: Fire backward functions.** Walk the sorted list and call each node's `backward_fn_()`. Each function reads the node's own `grad_` (already filled in by consumers ahead of it) and *accumulates* the gradient into its inputs' `grad_` buffers.

```cpp
for (Tensor* t : topo)
    if (t->backward_fn_) t->backward_fn_();
```

The accumulation (`+=` not `=`) is important: a parameter used in multiple places receives gradient contributions from all of them, summed up correctly.

## How a backward function is attached

Inside `ops::relu` (`include/stakml/ops.hpp`):

```cpp
inline Tensor relu(std::shared_ptr<Tensor> x) {
    Tensor result = x->relu();
    result.op_name_ = "relu";
    result.inputs_  = {x};

    result.grad();                      // ensure grad_ exists before capture
    auto grad_out = result.grad_;       // shared_ptr, safe to capture

    result.backward_fn_ = [x, grad_out]() {
        // d_x += d_out * (x > 0)
        // grad_out holds dL/d_result, we push dL/dx into x->grad()
        size_t n = x->num_elements();
        const float* xp  = x->raw_ptr();
        const float* gop = grad_out->raw_ptr();
        float*       gxp = x->grad().raw_ptr();   // accumulate
        #pragma omp parallel for schedule(static)
        for (size_t i = 0; i < n; ++i)
            gxp[i] += gop[i] * (xp[i] > 0.0f ? 1.0f : 0.0f);
    };

    return result;
}
```

The closure captures `x` (the input) and `grad_out` (the result's gradient buffer, filled by consumers above this node). Both are `std::shared_ptr<Tensor>`, so they stay alive as long as the graph exists. For ops whose derivative depends on the forward output (`sigmoid`, `tanh_act`, `softmax`, `log_softmax`), the closure also captures `result.data_` (`std::shared_ptr<std::vector<float>>`) instead of `result` itself, avoiding both recomputation and reference cycles.

## Operation backward rules

All ops below live in `include/stakml/ops.hpp`, use `#pragma omp parallel for schedule(static)` in `backward_fn_`, and accumulate into input gradients (`+=` / `-=`). Let $g_y = \partial L / \partial y$ denote the upstream gradient stored in `grad_out`, and let $S$ denote any matching tensor shape.

### `ops::add`

Element-wise addition with identical input shapes.

- **Forward:** $y = a + b$ with shapes $S$ for $a$, $b$, and $y$.
- **Backward:**

```math
g_a += g_y, \qquad g_b += g_y
```

  All three tensors ($g_a$, $g_b$, $g_y$) have shape $S$.

- **Worked example** (from `test_add_backward_gradcheck`, shape `(1, 3)`):
  - $a = [0.5, -0.3, 1.2]$, $b = [-0.7, 0.2, 0.9]$
  - Forward: $y = [-0.2, -0.1, 2.1]$
  - Upstream gradient: $g_y = [0.3, -1.1, 0.7]$
  - Backward: $g_a = [0.3, -1.1, 0.7]$, $g_b = [0.3, -1.1, 0.7]$
- **Why it works:** Since $\partial (a_i + b_i) / \partial a_i = 1$ and $\partial (a_i + b_i) / \partial b_i = 1$, addition passes the upstream gradient unchanged to both inputs. Each loop iteration accesses only index `i`, so parallel execution is safe even if `a` and `b` alias (in which case `a->grad()` receives $2 g_y$).

### `ops::sub`

Element-wise subtraction with identical input shapes.

- **Forward:** $y = a - b$ with shapes $S$ for $a$, $b$, and $y$.
- **Backward:**

```math
g_a += g_y, \qquad g_b -= g_y
```

  All three tensors ($g_a$, $g_b$, $g_y$) have shape $S$.

- **Worked example** (from `test_sub_backward_gradcheck`, shape `(1, 3)`):
  - $a = [0.5, -0.3, 1.2]$, $b = [-0.7, 0.2, 0.9]$
  - Forward: $y = [1.2, -0.5, 0.3]$
  - Upstream gradient: $g_y = [0.4, -1.2, 0.8]$
  - Backward: $g_a = [0.4, -1.2, 0.8]$, $g_b = [-0.4, 1.2, -0.8]$
- **Why it works:** $\partial (a_i - b_i) / \partial a_i = +1$ and $\partial (a_i - b_i) / \partial b_i = -1$. Nudging $b_i$ upward decreases $y_i$ by the same amount, so the gradient into $b$ is negated. If `a` and `b` alias, `gap[i] += gop[i]; gbp[i] -= gop[i];` cancels to $0$, matching $d(a - a)/da = 0$.

### `ops::mul_scalar`

Multiplies every element of a tensor by a constant scalar $s$.

- **Forward:** $y = s x$ with shapes $S$ for $x$ and $y$, and scalar $s \in \mathbb{R}$.
- **Backward:**

```math
g_x += s g_y
```

  Both $g_x$ and $g_y$ have shape $S$.

- **Worked example** (from `test_mul_scalar_backward_gradcheck`, shape `(1, 4)`):
  - $x = [-1.5, 0.3, 2.0, -0.7]$, $s = -2.5$
  - Forward: $y = [3.75, -0.75, -5.0, 1.75]$
  - Upstream gradient: $g_y = [0.3, -1.1, 0.7, 1.4]$
  - Backward: $g_x = [-0.75, 2.75, -1.75, -3.5]$
- **Why it works:** Scaling is linear with derivative $\partial (s x_i) / \partial x_i = s$. Negative $s$ flips the sign of the upstream gradient, and $|s|$ scales its magnitude.

### `ops::sigmoid`

Element-wise logistic sigmoid. The backward closure captures `out_data = result.data_` to reuse $y = \sigma(x)$.

- **Forward:** $y_i = \sigma(x_i) = 1 / (1 + e^{-x_i})$ with shapes $S$ for $x$ and $y$.
- **Backward:**

```math
g_{x,i} += g_{y,i} y_i (1 - y_i)
```

  Tensors $g_x$, $g_y$, and $y$ all have shape $S$.

- **Worked example** (shape `(1, 2)`):
  - $x = [0, \ln 3] \approx [0, 1.0986]$
  - Forward: $y = [0.5, 0.75]$
  - Local derivatives $y(1 - y)$: $[0.25, 0.1875]$
  - Upstream gradient: $g_y = [2.0, -4.0]$
  - Backward: $g_x = [0.5, -0.75]$
- **Why it works:** Differentiating $(1 + e^{-x})^{-1}$ gives:

```math
\frac{d}{dx} \sigma(x) = \frac{e^{-x}}{(1 + e^{-x})^2} = \frac{1}{1 + e^{-x}} \cdot \frac{e^{-x}}{1 + e^{-x}} = y(1 - y)
```

  Reusing `result.data_` avoids recomputing `std::exp(-x)` in backward. When $|x|$ is large, $y$ saturates near $0$ or $1$, making $y(1 - y) \approx 0$ (vanishing gradient).

### `ops::tanh_act`

Element-wise hyperbolic tangent. The backward closure captures `out_data = result.data_` to reuse $y = \tanh(x)$.

- **Forward:**

```math
y_i = \tanh(x_i) = \frac{e^{x_i} - e^{-x_i}}{e^{x_i} + e^{-x_i}}
```

  Both $x$ and $y$ have shape $S$.

- **Backward:**

```math
g_{x,i} += g_{y,i} (1 - y_i^2)
```

  Tensors $g_x$, $g_y$, and $y$ all have shape $S$.

- **Worked example** (shape `(1, 2)`):
  - $x = [0, \mathrm{atanh}(0.5)] \approx [0, 0.5493]$
  - Forward: $y = [0.0, 0.5]$
  - Local derivatives $1 - y^2$: $[1.0, 0.75]$
  - Upstream gradient: $g_y = [1.5, -2.0]$
  - Backward: $g_x = [1.5, -1.5]$
- **Why it works:** Writing $\tanh(x) = \sinh(x) / \cosh(x)$ and applying the quotient rule gives:

```math
\frac{d}{dx} \tanh(x) = \frac{\cosh^2 x - \sinh^2 x}{\cosh^2 x} = 1 - \tanh^2 x = 1 - y^2
```

  Reusing `result.data_` avoids calling `std::tanh` again during backward.

### `ops::gelu`

Element-wise Gaussian Error Linear Unit using the standard `tanh` approximation (also wrapped by `nn::GELU`).

- **Forward** (with $k = \sqrt{2 / \pi} \approx 0.7979$ and $c = 0.044715$):

```math
u = k(x + c x^3), \qquad t = \tanh(u), \qquad y = 0.5 x (1 + t)
```

  Both $x$ and $y$ have shape $S$.

- **Backward:**

```math
\frac{du}{dx} = k(1 + 3 c x^2), \qquad g_{x,i} += g_{y,i} \left(0.5(1 + t_i) + 0.5 x_i (1 - t_i^2) \frac{du_i}{dx_i}\right)
```

  Tensors $g_x$ and $g_y$ have shape $S$.

- **Worked example** (from `test_gelu_backward_manual`, shape `(1, 2)`):
  - $x = [0.0, 1.0]$
  - Forward: $y \approx [0.0, 0.8412]$
  - Local derivatives: $[0.5, 1.0830]$
  - Upstream gradient: $g_y = [2.0, -1.0]$
  - Backward: $g_x \approx [1.0, -1.0830]$
- **Why it works:** Applying the product rule to $0.5 x (1 + t)$ gives $0.5(1 + t) + 0.5 x (dt / dx)$, where $dt / dx = (1 - t^2)(du / dx)$ from the `tanh` derivative and chain rule. Unlike ReLU, GELU is smooth around $0$ and lets small negative inputs pass a smooth non-zero gradient.

### `ops::embedding`

Lookup table mapping integer token IDs `ids` of shape `(B, T)` to rows of a contiguous weight table `W` of shape `(V, D)`, returning shape `(B, T, D)` (also wrapped by standalone `nn::Embedding`, initialized with `std = 0.02`).

- **Forward** (each flat token position `p = b * T + t` selects row `ids[p]`):

```math
Y_{b,t,d} = W_{\text{ids}[b,t], d}
```

- **Backward** (scatter-add into `W->grad_` of shape `(V, D)`):

```math
g_{W,v,d} += \sum_{\text{ids}[b,t] = v} g_{Y,b,t,d}
```

- **Worked example** (from `test_embedding_backward_repeated_ids_manual`, `V = 4, D = 2`, `B = 1, T = 3`, `ids = [2, 0, 2]`):
  - Forward picks rows `W[2]`, `W[0]`, `W[2]` into `Y` of shape `(1, 3, 2)`.
  - Upstream gradient:

```math
g_Y = \begin{bmatrix} 0.1 & 0.2 \\ 1.0 & -0.5 \\ 0.3 & 0.4 \end{bmatrix}
```

  - Backward into `W->grad_` (shape `(4, 2)`):
    - row `0`: `[1.0, -0.5]` (selected once at position `1`)
    - row `1`: `[0.0, 0.0]` (unused)
    - row `2`: `[0.4, 0.6]` (summed from positions `0` and `2`)
    - row `3`: `[0.0, 0.0]` (unused)
- **Why it works:** Embedding lookup is equivalent to multiplying a one-hot matrix $E$ of shape `(B * T, V)` by $W$, so its gradient is $E^T g_Y$, which sums every upstream row that selected token $v$. Forward gathers disjoint output rows in parallel with OpenMP; backward runs sequentially so repeated token IDs never race on `gW[id * D + d]` and float summation stays deterministic.

### `ops::layer_norm`

Normalizes each row independently across the last dimension `D` (supports 2-D `(N, D)`, 3-D `(B, T, D)`, and higher ranks; wrapped by `nn::LayerNorm`). Saves normalized values `x_hat_data` and per-row inverse std `inv_std_data` for backward.

- **Forward** (each row $r \in \{0, \dots, R-1\}$ of length $D$, with `gamma` and `beta` of shape `(1, D)`):

```math
\mu_r = \frac{1}{D} \sum_{j=0}^{D-1} x_{r,j}, \qquad \sigma_r^2 = \frac{1}{D} \sum_{j=0}^{D-1} (x_{r,j} - \mu_r)^2
```

```math
\text{inv}_r = \frac{1}{\sqrt{\sigma_r^2 + \varepsilon}}, \qquad \hat{x}_{r,j} = (x_{r,j} - \mu_r)\,\text{inv}_r, \qquad y_{r,j} = \gamma_j \hat{x}_{r,j} + \beta_j
```

- **Backward** (let $d\hat{x}_{r,j} = g_{y,r,j}\gamma_j$, with `gamma` and `beta` reduced across rows in parallel over `j`, and `x` accumulated in parallel over rows `r`):

```math
g_{\gamma,j} += \sum_{r=0}^{R-1} g_{y,r,j} \hat{x}_{r,j}, \qquad g_{\beta,j} += \sum_{r=0}^{R-1} g_{y,r,j}
```

```math
s_1 = \sum_{k=0}^{D-1} d\hat{x}_{r,k}, \qquad s_2 = \sum_{k=0}^{D-1} d\hat{x}_{r,k}\hat{x}_{r,k}, \qquad g_{x,r,j} += \frac{\text{inv}_r}{D}\left(D\,d\hat{x}_{r,j} - s_1 - \hat{x}_{r,j} s_2\right)
```

- **Worked example** (one row, `R = 1, D = 2`, $\varepsilon \approx 0$):
  - $x = [1.0, 3.0]$, $\gamma = [2.0, 1.0]$, $\beta = [0.5, -0.5]$
  - Forward: $\mu = 2.0$, $\sigma^2 = 1.0$, $\text{inv} = 1.0$, $\hat{x} = [-1.0, 1.0]$, $y = [-1.5, 0.5]$
  - Upstream gradient: $g_y = [1.0, 3.0]$
  - Parameter grads: $g_\gamma = [-1.0, 3.0]$, $g_\beta = [1.0, 3.0]$
  - Input grad: $d\hat{x} = [2.0, 3.0]$, $s_1 = 5.0$, $s_2 = 1.0$, so:

```math
g_x = \frac{1}{2}\left([4.0, 6.0] - 5.0 - [-1.0, 1.0]\cdot 1.0\right) = [0.0, 0.0]
```

- **Why it works:** For a 2-element row, shifting both inputs preserves the mean-subtracted difference and scaling both inputs by the same factor cancels with $\sigma$, so $\partial \hat{x} / \partial x = 0$ — the gradient is carried entirely by $\gamma$ and $\beta$. For $D > 2$, subtracting the projections onto the constant vector ($s_1$) and $\hat{x}$ ($s_2$) removes sensitivity to shifts and scales along the last dimension while staying $O(D)$ per row.

### `ops::softmax` (2-D, row-wise)

Applies softmax independently across each row of a 2-D tensor. `Tensor::softmax()` subtracts the row maximum $m_r$ for numerical stability; the backward closure captures `out_data = result.data_` to reuse $y$.

- **Forward** ($x$ and $y$ have shape `(R, C)`):

```math
y_{r,j} = \frac{e^{x_{r,j} - m_r}}{\sum_{k=0}^{C-1} e^{x_{r,k} - m_r}}, \qquad m_r = \max_{0 \le k < C} x_{r,k}
```

- **Backward** ($g_x$, $g_y$, and $y$ have shape `(R, C)`, parallelized over rows $r$):

```math
\text{dot}_r = \sum_{k=0}^{C-1} g_{y,r,k} y_{r,k}, \qquad g_{x,r,j} += y_{r,j} (g_{y,r,j} - \text{dot}_r)
```

- **Worked example** (one row, `R = 1, C = 3`):
  - $x = [\ln 0.5, \ln 0.3, \ln 0.2] \approx [-0.6931, -1.2040, -1.6094]$
  - Forward: $y = [0.5, 0.3, 0.2]$
  - Upstream gradient: $g_y = [1.0, 2.0, 0.0]$
  - Row dot product: $\text{dot} = 1.0(0.5) + 2.0(0.3) + 0.0(0.2) = 1.1$
  - Backward:
    - $g_{x,0} = 0.5(1.0 - 1.1) = -0.05$
    - $g_{x,1} = 0.3(2.0 - 1.1) = +0.27$
    - $g_{x,2} = 0.2(0.0 - 1.1) = -0.22$
  - Notice $g_{x,0} + g_{x,1} + g_{x,2} = 0$.
- **Why it works:** Subtracting $m_r$ multiplies numerator and denominator by $e^{-m_r}$, leaving both $y$ and its derivative unchanged. Because the denominator couples all elements in a row, the Jacobian is $\partial y_{r,k} / \partial x_{r,j} = y_{r,k}(\delta_{kj} - y_{r,j})$. Summing over $k$ yields:

```math
\sum_{k} g_{y,r,k} y_{r,k} (\delta_{kj} - y_{r,j}) = y_{r,j} \left(g_{y,r,j} - \sum_k g_{y,r,k} y_{r,k}\right)
```

  which computes the Jacobian-vector product in $O(C)$ per row instead of materializing a $C \times C$ matrix. Because shifting every logit in a row by a constant leaves softmax unchanged, the gradients in each row always sum to $0$ — and uniform upstream weights ($g_{y,r,j} = c$) give identically zero gradient, so gradchecks must use non-uniform weights.

For `ops::matmul` (2-D and batched 3-D), see [`docs/03_matmul.md`](03_matmul.md). For `ops::log_softmax` and `ops::nll_loss`, see [`docs/05_loss.md`](05_loss.md).

## Why `shared_ptr` for `inputs_`?

`inputs_` holds `shared_ptr<Tensor>`. This means:

- The graph keeps its inputs alive. If you discard intermediate tensors after the forward pass, they aren't freed — the graph is still holding references.
- When the graph is eventually destroyed, all intermediate nodes are freed in the right order.

This is the same ownership model as PyTorch's autograd engine, just without a separate C++ object for `grad_fn`.

## Gradient accumulation vs assignment

Gradients always `+=` (or `-=` for the subtrahend of `sub`), never `=`. This is correct because:

1. A parameter might be used in multiple places in the graph. Each use adds its contribution.
2. You might call `backward()` multiple times before `zero_grad()` (gradient accumulation over mini-batches).

After each optimizer step, call `zero_grad()` to clear the buffers before the next forward pass.

## Usage pattern

```cpp
// 1. Forward pass (builds graph implicitly)
auto logits = std::make_shared<Tensor>(model.forward(x));
auto lp     = std::make_shared<Tensor>(ops::log_softmax(logits));
float loss  = ops::nll_loss(*lp, labels);  // seeds lp->grad_

// 2. Backward pass (topological sort + fire backward_fn_s)
lp->backward();

// 3. Parameter update
opt.step();

// 4. Clear gradients for next iteration
opt.zero_grad();
```

## Debugging the graph

```cpp
ops::print_graph(result);
// relu → (3, 10)
//   add_bias → (3, 10)
//     matmul → (3, 10)
//       [leaf (3, 4)]
//       [leaf (4, 10)]
//     [leaf (1, 10)]
```
