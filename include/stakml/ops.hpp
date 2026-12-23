#pragma once
#include "tensor.hpp"

// ─────────────────────────────────────────────────────────────────────────────
// ops.hpp — Functional wrappers around Tensor methods.
//
// WHY THIS FILE EXISTS:
//   tensor.hpp knows how to compute things (matmul, relu, etc.).
//   ops.hpp knows how to RECORD what was computed and from what.
//
//   Every function here does two things:
//     1. Calls the underlying Tensor method to get the result data.
//     2. Stamps op_name_ and inputs_ on the result so the graph exists.
//
//   In Week 3, backward_fn_ gets attached here too — this is where
//   autograd lives. The Tensor methods themselves stay graph-unaware.
//
// OWNERSHIP MODEL:
//   Inputs are passed as shared_ptr<Tensor>. The result's inputs_ vector
//   holds those same pointers — no copies, just shared ownership.
//   This means the graph keeps inputs alive as long as any output refers
//   to them, which is exactly what you need for backprop.
// ─────────────────────────────────────────────────────────────────────────────

namespace stakml::ops {

// ── matmul ───────────────────────────────────────────────────────────────────
// 2-D: (M×K) @ (K×N) → (M×N)
// 3-D: (B×M×K) @ (B×K×N) → (B×M×N)  (batched, matching B, contiguous inputs)
inline Tensor matmul(std::shared_ptr<Tensor> a, std::shared_ptr<Tensor> b) {
    Tensor result = a->matmul(*b);
    result.op_name_ = "matmul";
    result.inputs_  = {a, b};

    result.grad();
    auto grad_out = result.grad_;

    result.backward_fn_ = [a, b, grad_out]() {
        // dC shape: {M, N} (2-D) or {B, M, N} (3-D)
        // dA = dC @ B.T  — use matmul_A_BT: no copy of B
        // dB = A.T @ dC  — use matmul_AT_B: no copy of A

        const Tensor& dC = *grad_out;

        Tensor dA = dC.matmul_A_BT(*b);   // dC:{(B,)M,N}, b:{(B,)K,N} → dA:{(B,)M,K}
        Tensor dB = a->matmul_AT_B(dC);   // a:{(B,)M,K}, dC:{(B,)M,N} → dB:{(B,)K,N}

        // accumulate into inputs' grads
        size_t nA = a->num_elements();
        size_t nB = b->num_elements();
        float* gaP = a->grad().raw_ptr();
        float* gbP = b->grad().raw_ptr();
        const float* daP = dA.raw_ptr();
        const float* dbP = dB.raw_ptr();
        accumulate(gaP, daP, nA);
        accumulate(gbP, dbP, nB);
    };

    return result;
}

// ── add ──────────────────────────────────────────────────────────────────────
// Element-wise add, identical shapes required.
inline Tensor add(std::shared_ptr<Tensor> a, std::shared_ptr<Tensor> b) {
    Tensor result = *a + *b;
    result.op_name_ = "add";
    result.inputs_  = {a, b};

    result.grad();                      // ensure grad_ exists before capture
    auto grad_out = result.grad_;       // shared_ptr, safe to capture

    result.backward_fn_ = [a, b, grad_out]() {
        // d_a += d_out, d_b += d_out
        // grad_out holds dL/d_result, we push dL/da and dL/db into a->grad() and b->grad()
        size_t n = a->num_elements();
        const float* gop = grad_out->raw_ptr();
        float*       gap = a->grad().raw_ptr();   // accumulate
        float*       gbp = b->grad().raw_ptr();   // accumulate
        #pragma omp parallel for schedule(static)
        for (size_t i = 0; i < n; ++i) {
            gap[i] += gop[i];
            gbp[i] += gop[i];
        }
    };

    return result;
}

// ── add_bias ─────────────────────────────────────────────────────────────────
// Broadcast add: x is {batch, N}, bias is {1, N}.
// Adds the same bias row to every row of x.
//
// CONCEPT: this is the most common broadcast pattern in MLPs.
//   x    shape {batch, out}
//   bias shape {1,     out}
//   out  shape {batch, out}   ← bias row repeated batch times
//
// We handle this manually because the general broadcast rules are
// complex; we'll generalise in a later week if needed.
inline Tensor add_bias(std::shared_ptr<Tensor> x, std::shared_ptr<Tensor> bias) {
    if (x->ndim() != 2 || bias->ndim() != 2)
        throw std::runtime_error("add_bias: both inputs must be 2-D");
    if (bias->shape_[0] != 1)
        throw std::runtime_error("add_bias: bias must have shape {1, N}");
    if (x->shape_[1] != bias->shape_[1])
        throw std::runtime_error("add_bias: feature dimension mismatch");

    size_t batch = x->shape_[0];
    size_t cols  = x->shape_[1];

    Tensor result({batch, cols});
    const float* xp = x->raw_ptr();
    const float* bp = bias->raw_ptr();
    float*       rp = result.raw_ptr();
    #pragma omp parallel for schedule(static) collapse(2)
    for (size_t i = 0; i < batch; ++i)
        for (size_t j = 0; j < cols; ++j)
            rp[i*cols + j] = xp[i*cols + j] + bp[j];

    result.op_name_ = "add_bias";
    result.inputs_  = {x, bias};

    // ── backward ─────────────────────────────────────────────────────────────
    result.grad();                    // force-create grad_ before capture
    auto grad_out = result.grad_;

    result.backward_fn_ = [x, bias, grad_out]() {
        size_t batch = x->shape_[0], cols = x->shape_[1];
        const float* gop = grad_out->raw_ptr();   // dL/d_result
        float*       gxp = x->grad().raw_ptr();   // accumulate into x
        float*       gbp = bias->grad().raw_ptr(); // accumulate into bias

        // Two separate parallel passes instead of one combined loop:
        // gbp[j] is a reduction over the batch dimension, so accumulating
        // it while parallelizing over i would race across threads. Splitting
        // the x-grad pass (safe over i, disjoint indices) from the bias-grad
        // pass (safe over j, each thread owns one column's sum) keeps both
        // parallel without a race.
        #pragma omp parallel for schedule(static) collapse(2)
        for (size_t i = 0; i < batch; ++i)
            for (size_t j = 0; j < cols; ++j)
                gxp[i*cols + j] += gop[i*cols + j];  // d_x = d_out (pass-through)

        #pragma omp parallel for schedule(static)
        for (size_t j = 0; j < cols; ++j) {
            float sum = 0.0f;
            for (size_t i = 0; i < batch; ++i)
                sum += gop[i*cols + j];
            gbp[j] += sum;                            // d_bias = sum over batch
        }
    };

    return result;
}

// ── relu ─────────────────────────────────────────────────────────────────────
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

// ── gelu ─────────────────────────────────────────────────────────────────────
// Gaussian Error Linear Unit (tanh approximation, GPT-2 / PyTorch "tanh"):
//   y = 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))
inline Tensor gelu(std::shared_ptr<Tensor> x) {
    constexpr float kSqrt2OverPi = 0.7978845608028654f; // sqrt(2 / pi)
    constexpr float kCubicCoeff  = 0.044715f;

    Tensor result(x->shape_);
    size_t n = x->num_elements();
    const float* xp = x->raw_ptr();
    float*       rp = result.raw_ptr();
    #pragma omp parallel for schedule(static)
    for (size_t i = 0; i < n; ++i) {
        float v = xp[i];
        float u = kSqrt2OverPi * (v + kCubicCoeff * v * v * v);
        rp[i] = 0.5f * v * (1.0f + std::tanh(u));
    }

    result.op_name_ = "gelu";
    result.inputs_  = {x};

    result.grad();                      // ensure grad_ exists before capture
    auto grad_out = result.grad_;       // shared_ptr, safe to capture

    result.backward_fn_ = [x, grad_out]() {
        // d_x += d_out * (0.5*(1 + t) + 0.5*x*(1 - t^2)*k*(1 + 3*c*x^2))
        // grad_out holds dL/d_result, we push dL/dx into x->grad()
        constexpr float kSqrt2OverPi = 0.7978845608028654f;
        constexpr float kCubicCoeff  = 0.044715f;

        size_t n = x->num_elements();
        const float* xp  = x->raw_ptr();
        const float* gop = grad_out->raw_ptr();
        float*       gxp = x->grad().raw_ptr();   // accumulate
        #pragma omp parallel for schedule(static)
        for (size_t i = 0; i < n; ++i) {
            float v  = xp[i];
            float v2 = v * v;
            float u  = kSqrt2OverPi * (v + kCubicCoeff * v2 * v);
            float t  = std::tanh(u);
            float du = kSqrt2OverPi * (1.0f + 3.0f * kCubicCoeff * v2);
            float dy = 0.5f * (1.0f + t) + 0.5f * v * (1.0f - t * t) * du;
            gxp[i] += gop[i] * dy;
        }
    };

    return result;
}

// ── sigmoid ──────────────────────────────────────────────────────────────────
inline Tensor sigmoid(std::shared_ptr<Tensor> x) {
    Tensor result = x->sigmoid();
    result.op_name_ = "sigmoid";
    result.inputs_  = {x};

    result.grad();                      // ensure grad_ exists before capture
    auto grad_out = result.grad_;       // shared_ptr, safe to capture
    auto out_data = result.data_;       // reuse forward output y = sigmoid(x)

    result.backward_fn_ = [x, grad_out, out_data]() {
        // d_x += d_out * y * (1 - y)
        // grad_out holds dL/d_result, we push dL/dx into x->grad()
        size_t n = x->num_elements();
        const float* yp  = out_data->data();
        const float* gop = grad_out->raw_ptr();
        float*       gxp = x->grad().raw_ptr();   // accumulate
        #pragma omp parallel for schedule(static)
        for (size_t i = 0; i < n; ++i) {
            float y = yp[i];
            gxp[i] += gop[i] * y * (1.0f - y);
        }
    };

    return result;
}

// ── tanh ─────────────────────────────────────────────────────────────────────
inline Tensor tanh_act(std::shared_ptr<Tensor> x) {
    Tensor result = x->tanh_act();
    result.op_name_ = "tanh";
    result.inputs_  = {x};

    result.grad();                      // ensure grad_ exists before capture
    auto grad_out = result.grad_;       // shared_ptr, safe to capture
    auto out_data = result.data_;       // reuse forward output y = tanh(x)

    result.backward_fn_ = [x, grad_out, out_data]() {
        // d_x += d_out * (1 - y * y)
        // grad_out holds dL/d_result, we push dL/dx into x->grad()
        size_t n = x->num_elements();
        const float* yp  = out_data->data();
        const float* gop = grad_out->raw_ptr();
        float*       gxp = x->grad().raw_ptr();   // accumulate
        #pragma omp parallel for schedule(static)
        for (size_t i = 0; i < n; ++i) {
            float y = yp[i];
            gxp[i] += gop[i] * (1.0f - y * y);
        }
    };

    return result;
}

// ── softmax ──────────────────────────────────────────────────────────────────
// Softmax along last dimension (2-D {R, C} or 3-D {B, T, C}).
inline Tensor softmax(std::shared_ptr<Tensor> x) {
    Tensor result = x->softmax();
    result.op_name_ = "softmax";
    result.inputs_  = {x};

    result.grad();                      // ensure grad_ exists before capture
    auto grad_out = result.grad_;       // shared_ptr, safe to capture
    auto out_data = result.data_;       // reuse forward output y = softmax(x)

    result.backward_fn_ = [x, grad_out, out_data]() {
        // per row: dot = sum_k(d_out_k * y_k), d_x_j += y_j * (d_out_j - dot)
        // grad_out holds dL/d_result, we push dL/dx into x->grad()
        size_t cols = x->shape_.back();
        size_t rows = x->num_elements() / cols;
        const float* yp  = out_data->data();
        const float* gop = grad_out->raw_ptr();
        float*       gxp = x->grad().raw_ptr();   // accumulate
        #pragma omp parallel for schedule(static)
        for (size_t i = 0; i < rows; ++i) {
            const float* row_y  = yp  + i * cols;
            const float* row_go = gop + i * cols;
            float*       row_gx = gxp + i * cols;

            float dot = 0.0f;
            for (size_t j = 0; j < cols; ++j)
                dot += row_go[j] * row_y[j];

            for (size_t j = 0; j < cols; ++j)
                row_gx[j] += row_y[j] * (row_go[j] - dot);
        }
    };

    return result;
}

// ── mul_scalar ───────────────────────────────────────────────────────────────
// Scalar multiply — used in loss scaling, learning rate application, etc.
inline Tensor mul_scalar(std::shared_ptr<Tensor> x, float scalar) {
    Tensor result = *x * scalar;
    result.op_name_ = "mul_scalar";
    result.inputs_  = {x};

    result.grad();                      // ensure grad_ exists before capture
    auto grad_out = result.grad_;       // shared_ptr, safe to capture

    result.backward_fn_ = [x, scalar, grad_out]() {
        // d_x += d_out * scalar
        // grad_out holds dL/d_result, we push dL/dx into x->grad()
        size_t n = x->num_elements();
        const float* gop = grad_out->raw_ptr();
        float*       gxp = x->grad().raw_ptr();   // accumulate
        #pragma omp parallel for schedule(static)
        for (size_t i = 0; i < n; ++i)
            gxp[i] += gop[i] * scalar;
    };

    return result;
}

// ── sub ──────────────────────────────────────────────────────────────────────
// Element-wise subtract, identical shapes required.
inline Tensor sub(std::shared_ptr<Tensor> a, std::shared_ptr<Tensor> b) {
    Tensor result = *a - *b;
    result.op_name_ = "sub";
    result.inputs_  = {a, b};

    result.grad();                      // ensure grad_ exists before capture
    auto grad_out = result.grad_;       // shared_ptr, safe to capture

    result.backward_fn_ = [a, b, grad_out]() {
        // d_a += d_out, d_b -= d_out
        // grad_out holds dL/d_result, we push dL/da and dL/db into a->grad() and b->grad()
        size_t n = a->num_elements();
        const float* gop = grad_out->raw_ptr();
        float*       gap = a->grad().raw_ptr();   // accumulate
        float*       gbp = b->grad().raw_ptr();   // accumulate
        #pragma omp parallel for schedule(static)
        for (size_t i = 0; i < n; ++i) {
            gap[i] += gop[i];
            gbp[i] -= gop[i];
        }
    };

    return result;
}

// ── layer_norm ───────────────────────────────────────────────────────────────
// Normalizes along the last dimension D (supports 2-D {N,D}, 3-D {B,T,D}, etc.).
//   y = gamma * (x - mean) / sqrt(var + eps) + beta
inline Tensor layer_norm(std::shared_ptr<Tensor> x,
                         std::shared_ptr<Tensor> gamma,
                         std::shared_ptr<Tensor> beta,
                         float eps = 1e-5f) {
    if (x->ndim() < 1)
        throw std::runtime_error("layer_norm: x must have at least 1 dimension");
    if (!x->is_contiguous() || !gamma->is_contiguous() || !beta->is_contiguous())
        throw std::runtime_error("layer_norm: inputs must be contiguous");

    size_t D = x->shape_.back();
    if (D == 0)
        throw std::runtime_error("layer_norm: last dimension must be > 0");
    if (gamma->num_elements() != D || beta->num_elements() != D)
        throw std::runtime_error("layer_norm: gamma and beta must have D elements");

    size_t rows = x->num_elements() / D;
    Tensor result(x->shape_);
    auto x_hat_data   = std::make_shared<std::vector<float>>(rows * D);
    auto inv_std_data = std::make_shared<std::vector<float>>(rows);

    const float* xp = x->raw_ptr();
    const float* gp = gamma->raw_ptr();
    const float* bp = beta->raw_ptr();
    float*       rp = result.raw_ptr();
    float*       xh = x_hat_data->data();
    float*       is = inv_std_data->data();

    float inv_D = 1.0f / static_cast<float>(D);
    #pragma omp parallel for schedule(static)
    for (size_t r = 0; r < rows; ++r) {
        const float* x_row  = xp + r * D;
        float*       r_row  = rp + r * D;
        float*       xh_row = xh + r * D;

        float mean = 0.0f;
        for (size_t j = 0; j < D; ++j)
            mean += x_row[j];
        mean *= inv_D;

        float var = 0.0f;
        for (size_t j = 0; j < D; ++j) {
            float diff = x_row[j] - mean;
            var += diff * diff;
        }
        var *= inv_D;

        float inv_std = 1.0f / std::sqrt(var + eps);
        is[r] = inv_std;

        for (size_t j = 0; j < D; ++j) {
            float norm = (x_row[j] - mean) * inv_std;
            xh_row[j] = norm;
            r_row[j]  = norm * gp[j] + bp[j];
        }
    }

    result.op_name_ = "layer_norm";
    result.inputs_  = {x, gamma, beta};

    result.grad();                      // ensure grad_ exists before capture
    auto grad_out = result.grad_;       // shared_ptr, safe to capture

    result.backward_fn_ = [x, gamma, beta, grad_out, x_hat_data, inv_std_data, rows, D]() {
        // d_gamma[j] += sum_r d_out[r,j] * x_hat[r,j]
        // d_beta[j]  += sum_r d_out[r,j]
        // d_x[r,j]   += (inv_std[r] / D) * (D * d_xhat[r,j] - sum(d_xhat) - x_hat[r,j] * sum(d_xhat * x_hat))
        const float* gop = grad_out->raw_ptr();
        const float* gp  = gamma->raw_ptr();
        const float* xh  = x_hat_data->data();
        const float* is  = inv_std_data->data();
        float*       gxp = x->grad().raw_ptr();       // accumulate
        float*       ggp = gamma->grad().raw_ptr();   // accumulate
        float*       gbp = beta->grad().raw_ptr();    // accumulate

        // Parallel over columns j (no race on gamma/beta reductions)
        #pragma omp parallel for schedule(static)
        for (size_t j = 0; j < D; ++j) {
            float sg = 0.0f;
            float sb = 0.0f;
            for (size_t r = 0; r < rows; ++r) {
                float go = gop[r * D + j];
                sg += go * xh[r * D + j];
                sb += go;
            }
            ggp[j] += sg;
            gbp[j] += sb;
        }

        // Parallel over rows r (disjoint slices of gxp)
        float fD = static_cast<float>(D);
        #pragma omp parallel for schedule(static)
        for (size_t r = 0; r < rows; ++r) {
            const float* go_row = gop + r * D;
            const float* xh_row = xh  + r * D;
            float*       gx_row = gxp + r * D;

            float s1 = 0.0f;
            float s2 = 0.0f;
            for (size_t j = 0; j < D; ++j) {
                float dxh = go_row[j] * gp[j];
                s1 += dxh;
                s2 += dxh * xh_row[j];
            }

            float scale = is[r] / fD;
            for (size_t j = 0; j < D; ++j) {
                float dxh = go_row[j] * gp[j];
                gx_row[j] += scale * (fD * dxh - s1 - xh_row[j] * s2);
            }
        }
    };

    return result;
}

// ── embedding ────────────────────────────────────────────────────────────────
// weight: {V, D} (2-D, contiguous), ids: length B*T in [0, V) → {B, T, D}
inline Tensor embedding(std::shared_ptr<Tensor> weight,
                        const std::vector<int>& ids,
                        size_t B, size_t T) {
    if (weight->ndim() != 2)
        throw std::runtime_error("embedding: weight must be 2-D {V, D}");
    if (!weight->is_contiguous())
        throw std::runtime_error("embedding: weight must be contiguous");
    if (ids.size() != B * T)
        throw std::runtime_error("embedding: ids.size() must equal B * T");

    size_t V = weight->shape_[0];
    size_t D = weight->shape_[1];
    size_t n_tokens = B * T;
    for (int id : ids) {
        if (id < 0 || static_cast<size_t>(id) >= V)
            throw std::runtime_error("embedding: token id out of range");
    }

    Tensor result({B, T, D});
    const float* wp = weight->raw_ptr();
    float*       rp = result.raw_ptr();
    #pragma omp parallel for schedule(static)
    for (size_t p = 0; p < n_tokens; ++p) {
        const float* src = wp + static_cast<size_t>(ids[p]) * D;
        float*       dst = rp + p * D;
        for (size_t d = 0; d < D; ++d)
            dst[d] = src[d];
    }

    result.op_name_ = "embedding";
    result.inputs_  = {weight};

    result.grad();                      // ensure grad_ exists before capture
    auto grad_out = result.grad_;       // shared_ptr, safe to capture

    result.backward_fn_ = [weight, grad_out, ids, n_tokens, D]() {
        // d_weight[ids[p], :] += d_out[p, :]  (sequential scatter-add to avoid races on repeated ids)
        const float* gop = grad_out->raw_ptr();
        float*       gwp = weight->grad().raw_ptr();   // accumulate
        for (size_t p = 0; p < n_tokens; ++p) {
            const float* go_row = gop + p * D;
            float*       gw_row = gwp + static_cast<size_t>(ids[p]) * D;
            for (size_t d = 0; d < D; ++d)
                gw_row[d] += go_row[d];
        }
    };

    return result;
}

// ── reshape ──────────────────────────────────────────────────────────────────
// Zero-copy view change on contiguous tensors; backward accumulates flat.
inline Tensor reshape(std::shared_ptr<Tensor> x,
                      const std::vector<size_t>& new_shape) {
    Tensor result = x->reshape(new_shape);
    result.op_name_ = "reshape";
    result.inputs_  = {x};

    result.grad();                      // ensure grad_ exists before capture
    auto grad_out = result.grad_;       // shared_ptr, safe to capture

    result.backward_fn_ = [x, grad_out]() {
        size_t n = x->num_elements();
        const float* gop = grad_out->raw_ptr();
        float*       gxp = x->grad().raw_ptr();   // accumulate
        #pragma omp parallel for schedule(static)
        for (size_t i = 0; i < n; ++i)
            gxp[i] += gop[i];
    };

    return result;
}

// ── transpose_last2 ──────────────────────────────────────────────────────────
// Swaps the last two dims of a contiguous 3-D tensor: {B, M, N} → {B, N, M}.
// Returns a contiguous copy so batched 3-D matmul accepts it directly.
inline Tensor transpose_last2(std::shared_ptr<Tensor> x) {
    if (x->ndim() != 3)
        throw std::runtime_error("transpose_last2: input must be 3-D");
    if (!x->is_contiguous())
        throw std::runtime_error("transpose_last2: input must be contiguous");

    size_t B = x->shape_[0];
    size_t M = x->shape_[1];
    size_t N = x->shape_[2];

    Tensor result({B, N, M});
    const float* xp = x->raw_ptr();
    float*       rp = result.raw_ptr();
    size_t stride = M * N;

    #pragma omp parallel for schedule(static)
    for (size_t b = 0; b < B; ++b) {
        const float* src = xp + b * stride;
        float*       dst = rp + b * stride;
        for (size_t i = 0; i < M; ++i)
            for (size_t j = 0; j < N; ++j)
                dst[j * M + i] = src[i * N + j];
    }

    result.op_name_ = "transpose_last2";
    result.inputs_  = {x};

    result.grad();                      // ensure grad_ exists before capture
    auto grad_out = result.grad_;       // shared_ptr, safe to capture

    result.backward_fn_ = [x, grad_out, B, M, N]() {
        // d_x[b, i, j] += d_out[b, j, i]
        const float* gop = grad_out->raw_ptr();
        float*       gxp = x->grad().raw_ptr();   // accumulate
        size_t stride = M * N;
        #pragma omp parallel for schedule(static)
        for (size_t b = 0; b < B; ++b) {
            const float* go_s = gop + b * stride;
            float*       gx_s = gxp + b * stride;
            for (size_t i = 0; i < M; ++i)
                for (size_t j = 0; j < N; ++j)
                    gx_s[i * N + j] += go_s[j * M + i];
        }
    };

    return result;
}

// ── causal_mask ──────────────────────────────────────────────────────────────
// Masks strictly upper-triangular entries (j > i) of {B, T, T} attention scores
// with -1e9f. Backward passes gradient through for j <= i and zeros j > i.
inline Tensor causal_mask(std::shared_ptr<Tensor> scores) {
    if (scores->ndim() != 3)
        throw std::runtime_error("causal_mask: input must be 3-D {B, T, T}");
    if (!scores->is_contiguous())
        throw std::runtime_error("causal_mask: input must be contiguous");
    size_t B = scores->shape_[0];
    size_t T = scores->shape_[1];
    if (scores->shape_[2] != T)
        throw std::runtime_error("causal_mask: last two dims must be equal (T, T)");

    constexpr float kMaskVal = -1e9f;
    Tensor result({B, T, T});
    const float* sp = scores->raw_ptr();
    float*       rp = result.raw_ptr();
    size_t stride = T * T;

    #pragma omp parallel for schedule(static)
    for (size_t b = 0; b < B; ++b) {
        const float* s_row = sp + b * stride;
        float*       r_row = rp + b * stride;
        for (size_t i = 0; i < T; ++i)
            for (size_t j = 0; j < T; ++j)
                r_row[i * T + j] = (j <= i) ? s_row[i * T + j] : kMaskVal;
    }

    result.op_name_ = "causal_mask";
    result.inputs_  = {scores};

    result.grad();                      // ensure grad_ exists before capture
    auto grad_out = result.grad_;       // shared_ptr, safe to capture

    result.backward_fn_ = [scores, grad_out, B, T]() {
        // d_scores[b, i, j] += (j <= i) ? d_out[b, i, j] : 0
        const float* gop = grad_out->raw_ptr();
        float*       gsp = scores->grad().raw_ptr();   // accumulate
        size_t stride = T * T;
        #pragma omp parallel for schedule(static)
        for (size_t b = 0; b < B; ++b) {
            const float* go_s = gop + b * stride;
            float*       gs_s = gsp + b * stride;
            for (size_t i = 0; i < T; ++i)
                for (size_t j = 0; j <= i; ++j)
                    gs_s[i * T + j] += go_s[i * T + j];
        }
    };

    return result;
}

// ── split_heads ──────────────────────────────────────────────────────────────
// Permutes {B, T, H*d} (viewed as {B, T, H, d}) → {B*H, T, d} (as {B, H, T, d}).
inline Tensor split_heads(std::shared_ptr<Tensor> x, size_t n_heads) {
    if (x->ndim() != 3)
        throw std::runtime_error("split_heads: input must be 3-D {B, T, D}");
    if (!x->is_contiguous())
        throw std::runtime_error("split_heads: input must be contiguous");
    size_t B = x->shape_[0];
    size_t T = x->shape_[1];
    size_t D = x->shape_[2];
    if (n_heads == 0 || D % n_heads != 0)
        throw std::runtime_error("split_heads: D must be divisible by n_heads");
    size_t d_head = D / n_heads;

    Tensor result({B * n_heads, T, d_head});
    const float* xp = x->raw_ptr();
    float*       rp = result.raw_ptr();

    #pragma omp parallel for schedule(static) collapse(2)
    for (size_t b = 0; b < B; ++b) {
        for (size_t h = 0; h < n_heads; ++h) {
            for (size_t t = 0; t < T; ++t) {
                const float* src = xp + ((b * T + t) * n_heads + h) * d_head;
                float*       dst = rp + ((b * n_heads + h) * T + t) * d_head;
                for (size_t d = 0; d < d_head; ++d)
                    dst[d] = src[d];
            }
        }
    }

    result.op_name_ = "split_heads";
    result.inputs_  = {x};

    result.grad();                      // ensure grad_ exists before capture
    auto grad_out = result.grad_;       // shared_ptr, safe to capture

    result.backward_fn_ = [x, grad_out, B, T, n_heads, d_head]() {
        // inverse permutation: (b, h, t, d) → (b, t, h, d)
        const float* gop = grad_out->raw_ptr();
        float*       gxp = x->grad().raw_ptr();   // accumulate
        #pragma omp parallel for schedule(static) collapse(2)
        for (size_t b = 0; b < B; ++b) {
            for (size_t t = 0; t < T; ++t) {
                for (size_t h = 0; h < n_heads; ++h) {
                    const float* go_s = gop + ((b * n_heads + h) * T + t) * d_head;
                    float*       gx_s = gxp + ((b * T + t) * n_heads + h) * d_head;
                    for (size_t d = 0; d < d_head; ++d)
                        gx_s[d] += go_s[d];
                }
            }
        }
    };

    return result;
}

// ── merge_heads ──────────────────────────────────────────────────────────────
// Permutes {B*H, T, d} (viewed as {B, H, T, d}) → {B, T, H*d} (as {B, T, H, d}).
inline Tensor merge_heads(std::shared_ptr<Tensor> x, size_t B, size_t n_heads) {
    if (x->ndim() != 3)
        throw std::runtime_error("merge_heads: input must be 3-D {B*H, T, d}");
    if (!x->is_contiguous())
        throw std::runtime_error("merge_heads: input must be contiguous");
    if (B == 0 || n_heads == 0 || x->shape_[0] != B * n_heads)
        throw std::runtime_error("merge_heads: dim 0 must equal B * n_heads");

    size_t T      = x->shape_[1];
    size_t d_head = x->shape_[2];

    Tensor result({B, T, n_heads * d_head});
    const float* xp = x->raw_ptr();
    float*       rp = result.raw_ptr();

    #pragma omp parallel for schedule(static) collapse(2)
    for (size_t b = 0; b < B; ++b) {
        for (size_t t = 0; t < T; ++t) {
            for (size_t h = 0; h < n_heads; ++h) {
                const float* src = xp + ((b * n_heads + h) * T + t) * d_head;
                float*       dst = rp + ((b * T + t) * n_heads + h) * d_head;
                for (size_t d = 0; d < d_head; ++d)
                    dst[d] = src[d];
            }
        }
    }

    result.op_name_ = "merge_heads";
    result.inputs_  = {x};

    result.grad();                      // ensure grad_ exists before capture
    auto grad_out = result.grad_;       // shared_ptr, safe to capture

    result.backward_fn_ = [x, grad_out, B, T, n_heads, d_head]() {
        // inverse permutation: (b, t, h, d) → (b, h, t, d)
        const float* gop = grad_out->raw_ptr();
        float*       gxp = x->grad().raw_ptr();   // accumulate
        #pragma omp parallel for schedule(static) collapse(2)
        for (size_t b = 0; b < B; ++b) {
            for (size_t h = 0; h < n_heads; ++h) {
                for (size_t t = 0; t < T; ++t) {
                    const float* go_s = gop + ((b * T + t) * n_heads + h) * d_head;
                    float*       gx_s = gxp + ((b * n_heads + h) * T + t) * d_head;
                    for (size_t d = 0; d < d_head; ++d)
                        gx_s[d] += go_s[d];
                }
            }
        }
    };

    return result;
}

// ── scaled_dot_product_attention ─────────────────────────────────────────────
// Q: {B, Tq, dk}, K: {B, Tk, dk}, V: {B, Tk, dv} → {B, Tq, dv}
// Composed from existing graph ops so backward flows through automatically.
inline Tensor scaled_dot_product_attention(
    std::shared_ptr<Tensor> Q,
    std::shared_ptr<Tensor> K,
    std::shared_ptr<Tensor> V,
    bool causal = false)
{
    if (Q->ndim() != 3 || K->ndim() != 3 || V->ndim() != 3)
        throw std::runtime_error("scaled_dot_product_attention: Q, K, V must be 3-D");
    size_t B  = Q->shape_[0];
    size_t Tq = Q->shape_[1];
    size_t dk = Q->shape_[2];
    size_t Tk = K->shape_[1];
    if (K->shape_[0] != B || V->shape_[0] != B)
        throw std::runtime_error("scaled_dot_product_attention: batch dims must match");
    if (K->shape_[2] != dk)
        throw std::runtime_error("scaled_dot_product_attention: Q and K last dims must match");
    if (V->shape_[1] != Tk)
        throw std::runtime_error("scaled_dot_product_attention: K and V seq dims must match");
    if (causal && Tq != Tk)
        throw std::runtime_error("scaled_dot_product_attention: causal mask requires Tq == Tk");

    auto Kt      = std::make_shared<Tensor>(transpose_last2(K));
    auto scores  = std::make_shared<Tensor>(matmul(Q, Kt));
    float scale  = 1.0f / std::sqrt(static_cast<float>(dk));
    auto scaled  = std::make_shared<Tensor>(mul_scalar(scores, scale));
    if (causal)
        scaled = std::make_shared<Tensor>(causal_mask(scaled));
    auto weights = std::make_shared<Tensor>(softmax(scaled));
    return matmul(weights, V);
}

// ── Graph inspection helper ──────────────────────────────────────────────────
// Prints the op chain from a result node back to leaves.
// Useful for debugging — run this after a forward pass to see the graph.
//
//   ops::print_graph(out);
//   // matmul → relu → matmul → [leaf] [leaf] → [leaf] [leaf]
//
inline void print_graph(const Tensor& t, int depth = 0) {
    std::string indent(depth * 2, ' ');
    if (t.op_name_.empty()) {
        std::cout << indent << "[leaf " << t.shape_str() << "]\n";
        return;
    }
    std::cout << indent << t.op_name_ << " → " << t.shape_str() << "\n";
    for (const auto& inp : t.inputs_)
        print_graph(*inp, depth + 1);
}

} // namespace stakml::ops