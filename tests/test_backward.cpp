#include "stakml/tensor.hpp"
#include "stakml/ops.hpp"
#include "stakml/nn.hpp"
#include "stakml/loss.hpp"
#include "stakml/optim.hpp"
#include <iostream>
#include <cmath>
#include <string>
#include <unordered_set>

using namespace stakml;

static int pass_count = 0;
static int fail_count = 0;

#define RUN_TEST(fn) do {                               \
    try {                                               \
        fn();                                           \
        std::cout << "  [PASS] " #fn "\n";              \
        ++pass_count;                                   \
    } catch (std::exception& e) {                       \
        std::cout << "  [FAIL] " #fn "\n"               \
                  << "        " << e.what() << "\n";    \
        ++fail_count;                                   \
    }                                                   \
} while(0)

#define ASSERT(cond) do {                               \
    if (!(cond)) throw std::runtime_error(              \
        "Assertion failed: " #cond                      \
        " at line " + std::to_string(__LINE__));        \
} while(0)

#define ASSERT_NEAR(a, b, eps) do {                                 \
    if (std::abs((float)(a) - (float)(b)) > (float)(eps))           \
        throw std::runtime_error(                                   \
            std::string("Expected ~") + std::to_string((float)(b))  \
            + " got " + std::to_string((float)(a))                  \
            + " at line " + std::to_string(__LINE__));              \
} while(0)

// ─────────────────────────────────────────────────────────────────────────────
// Numerical gradient checker
//
// For each element i of tensor t, computes:
//   (loss(t[i] + eps) - loss(t[i] - eps)) / (2*eps)
// and compares to t->grad_->raw_ptr()[i].
//
// loss_fn must return a scalar float.
// ─────────────────────────────────────────────────────────────────────────────
void grad_check(
    std::shared_ptr<Tensor> t,
    std::function<float()> loss_fn,
    float eps = 1e-3f,
    float tol = 1e-2f)
{
    size_t n = t->num_elements();
    float* p = t->raw_ptr();

    for (size_t i = 0; i < n; ++i) {
        float orig = p[i];

        p[i] = orig + eps;
        float lp = loss_fn();

        p[i] = orig - eps;
        float lm = loss_fn();

        p[i] = orig;  // restore

        float numerical = (lp - lm) / (2.0f * eps);
        float analytic  = t->grad_->raw_ptr()[i];

        if (std::abs(numerical - analytic) > tol) {
            throw std::runtime_error(
                "Grad check failed at index " + std::to_string(i)
                + ": numerical=" + std::to_string(numerical)
                + " analytic=" + std::to_string(analytic));
        }
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// Tests
// ─────────────────────────────────────────────────────────────────────────────

// ── relu backward: manual check ───────────────────────────────────────────────
// y = relu([-1, 2, -3, 4])
// dy/dx = [0, 1, 0, 1]
// so x->grad after backward() = [0, 1, 0, 1]
void test_relu_backward_manual() {
    auto x = std::make_shared<Tensor>(
        std::vector<size_t>{1, 4},
        std::vector<float>{-1.f, 2.f, -3.f, 4.f});

    Tensor y = ops::relu(x);
    y.backward();

    ASSERT(x->grad_ != nullptr);
    ASSERT_NEAR(x->grad_->raw_ptr()[0], 0.0f, 1e-5f);  // -1 → dead
    ASSERT_NEAR(x->grad_->raw_ptr()[1], 1.0f, 1e-5f);  // 2  → alive
    ASSERT_NEAR(x->grad_->raw_ptr()[2], 0.0f, 1e-5f);  // -3 → dead
    ASSERT_NEAR(x->grad_->raw_ptr()[3], 1.0f, 1e-5f);  // 4  → alive
}

// ── relu backward: grad check ─────────────────────────────────────────────────
void test_relu_backward_gradcheck() {
    auto x = std::make_shared<Tensor>(
        std::vector<size_t>{2, 3},
        std::vector<float>{0.5f, -1.f, 2.f, -0.3f, 1.5f, -2.f});

    // loss = sum(relu(x))
    auto loss_fn = [&]() -> float {
        Tensor y = ops::relu(x);
        return y.sum_all();
    };

    // run backward once to get analytic grads
    Tensor y = ops::relu(x);
    y.backward();

    grad_check(x, loss_fn);
}

// ── embedding: forward and error checks ───────────────────────────────────────
void test_embedding_forward_and_errors() {
    auto W = std::make_shared<Tensor>(
        std::vector<size_t>{4, 2},
        std::vector<float>{1, 2,
                           3, 4,
                           5, 6,
                           7, 8});
    std::vector<int> ids = {2, 0, 2,
                            1, 3, 2};
    Tensor y = ops::embedding(W, ids, 2, 3);
    ASSERT(y.shape_ == (std::vector<size_t>{2, 3, 2}));
    ASSERT_NEAR(y.at({0, 0, 0}), 5.0f, 1e-6f);
    ASSERT_NEAR(y.at({0, 0, 1}), 6.0f, 1e-6f);
    ASSERT_NEAR(y.at({0, 1, 0}), 1.0f, 1e-6f);
    ASSERT_NEAR(y.at({0, 2, 0}), 5.0f, 1e-6f);
    ASSERT_NEAR(y.at({1, 0, 0}), 3.0f, 1e-6f);
    ASSERT_NEAR(y.at({1, 1, 1}), 8.0f, 1e-6f);
    ASSERT_NEAR(y.at({1, 2, 1}), 6.0f, 1e-6f);

    auto expect_throws = [](auto&& fn) {
        bool threw = false;
        try { fn(); } catch (const std::runtime_error&) { threw = true; }
        ASSERT(threw);
    };

    expect_throws([&]() { ops::embedding(W, {-1, 0}, 1, 2); });   // negative id
    expect_throws([&]() { ops::embedding(W, {0, 4}, 1, 2); });    // id >= V
    expect_throws([&]() { ops::embedding(W, {0, 1}, 1, 3); });    // size != B*T
    auto w3d = std::make_shared<Tensor>(std::vector<size_t>{2, 2, 2});
    expect_throws([&]() { ops::embedding(w3d, {0, 1}, 1, 2); });  // non-2-D
    auto w_nc = std::make_shared<Tensor>(W->transpose());
    expect_throws([&]() { ops::embedding(w_nc, {0, 1}, 1, 2); }); // non-contiguous
}

// ── embedding backward: repeated ids manual check ─────────────────────────────
void test_embedding_backward_repeated_ids_manual() {
    auto W = std::make_shared<Tensor>(
        std::vector<size_t>{4, 2},
        std::vector<float>{1, 2,
                           3, 4,
                           5, 6,
                           7, 8});
    std::vector<int> ids = {2, 0, 2};
    float w[6] = {0.1f, 0.2f,
                  1.0f, -0.5f,
                  0.3f, 0.4f};

    Tensor y = ops::embedding(W, ids, 1, 3);
    for (size_t i = 0; i < 6; ++i)
        y.grad().raw_ptr()[i] = w[i];
    y.backward();

    ASSERT(W->grad_ != nullptr);
    ASSERT(W->grad_->shape_ == (std::vector<size_t>{4, 2}));
    // row 0: single occurrence
    ASSERT_NEAR(W->grad_->at({0, 0}),  1.0f, 1e-5f);
    ASSERT_NEAR(W->grad_->at({0, 1}), -0.5f, 1e-5f);
    // row 1: unused
    ASSERT_NEAR(W->grad_->at({1, 0}),  0.0f, 1e-5f);
    ASSERT_NEAR(W->grad_->at({1, 1}),  0.0f, 1e-5f);
    // row 2: summed from positions 0 and 2
    ASSERT_NEAR(W->grad_->at({2, 0}),  0.4f, 1e-5f);
    ASSERT_NEAR(W->grad_->at({2, 1}),  0.6f, 1e-5f);
    // row 3: unused
    ASSERT_NEAR(W->grad_->at({3, 0}),  0.0f, 1e-5f);
    ASSERT_NEAR(W->grad_->at({3, 1}),  0.0f, 1e-5f);

    // second backward() must accumulate (+=)
    y.backward();
    ASSERT_NEAR(W->grad_->at({2, 0}),  0.8f, 1e-5f);
    ASSERT_NEAR(W->grad_->at({2, 1}),  1.2f, 1e-5f);
}

// ── embedding backward: weighted grad check ───────────────────────────────────
void test_embedding_backward_gradcheck() {
    auto W = std::make_shared<Tensor>(Tensor::randn({5, 3}, 0.0f, 0.5f));
    std::vector<int> ids = {3, 0, 3,
                            2, 3, 0};   // rows 1 and 4 unused; 0 and 3 repeated
    std::vector<float> w = {0.4f, -1.1f, 0.7f, 0.2f, -0.5f, 1.3f,
                            -0.9f, 0.6f, 1.2f, -0.3f, 0.8f, -1.4f,
                            0.5f, 1.0f, -0.6f, 1.1f, -0.2f, 0.9f};

    auto loss_fn = [&]() -> float {
        Tensor y = ops::embedding(W, ids, 2, 3);
        float sum = 0.0f;
        for (size_t i = 0; i < w.size(); ++i)
            sum += y.raw_ptr()[i] * w[i];
        return sum;
    };

    Tensor y = ops::embedding(W, ids, 2, 3);
    for (size_t i = 0; i < w.size(); ++i)
        y.grad().raw_ptr()[i] = w[i];
    y.backward();

    grad_check(W, loss_fn);
}

// ── Embedding layer integration with batched 3-D matmul ───────────────────────
void test_embedding_layer_integration() {
    nn::Embedding emb(5, 3);
    ASSERT(emb.parameters().size() == 1u);
    ASSERT(emb.parameters()[0] == emb.W);
    ASSERT(emb.W->shape_ == (std::vector<size_t>{5, 3}));

    std::vector<int> ids = {1, 4, 1, 2, 0, 4};
    auto x = std::make_shared<Tensor>(emb.forward(ids, 2, 3));
    auto proj = std::make_shared<Tensor>(Tensor::randn({2, 3, 2}, 0.0f, 0.5f));
    Tensor out = ops::matmul(x, proj);
    ASSERT(out.shape_ == (std::vector<size_t>{2, 3, 2}));

    std::vector<float> w = {0.3f, -0.7f, 1.2f, -0.4f, 0.8f, 0.5f,
                            -1.1f, 0.6f, 0.2f, 0.9f, -0.3f, 1.4f};
    for (size_t i = 0; i < w.size(); ++i)
        out.grad().raw_ptr()[i] = w[i];
    out.backward();

    ASSERT(emb.W->grad_ != nullptr);
    ASSERT(emb.W->grad_->shape_ == (std::vector<size_t>{5, 3}));
    // row 3 was unused, so its gradient must remain 0
    for (size_t d = 0; d < 3; ++d)
        ASSERT_NEAR(emb.W->grad_->at({3, d}), 0.0f, 1e-6f);
}

// ── gelu backward: manual + grad check ────────────────────────────────────────
void test_gelu_backward_manual() {
    auto x = std::make_shared<Tensor>(
        std::vector<size_t>{1, 2},
        std::vector<float>{0.0f, 1.0f});
    float w[2] = {2.0f, -1.0f};

    nn::GELU gelu_layer;
    Tensor y = gelu_layer.forward(x);
    ASSERT_NEAR(y.raw_ptr()[0], 0.0f, 1e-5f);
    ASSERT_NEAR(y.raw_ptr()[1], 0.841192f, 1e-4f);

    for (size_t i = 0; i < 2; ++i)
        y.grad().raw_ptr()[i] = w[i];
    y.backward();

    ASSERT_NEAR(x->grad_->raw_ptr()[0], 1.0f, 1e-5f);        // 2.0 * 0.5
    ASSERT_NEAR(x->grad_->raw_ptr()[1], -1.082964f, 1e-4f);  // -1.0 * 1.082964
}

void test_gelu_backward_gradcheck() {
    auto x = std::make_shared<Tensor>(
        std::vector<size_t>{2, 3},
        std::vector<float>{-2.0f, -0.5f, 0.0f,
                           0.4f, 1.1f, 2.0f});
    float w[6] = {0.7f, -1.2f, 0.5f,
                  1.4f, -0.8f, 0.3f};

    // loss = sum(w * gelu(x)) — non-uniform upstream weights
    auto loss_fn = [&]() -> float {
        Tensor y = ops::gelu(x);
        float sum = 0.0f;
        for (size_t i = 0; i < 6; ++i)
            sum += y.raw_ptr()[i] * w[i];
        return sum;
    };

    Tensor y = ops::gelu(x);
    for (size_t i = 0; i < 6; ++i)
        y.grad().raw_ptr()[i] = w[i];
    y.backward();

    grad_check(x, loss_fn);
}

// ── layer_norm: forward, errors, and weighted grad checks ─────────────────────
void test_layer_norm_forward_and_errors() {
    auto x = std::make_shared<Tensor>(
        std::vector<size_t>{2, 4},
        std::vector<float>{1, 2, 3, 4,
                           10, 20, 30, 40});
    auto gamma = std::make_shared<Tensor>(Tensor::ones({1, 4}));
    auto beta  = std::make_shared<Tensor>(Tensor::zeros({1, 4}));

    Tensor y = ops::layer_norm(x, gamma, beta);
    ASSERT(y.shape_ == (std::vector<size_t>{2, 4}));
    for (size_t r = 0; r < 2; ++r) {
        float mean = 0.0f;
        for (size_t j = 0; j < 4; ++j) mean += y.at({r, j});
        mean /= 4.0f;
        ASSERT_NEAR(mean, 0.0f, 1e-5f);

        float var = 0.0f;
        for (size_t j = 0; j < 4; ++j) {
            float d = y.at({r, j}) - mean;
            var += d * d;
        }
        var /= 4.0f;
        ASSERT_NEAR(var, 1.0f, 1e-4f);
    }

    auto expect_throws = [](auto&& fn) {
        bool threw = false;
        try { fn(); } catch (const std::runtime_error&) { threw = true; }
        ASSERT(threw);
    };

    auto bad_g = std::make_shared<Tensor>(Tensor::ones({1, 3}));
    expect_throws([&]() { ops::layer_norm(x, bad_g, beta); });
    expect_throws([&]() { ops::layer_norm(x, gamma, bad_g); });
    auto x_nc = std::make_shared<Tensor>(x->transpose());
    expect_throws([&]() { ops::layer_norm(x_nc, gamma, beta); });
}

void test_layer_norm_backward_gradcheck_2d() {
    auto x = std::make_shared<Tensor>(
        std::vector<size_t>{2, 4},
        std::vector<float>{0.5f, -1.2f, 0.8f, 1.7f,
                           -0.4f, 2.1f, -0.9f, 0.3f});
    auto gamma = std::make_shared<Tensor>(
        std::vector<size_t>{1, 4},
        std::vector<float>{1.2f, -0.7f, 0.5f, 1.5f});
    auto beta = std::make_shared<Tensor>(
        std::vector<size_t>{1, 4},
        std::vector<float>{0.1f, -0.3f, 0.4f, -0.2f});
    std::vector<float> w = {0.4f, -1.1f, 0.7f, 0.3f,
                            -0.8f, 1.3f, -0.5f, 0.9f};

    auto loss_fn = [&]() -> float {
        Tensor y = ops::layer_norm(x, gamma, beta);
        float sum = 0.0f;
        for (size_t i = 0; i < w.size(); ++i)
            sum += y.raw_ptr()[i] * w[i];
        return sum;
    };

    Tensor y = ops::layer_norm(x, gamma, beta);
    for (size_t i = 0; i < w.size(); ++i)
        y.grad().raw_ptr()[i] = w[i];
    y.backward();

    grad_check(x, loss_fn);
    grad_check(gamma, loss_fn);
    grad_check(beta, loss_fn);
}

void test_layer_norm_backward_gradcheck_3d() {
    nn::LayerNorm ln(4);
    ASSERT(ln.parameters().size() == 2u);
    ASSERT(ln.parameters()[0] == ln.gamma);
    ASSERT(ln.parameters()[1] == ln.beta);

    ln.gamma->raw_ptr()[0] = 0.8f;
    ln.gamma->raw_ptr()[1] = -1.1f;
    ln.gamma->raw_ptr()[2] = 1.4f;
    ln.gamma->raw_ptr()[3] = 0.6f;

    auto x = std::make_shared<Tensor>(
        std::vector<size_t>{2, 3, 4},
        std::vector<float>{
             0.3f, -0.9f,  1.2f,  0.1f,
            -1.4f,  0.5f,  0.2f,  1.6f,
             0.7f,  1.1f, -0.6f, -0.2f,
            -0.5f,  0.8f, -1.3f,  0.9f,
             1.5f, -0.3f,  0.4f, -0.8f,
            -0.2f,  1.0f,  0.6f, -1.1f
        });
    std::vector<float> w = {
         0.5f, -0.9f,  0.4f,  1.1f,
        -0.7f,  1.2f, -0.3f,  0.6f,
         0.8f, -0.5f,  1.0f, -0.4f,
        -1.1f,  0.3f,  0.7f, -0.8f,
         0.6f,  1.3f, -0.6f,  0.2f,
        -0.4f,  0.9f, -1.2f,  0.5f
    };

    auto loss_fn = [&]() -> float {
        Tensor y = ln.forward(x);
        float sum = 0.0f;
        for (size_t i = 0; i < w.size(); ++i)
            sum += y.raw_ptr()[i] * w[i];
        return sum;
    };

    Tensor y = ln.forward(x);
    for (size_t i = 0; i < w.size(); ++i)
        y.grad().raw_ptr()[i] = w[i];
    y.backward();

    grad_check(x, loss_fn);
    grad_check(ln.gamma, loss_fn);
    grad_check(ln.beta, loss_fn);
}

// ── attention primitives: transpose_last2, reshape, 3-D softmax, causal_mask, heads
void test_transpose_last2_gradcheck() {
    auto x = std::make_shared<Tensor>(Tensor::randn({2, 3, 4}, 0.0f, 0.5f));
    std::vector<float> w(24);
    for (size_t i = 0; i < 24; ++i)
        w[i] = 0.1f * static_cast<float>((static_cast<int>(i) % 7) - 3) + 0.25f;

    auto loss_fn = [&]() -> float {
        Tensor y = ops::transpose_last2(x);
        float sum = 0.0f;
        for (size_t i = 0; i < 24; ++i)
            sum += y.raw_ptr()[i] * w[i];
        return sum;
    };

    Tensor y = ops::transpose_last2(x);
    ASSERT(y.shape_ == (std::vector<size_t>{2, 4, 3}));
    ASSERT(y.is_contiguous());
    for (size_t b = 0; b < 2; ++b)
        for (size_t i = 0; i < 3; ++i)
            for (size_t j = 0; j < 4; ++j)
                ASSERT_NEAR(y.at({b, j, i}), x->at({b, i, j}), 1e-6f);

    for (size_t i = 0; i < 24; ++i)
        y.grad().raw_ptr()[i] = w[i];
    y.backward();

    grad_check(x, loss_fn);
}

void test_reshape_gradcheck() {
    auto x = std::make_shared<Tensor>(Tensor::randn({2, 3, 2}, 0.0f, 0.5f));
    std::vector<float> w = {0.4f, -1.1f, 0.7f, 0.2f, -0.5f, 1.3f,
                            -0.8f, 0.6f, 1.2f, -0.3f, 0.9f, -1.0f};

    auto loss_fn = [&]() -> float {
        Tensor y = ops::reshape(x, {6, 2});
        float sum = 0.0f;
        for (size_t i = 0; i < 12; ++i)
            sum += y.raw_ptr()[i] * w[i];
        return sum;
    };

    Tensor y = ops::reshape(x, {6, 2});
    ASSERT(y.shape_ == (std::vector<size_t>{6, 2}));
    for (size_t i = 0; i < 12; ++i)
        y.grad().raw_ptr()[i] = w[i];
    y.backward();

    grad_check(x, loss_fn);
}

void test_softmax_3d_gradcheck() {
    auto x = std::make_shared<Tensor>(Tensor::randn({2, 3, 3}, 0.0f, 0.7f));
    std::vector<float> w = {
        1.0f, -0.5f, 0.3f,
        0.2f,  1.4f, -0.8f,
       -0.6f,  0.9f,  0.5f,
        0.7f, -1.2f,  0.4f,
       -0.3f,  0.6f,  1.1f,
        1.3f, -0.4f, -0.9f
    };

    auto loss_fn = [&]() -> float {
        Tensor y = ops::softmax(x);
        float sum = 0.0f;
        for (size_t i = 0; i < 18; ++i)
            sum += y.raw_ptr()[i] * w[i];
        return sum;
    };

    Tensor y = ops::softmax(x);
    ASSERT(y.shape_ == (std::vector<size_t>{2, 3, 3}));
    for (size_t i = 0; i < 18; ++i)
        y.grad().raw_ptr()[i] = w[i];
    y.backward();

    grad_check(x, loss_fn);
}

void test_causal_mask_gradcheck() {
    auto x = std::make_shared<Tensor>(Tensor::randn({2, 3, 3}, 0.0f, 0.5f));
    std::vector<float> w = {
        0.4f, -1.1f, 0.7f,
        0.9f,  0.3f, -0.6f,
       -0.8f,  1.2f,  0.5f,
       -0.5f,  0.8f, -1.3f,
        1.1f, -0.4f,  0.2f,
        0.6f,  0.9f, -0.7f
    };

    // Apply softmax after causal_mask so upper-triangle outputs are 0
    auto loss_fn = [&]() -> float {
        auto m = std::make_shared<Tensor>(ops::causal_mask(x));
        Tensor y = ops::softmax(m);
        float sum = 0.0f;
        for (size_t i = 0; i < 18; ++i)
            sum += y.raw_ptr()[i] * w[i];
        return sum;
    };

    auto m = std::make_shared<Tensor>(ops::causal_mask(x));
    Tensor y = ops::softmax(m);
    for (size_t b = 0; b < 2; ++b) {
        for (size_t i = 0; i < 3; ++i) {
            float row_sum = 0.0f;
            for (size_t j = 0; j < 3; ++j) {
                row_sum += y.at({b, i, j});
                if (j > i) ASSERT_NEAR(y.at({b, i, j}), 0.0f, 1e-6f);
            }
            ASSERT_NEAR(row_sum, 1.0f, 1e-5f);
        }
    }

    for (size_t i = 0; i < 18; ++i)
        y.grad().raw_ptr()[i] = w[i];
    y.backward();

    grad_check(x, loss_fn);
}

void test_split_merge_heads_perm_and_gradcheck() {
    // {B=2, T=3, D=4} with H=2, d_head=2
    auto x = std::make_shared<Tensor>(std::vector<size_t>{2, 3, 4});
    for (size_t i = 0; i < 24; ++i)
        x->raw_ptr()[i] = static_cast<float>(i) * 0.1f - 1.0f;

    auto split = std::make_shared<Tensor>(ops::split_heads(x, 2));
    ASSERT(split->shape_ == (std::vector<size_t>{4, 3, 2}));
    // Explicit permutation check: (b, t, h, d) == (b*H+h, t, d)
    for (size_t b = 0; b < 2; ++b)
        for (size_t t = 0; t < 3; ++t)
            for (size_t h = 0; h < 2; ++h)
                for (size_t d = 0; d < 2; ++d)
                    ASSERT_NEAR(split->at({b * 2 + h, t, d}),
                                x->at({b, t, h * 2 + d}), 1e-6f);

    // Confirm this is a true permutation, not a flat reshape:
    // (b=0, t=0, h=1, d=0) is x[0,0,2], which must sit at split[1,0,0] (index 6), not index 2.
    ASSERT_NEAR(split->at({1, 0, 0}), x->at({0, 0, 2}), 1e-6f);
    ASSERT(std::abs(split->at({0, 1, 0}) - x->at({0, 0, 2})) > 1e-4f);

    // Round-trip merge_heads recovers x identically
    Tensor merged = ops::merge_heads(split, 2, 2);
    ASSERT(merged.shape_ == (std::vector<size_t>{2, 3, 4}));
    for (size_t i = 0; i < 24; ++i)
        ASSERT_NEAR(merged.raw_ptr()[i], x->raw_ptr()[i], 1e-6f);

    // Weighted gradchecks on split_heads and merge_heads
    std::vector<float> w(24);
    for (size_t i = 0; i < 24; ++i)
        w[i] = 0.2f * static_cast<float>((static_cast<int>(i) * 3 % 9) - 4) + 0.15f;

    auto loss_split = [&]() -> float {
        Tensor y = ops::split_heads(x, 2);
        float s = 0.0f;
        for (size_t i = 0; i < 24; ++i) s += y.raw_ptr()[i] * w[i];
        return s;
    };
    x->zero_grad();
    Tensor ys = ops::split_heads(x, 2);
    for (size_t i = 0; i < 24; ++i) ys.grad().raw_ptr()[i] = w[i];
    ys.backward();
    grad_check(x, loss_split);

    auto loss_merge = [&]() -> float {
        Tensor y = ops::merge_heads(split, 2, 2);
        float s = 0.0f;
        for (size_t i = 0; i < 24; ++i) s += y.raw_ptr()[i] * w[i];
        return s;
    };
    split->zero_grad();
    Tensor ym = ops::merge_heads(split, 2, 2);
    for (size_t i = 0; i < 24; ++i) ym.grad().raw_ptr()[i] = w[i];
    ym.backward();
    grad_check(split, loss_merge);
}

// ── scaled dot-product attention ──────────────────────────────────────────────
void test_sdpa_backward_gradcheck() {
    auto Q = std::make_shared<Tensor>(Tensor::randn({2, 3, 4}, 0.0f, 0.5f));
    auto K = std::make_shared<Tensor>(Tensor::randn({2, 3, 4}, 0.0f, 0.5f));
    auto V = std::make_shared<Tensor>(Tensor::randn({2, 3, 3}, 0.0f, 0.5f));
    std::vector<float> w(18);
    for (size_t i = 0; i < 18; ++i)
        w[i] = 0.25f * static_cast<float>((static_cast<int>(i) * 5 % 7) - 3) + 0.1f;

    auto loss_fn = [&]() -> float {
        Tensor out = ops::scaled_dot_product_attention(Q, K, V, /*causal=*/false);
        float s = 0.0f;
        for (size_t i = 0; i < 18; ++i) s += out.raw_ptr()[i] * w[i];
        return s;
    };

    Tensor out = ops::scaled_dot_product_attention(Q, K, V, /*causal=*/false);
    ASSERT(out.shape_ == (std::vector<size_t>{2, 3, 3}));
    for (size_t i = 0; i < 18; ++i) out.grad().raw_ptr()[i] = w[i];
    out.backward();

    grad_check(Q, loss_fn);
    grad_check(K, loss_fn);
    grad_check(V, loss_fn);
}

void test_sdpa_causal_gradcheck_and_invariance() {
    auto Q = std::make_shared<Tensor>(Tensor::randn({2, 3, 4}, 0.0f, 0.5f));
    auto K = std::make_shared<Tensor>(Tensor::randn({2, 3, 4}, 0.0f, 0.5f));
    auto V = std::make_shared<Tensor>(Tensor::randn({2, 3, 3}, 0.0f, 0.5f));
    std::vector<float> w(18);
    for (size_t i = 0; i < 18; ++i)
        w[i] = 0.3f * static_cast<float>((static_cast<int>(i) * 3 % 7) - 3) - 0.1f;

    // Causal invariance: mutating future token t=2 must not affect t=0, 1
    Tensor out_before = ops::scaled_dot_product_attention(Q, K, V, /*causal=*/true);
    auto Q2 = std::make_shared<Tensor>(*Q); Q2->data_ = std::make_shared<std::vector<float>>(*Q->data_);
    auto K2 = std::make_shared<Tensor>(*K); K2->data_ = std::make_shared<std::vector<float>>(*K->data_);
    auto V2 = std::make_shared<Tensor>(*V); V2->data_ = std::make_shared<std::vector<float>>(*V->data_);
    for (size_t b = 0; b < 2; ++b) {
        for (size_t d = 0; d < 4; ++d) {
            Q2->at({b, 2, d}) += 3.0f;
            K2->at({b, 2, d}) -= 2.5f;
        }
        for (size_t d = 0; d < 3; ++d)
            V2->at({b, 2, d}) += 4.0f;
    }
    Tensor out_after = ops::scaled_dot_product_attention(Q2, K2, V2, /*causal=*/true);
    for (size_t b = 0; b < 2; ++b)
        for (size_t t = 0; t < 2; ++t)
            for (size_t d = 0; d < 3; ++d)
                ASSERT_NEAR(out_before.at({b, t, d}), out_after.at({b, t, d}), 1e-6f);

    // Weighted gradcheck for Q, K, V under causal masking
    auto loss_fn = [&]() -> float {
        Tensor out = ops::scaled_dot_product_attention(Q, K, V, /*causal=*/true);
        float s = 0.0f;
        for (size_t i = 0; i < 18; ++i) s += out.raw_ptr()[i] * w[i];
        return s;
    };

    Tensor out = ops::scaled_dot_product_attention(Q, K, V, /*causal=*/true);
    for (size_t i = 0; i < 18; ++i) out.grad().raw_ptr()[i] = w[i];
    out.backward();

    grad_check(Q, loss_fn);
    grad_check(K, loss_fn);
    grad_check(V, loss_fn);
}

// ── MultiHeadAttention: per-head equivalence, causal invariance, grad check ───
void test_mha_matches_per_head_forward() {
    const size_t B = 2, T = 3, D = 4, H = 2, hd = 2;
    auto x = std::make_shared<Tensor>(Tensor::randn({B, T, D}, 0.0f, 0.5f));

    for (bool causal : {false, true}) {
        nn::MultiHeadAttention mha(D, H, causal);
        ASSERT(mha.parameters().size() == 8u);

        Tensor out_mha = mha.forward(x);
        ASSERT(out_mha.shape_ == (std::vector<size_t>{B, T, D}));

        // Reference: project Q, K, V, compute each head h separately, concat, apply Wo
        auto x2d = std::make_shared<Tensor>(ops::reshape(x, {B * T, D}));
        Tensor Q = ops::reshape(std::make_shared<Tensor>(mha.Wq->forward(x2d)), {B, T, D});
        Tensor K = ops::reshape(std::make_shared<Tensor>(mha.Wk->forward(x2d)), {B, T, D});
        Tensor V = ops::reshape(std::make_shared<Tensor>(mha.Wv->forward(x2d)), {B, T, D});

        Tensor concat({B, T, D});
        for (size_t b = 0; b < B; ++b) {
            for (size_t h = 0; h < H; ++h) {
                auto q_h = std::make_shared<Tensor>(std::vector<size_t>{1, T, hd});
                auto k_h = std::make_shared<Tensor>(std::vector<size_t>{1, T, hd});
                auto v_h = std::make_shared<Tensor>(std::vector<size_t>{1, T, hd});
                for (size_t t = 0; t < T; ++t) {
                    for (size_t d = 0; d < hd; ++d) {
                        q_h->at({0, t, d}) = Q.at({b, t, h * hd + d});
                        k_h->at({0, t, d}) = K.at({b, t, h * hd + d});
                        v_h->at({0, t, d}) = V.at({b, t, h * hd + d});
                    }
                }
                Tensor o_h = ops::scaled_dot_product_attention(q_h, k_h, v_h, causal);
                for (size_t t = 0; t < T; ++t)
                    for (size_t d = 0; d < hd; ++d)
                        concat.at({b, t, h * hd + d}) = o_h.at({0, t, d});
            }
        }
        auto c2d = std::make_shared<Tensor>(ops::reshape(std::make_shared<Tensor>(concat), {B * T, D}));
        Tensor ref = ops::reshape(std::make_shared<Tensor>(mha.Wo->forward(c2d)), {B, T, D});

        for (size_t i = 0; i < B * T * D; ++i)
            ASSERT_NEAR(out_mha.raw_ptr()[i], ref.raw_ptr()[i], 1e-5f);
    }
}

void test_mha_causal_invariance() {
    nn::MultiHeadAttention mha(4, 2, /*causal=*/true);
    auto x1 = std::make_shared<Tensor>(Tensor::randn({2, 3, 4}, 0.0f, 0.5f));
    auto x2 = std::make_shared<Tensor>(*x1);
    x2->data_ = std::make_shared<std::vector<float>>(*x1->data_);
    for (size_t b = 0; b < 2; ++b)
        for (size_t d = 0; d < 4; ++d)
            x2->at({b, 2, d}) += 3.5f;

    Tensor y1 = mha.forward(x1);
    Tensor y2 = mha.forward(x2);
    for (size_t b = 0; b < 2; ++b)
        for (size_t t = 0; t < 2; ++t)
            for (size_t d = 0; d < 4; ++d)
                ASSERT_NEAR(y1.at({b, t, d}), y2.at({b, t, d}), 1e-5f);
}

void test_mha_backward_gradcheck() {
    nn::MultiHeadAttention mha(4, 2, /*causal=*/true);
    auto x = std::make_shared<Tensor>(Tensor::randn({2, 3, 4}, 0.0f, 0.5f));
    std::vector<float> w(24);
    for (size_t i = 0; i < 24; ++i)
        w[i] = 0.25f * static_cast<float>((static_cast<int>(i) * 5 % 9) - 4) + 0.1f;

    auto loss_fn = [&]() -> float {
        Tensor y = mha.forward(x);
        float s = 0.0f;
        for (size_t i = 0; i < 24; ++i) s += y.raw_ptr()[i] * w[i];
        return s;
    };

    Tensor y = mha.forward(x);
    for (size_t i = 0; i < 24; ++i) y.grad().raw_ptr()[i] = w[i];
    y.backward();

    grad_check(x, loss_fn);
    grad_check(mha.Wq->W, loss_fn);
    grad_check(mha.Wk->W, loss_fn);
    grad_check(mha.Wv->W, loss_fn);
    grad_check(mha.Wo->W, loss_fn);
}

// ── TransformerBlock & GPT tests ──────────────────────────────────────────────
void test_transformer_block_forward_and_gradcheck() {
    nn::TransformerBlock blk(/*d_model=*/4, /*n_heads=*/2, /*d_ff=*/8, /*causal=*/true);
    ASSERT(blk.parameters().size() == 16u);

    auto x = std::make_shared<Tensor>(Tensor::randn({2, 3, 4}, 0.0f, 0.5f));
    std::vector<float> w(24);
    for (size_t i = 0; i < 24; ++i)
        w[i] = 0.2f * static_cast<float>((static_cast<int>(i) * 5 % 9) - 4) + 0.1f;

    auto loss_fn = [&]() -> float {
        Tensor y = blk.forward(x);
        float s = 0.0f;
        for (size_t i = 0; i < 24; ++i) s += y.raw_ptr()[i] * w[i];
        return s;
    };

    Tensor y = blk.forward(x);
    ASSERT(y.shape_ == (std::vector<size_t>{2, 3, 4}));
    for (size_t i = 0; i < 24; ++i) y.grad().raw_ptr()[i] = w[i];
    y.backward();

    grad_check(x, loss_fn);
    grad_check(blk.ln1->gamma, loss_fn);
    grad_check(blk.attn->Wq->W, loss_fn);
    grad_check(blk.fc1->W, loss_fn);
    grad_check(blk.fc2->W, loss_fn);
}

void test_gpt_params_reach_optimizer() {
    nn::GPTConfig cfg;
    cfg.vocab_size = 12;
    cfg.block_size = 8;
    cfg.d_model    = 8;
    cfg.n_heads    = 2;
    cfg.n_layers   = 2;
    cfg.d_ff       = 16;

    nn::GPT model(cfg);
    auto params = model.parameters();
    ASSERT(params.size() == 2u + 16u * cfg.n_layers + 4u);

    std::unordered_set<Tensor*> seen;
    std::vector<std::vector<float>> before;
    before.reserve(params.size());
    for (const auto& p : params) {
        ASSERT(p != nullptr);
        ASSERT(p->requires_grad_);
        ASSERT(seen.insert(p.get()).second); // unique parameter pointers
        before.emplace_back(p->raw_ptr(), p->raw_ptr() + p->num_elements());
    }

    std::vector<int> ids     = {1, 4, 2, 1,  3, 0, 5, 2};
    std::vector<int> targets = {4, 2, 1, 7,  0, 5, 2, 9};
    auto logits = std::make_shared<Tensor>(model.forward(ids, 2, 4));
    ASSERT(logits->shape_ == (std::vector<size_t>{2, 4, cfg.vocab_size}));
    auto flat = std::make_shared<Tensor>(ops::reshape(logits, {8, cfg.vocab_size}));
    auto lp   = std::make_shared<Tensor>(ops::log_softmax(flat));
    float loss = ops::nll_loss(*lp, targets);
    ASSERT(std::isfinite(loss));

    lp->backward();
    for (size_t i = 0; i < params.size(); ++i) {
        ASSERT(params[i]->grad_ != nullptr);
        float norm_sq = 0.0f;
        for (size_t j = 0; j < params[i]->num_elements(); ++j) {
            float g = params[i]->grad_->raw_ptr()[j];
            norm_sq += g * g;
        }
        ASSERT(norm_sq > 0.0f);
    }

    optim::Adam opt(params, 1e-2f);
    opt.step();
    for (size_t i = 0; i < params.size(); ++i) {
        bool changed = false;
        for (size_t j = 0; j < params[i]->num_elements(); ++j) {
            if (params[i]->raw_ptr()[j] != before[i][j]) { changed = true; break; }
        }
        ASSERT(changed);
    }
}

void test_gpt_overfit_sanity() {
    nn::GPTConfig cfg;
    cfg.vocab_size = 16;
    cfg.block_size = 8;
    cfg.d_model    = 16;
    cfg.n_heads    = 2;
    cfg.n_layers   = 1;
    cfg.d_ff       = 32;

    nn::GPT model(cfg);
    optim::Adam opt(model.parameters(), 2e-2f);

    std::vector<int> ids     = {1, 2, 3, 4, 5, 6, 7, 8};
    std::vector<int> targets = {2, 3, 4, 5, 6, 7, 8, 9};

    float expected_init = std::log(static_cast<float>(cfg.vocab_size));
    float init_loss = 0.0f;
    float last_loss = 0.0f;
    for (int step = 0; step < 60; ++step) {
        auto logits = std::make_shared<Tensor>(model.forward(ids, 1, 8));
        auto flat   = std::make_shared<Tensor>(ops::reshape(logits, {8, cfg.vocab_size}));
        auto lp     = std::make_shared<Tensor>(ops::log_softmax(flat));
        last_loss   = ops::nll_loss(*lp, targets);
        if (step == 0) init_loss = last_loss;
        lp->backward();
        opt.step();
        opt.zero_grad();
    }
    ASSERT(std::abs(init_loss - expected_init) < 0.8f);
    ASSERT(last_loss < 0.2f);
}

// ── add_bias backward: manual check ───────────────────────────────────────────
// out = x + bias (broadcast)
// d_x    = d_out (same shape, pass-through)
// d_bias = sum of d_out over batch
void test_add_bias_backward_manual() {
    // x: {2,3}, bias: {1,3}
    auto x = std::make_shared<Tensor>(
        std::vector<size_t>{2, 3},
        std::vector<float>{1, 2, 3, 4, 5, 6});
    auto b = std::make_shared<Tensor>(
        std::vector<size_t>{1, 3},
        std::vector<float>{0.1f, 0.2f, 0.3f});

    Tensor out = ops::add_bias(x, b);
    out.backward();   // seeds d_out = ones

    // d_x should be all 1s (pass-through)
    ASSERT(x->grad_ != nullptr);
    for (size_t i = 0; i < 6; ++i)
        ASSERT_NEAR(x->grad_->raw_ptr()[i], 1.0f, 1e-5f);

    // d_bias should be [2, 2, 2] (sum of two rows of ones)
    ASSERT(b->grad_ != nullptr);
    ASSERT_NEAR(b->grad_->raw_ptr()[0], 2.0f, 1e-5f);
    ASSERT_NEAR(b->grad_->raw_ptr()[1], 2.0f, 1e-5f);
    ASSERT_NEAR(b->grad_->raw_ptr()[2], 2.0f, 1e-5f);
}

// ── matmul backward: manual check ─────────────────────────────────────────────
// C = A @ B,   A:{2,3}, B:{3,2}
// dA = dC @ B.T,  dB = A.T @ dC
// with dC = ones{2,2}:
//   dA = ones{2,2} @ B.T{2,3} → each row of dA = sum of rows of B.T = col-sums of B
//   dB = A.T{3,2} @ ones{2,2} → each col of dB = sum of cols of A.T = row-sums of A
void test_matmul_backward_manual() {
    auto a = std::make_shared<Tensor>(
        std::vector<size_t>{2, 3},
        std::vector<float>{1, 2, 3,
                           4, 5, 6});
    auto b = std::make_shared<Tensor>(
        std::vector<size_t>{3, 2},
        std::vector<float>{7,  8,
                           9,  10,
                           11, 12});

    Tensor c = ops::matmul(a, b);
    c.backward();   // dC = ones{2,2}

    // dA = ones{2,2} @ B.T
    // B.T = [[7,9,11],[8,10,12]]
    // dA row0 = row1 = [7+8, 9+10, 11+12] = [15, 19, 23]
    ASSERT(a->grad_ != nullptr);
    ASSERT_NEAR(a->grad_->raw_ptr()[0], 15.f, 1e-3f);
    ASSERT_NEAR(a->grad_->raw_ptr()[1], 19.f, 1e-3f);
    ASSERT_NEAR(a->grad_->raw_ptr()[2], 23.f, 1e-3f);
    ASSERT_NEAR(a->grad_->raw_ptr()[3], 15.f, 1e-3f);
    ASSERT_NEAR(a->grad_->raw_ptr()[4], 19.f, 1e-3f);
    ASSERT_NEAR(a->grad_->raw_ptr()[5], 23.f, 1e-3f);

    // dB = A.T @ ones{2,2}
    // A.T = [[1,4],[2,5],[3,6]]
    // dB col0 = col1 = [1+4, 2+5, 3+6] = [5, 7, 9]
    ASSERT(b->grad_ != nullptr);
    ASSERT_NEAR(b->grad_->raw_ptr()[0], 5.f, 1e-3f);
    ASSERT_NEAR(b->grad_->raw_ptr()[1], 5.f, 1e-3f);
    ASSERT_NEAR(b->grad_->raw_ptr()[2], 7.f, 1e-3f);
    ASSERT_NEAR(b->grad_->raw_ptr()[3], 7.f, 1e-3f);
    ASSERT_NEAR(b->grad_->raw_ptr()[4], 9.f, 1e-3f);
    ASSERT_NEAR(b->grad_->raw_ptr()[5], 9.f, 1e-3f);
}

// ── matmul backward: grad check ───────────────────────────────────────────────
void test_matmul_backward_gradcheck() {
    auto a = std::make_shared<Tensor>(Tensor::randn({3, 4}));
    auto b = std::make_shared<Tensor>(Tensor::randn({4, 2}));

    // loss = sum(a @ b)
    auto loss_fn_a = [&]() -> float {
        return a->matmul(*b).sum_all();
    };
    auto loss_fn_b = [&]() -> float {
        return a->matmul(*b).sum_all();
    };

    Tensor c = ops::matmul(a, b);
    c.backward();

    grad_check(a, loss_fn_a);
    grad_check(b, loss_fn_b);
}

// ── batched 3-D matmul backward: manual check ─────────────────────────────────
void test_batched_matmul_backward_manual() {
    auto a = std::make_shared<Tensor>(
        std::vector<size_t>{2, 2, 3},
        std::vector<float>{1, 2, 3,
                           4, 5, 6,
                           2, 0, 1,
                           -1, 3, 2});
    auto b = std::make_shared<Tensor>(
        std::vector<size_t>{2, 3, 2},
        std::vector<float>{7, 8,
                           9, 10,
                           11, 12,
                           1, -2,
                           0, 4,
                           3, 5});
    float w[8] = {1.0f, -0.5f, 0.25f, 2.0f,
                  -1.0f, 0.75f, 1.5f, -0.25f};

    Tensor c = ops::matmul(a, b);
    ASSERT(c.shape_ == (std::vector<size_t>{2, 2, 2}));
    for (size_t i = 0; i < 8; ++i)
        c.grad().raw_ptr()[i] = w[i];
    c.backward();

    ASSERT(a->grad_ != nullptr);
    ASSERT(b->grad_ != nullptr);
    ASSERT(a->grad_->shape_ == (std::vector<size_t>{2, 2, 3}));
    ASSERT(b->grad_->shape_ == (std::vector<size_t>{2, 3, 2}));

    // Compare each batch slice against independent 2-D backward
    for (size_t batch = 0; batch < 2; ++batch) {
        std::vector<float> sa(a->raw_ptr() + batch*6, a->raw_ptr() + (batch+1)*6);
        std::vector<float> sb(b->raw_ptr() + batch*6, b->raw_ptr() + (batch+1)*6);
        std::vector<float> sw(w + batch*4, w + (batch+1)*4);
        Tensor A_s({2, 3}, sa);
        Tensor B_s({3, 2}, sb);
        Tensor dC_s({2, 2}, sw);
        Tensor dA_ref = dC_s.matmul_A_BT(B_s);
        Tensor dB_ref = A_s.matmul_AT_B(dC_s);
        for (size_t i = 0; i < 6; ++i) {
            ASSERT_NEAR(a->grad_->raw_ptr()[batch*6 + i], dA_ref.raw_ptr()[i], 1e-4f);
            ASSERT_NEAR(b->grad_->raw_ptr()[batch*6 + i], dB_ref.raw_ptr()[i], 1e-4f);
        }
    }
}

// ── batched 3-D matmul backward: grad check ───────────────────────────────────
void test_batched_matmul_backward_gradcheck() {
    auto a = std::make_shared<Tensor>(Tensor::randn({2, 3, 4}));
    auto b = std::make_shared<Tensor>(Tensor::randn({2, 4, 2}));
    std::vector<float> w = {0.3f, -1.1f, 0.7f, 0.2f, -0.5f, 1.4f,
                            -0.8f, 0.6f, 1.2f, -0.4f, 0.9f, -1.3f};

    // loss = sum(w * (a @ b)) — non-uniform weights across both batches
    auto loss_fn = [&]() -> float {
        Tensor c = a->matmul(*b);
        float sum = 0.0f;
        for (size_t i = 0; i < w.size(); ++i)
            sum += c.raw_ptr()[i] * w[i];
        return sum;
    };

    // run backward once to get analytic grads
    Tensor c = ops::matmul(a, b);
    for (size_t i = 0; i < w.size(); ++i)
        c.grad().raw_ptr()[i] = w[i];
    c.backward();

    grad_check(a, loss_fn);
    grad_check(b, loss_fn);
}

// ── Linear backward: grad check on W and b ────────────────────────────────────
// This is the real integration test — backward through add_bias(matmul(x,W), b)
void test_linear_backward_gradcheck() {
    nn::Linear fc(4, 3);
    auto x = std::make_shared<Tensor>(Tensor::randn({2, 4}));

    // loss = sum(fc(x))
    auto loss_fn_W = [&]() -> float {
        Tensor out = fc.forward(x);
        return out.sum_all();
    };
    auto loss_fn_b = [&]() -> float {
        Tensor out = fc.forward(x);
        return out.sum_all();
    };

    // run one forward+backward to get analytic grads
    Tensor out = fc.forward(x);
    out.backward();

    grad_check(fc.W, loss_fn_W);
    grad_check(fc.b, loss_fn_b);
}

// ── backward() on a leaf doesn't crash ────────────────────────────────────────
void test_backward_on_leaf() {
    auto x = std::make_shared<Tensor>(Tensor::ones({2, 2}));
    // no backward_fn_, no inputs_ — should be a no-op, not a crash
    x->backward();
    // grad should be seeded to ones
    ASSERT(x->grad_ != nullptr);
    for (size_t i = 0; i < 4; ++i)
        ASSERT_NEAR(x->grad_->raw_ptr()[i], 1.0f, 1e-5f);
}

// ── add backward: grad check ──────────────────────────────────────────────────
void test_add_backward_gradcheck() {
    auto a = std::make_shared<Tensor>(
        std::vector<size_t>{1, 3},
        std::vector<float>{0.5f, -0.3f, 1.2f});
    auto b = std::make_shared<Tensor>(
        std::vector<size_t>{1, 3},
        std::vector<float>{-0.7f, 0.2f, 0.9f});
    float w[3] = {0.3f, -1.1f, 0.7f};

    // loss = sum(w * (a + b)) — non-unit upstream grad checks pass-through
    auto loss_fn = [&]() -> float {
        Tensor y = ops::add(a, b);
        float s = 0.0f;
        for (size_t i = 0; i < 3; ++i)
            s += y.raw_ptr()[i] * w[i];
        return s;
    };

    // run backward once to get analytic grads
    Tensor y = ops::add(a, b);
    for (size_t i = 0; i < 3; ++i)
        y.grad().raw_ptr()[i] = w[i];
    y.backward();

    grad_check(a, loss_fn);
    grad_check(b, loss_fn);
}

// ── sub backward: grad check ──────────────────────────────────────────────────
void test_sub_backward_gradcheck() {
    auto a = std::make_shared<Tensor>(
        std::vector<size_t>{1, 3},
        std::vector<float>{0.5f, -0.3f, 1.2f});
    auto b = std::make_shared<Tensor>(
        std::vector<size_t>{1, 3},
        std::vector<float>{-0.7f, 0.2f, 0.9f});
    float w[3] = {0.4f, -1.2f, 0.8f};

    // loss = sum(w * (a - b)) — non-unit upstream grad checks pass-through and negation
    auto loss_fn = [&]() -> float {
        Tensor y = ops::sub(a, b);
        float s = 0.0f;
        for (size_t i = 0; i < 3; ++i)
            s += y.raw_ptr()[i] * w[i];
        return s;
    };

    // run backward once to get analytic grads
    Tensor y = ops::sub(a, b);
    for (size_t i = 0; i < 3; ++i)
        y.grad().raw_ptr()[i] = w[i];
    y.backward();

    grad_check(a, loss_fn);
    grad_check(b, loss_fn);
}

// ── mul_scalar backward: grad check ───────────────────────────────────────────
void test_mul_scalar_backward_gradcheck() {
    auto x = std::make_shared<Tensor>(
        std::vector<size_t>{1, 4},
        std::vector<float>{-1.5f, 0.3f, 2.0f, -0.7f});
    float s = -2.5f;
    float w[4] = {0.3f, -1.1f, 0.7f, 1.4f};

    // loss = sum(w * (s * x)) — non-unit upstream grad checks scaling
    auto loss_fn = [&]() -> float {
        Tensor y = ops::mul_scalar(x, s);
        float sum = 0.0f;
        for (size_t i = 0; i < 4; ++i)
            sum += y.raw_ptr()[i] * w[i];
        return sum;
    };

    // run backward once to get analytic grads
    Tensor y = ops::mul_scalar(x, s);
    for (size_t i = 0; i < 4; ++i)
        y.grad().raw_ptr()[i] = w[i];
    y.backward();

    grad_check(x, loss_fn);
}

// ── sigmoid backward: grad check ──────────────────────────────────────────────
void test_sigmoid_backward_gradcheck() {
    auto x = std::make_shared<Tensor>(
        std::vector<size_t>{1, 4},
        std::vector<float>{-1.5f, 0.2f, 1.3f, -0.4f});
    float w[4] = {0.5f, -1.3f, 0.9f, 1.2f};

    // loss = sum(w * sigmoid(x)) — non-unit upstream grad checks chain rule
    auto loss_fn = [&]() -> float {
        Tensor y = ops::sigmoid(x);
        float sum = 0.0f;
        for (size_t i = 0; i < 4; ++i)
            sum += y.raw_ptr()[i] * w[i];
        return sum;
    };

    // run backward once to get analytic grads
    Tensor y = ops::sigmoid(x);
    for (size_t i = 0; i < 4; ++i)
        y.grad().raw_ptr()[i] = w[i];
    y.backward();

    grad_check(x, loss_fn);
}

// ── tanh_act backward: grad check ─────────────────────────────────────────────
void test_tanh_act_backward_gradcheck() {
    auto x = std::make_shared<Tensor>(
        std::vector<size_t>{1, 4},
        std::vector<float>{-1.2f, 0.3f, 0.9f, -0.5f});
    float w[4] = {0.6f, -1.4f, 0.8f, 1.1f};

    // loss = sum(w * tanh(x)) — non-unit upstream grad checks chain rule
    auto loss_fn = [&]() -> float {
        Tensor y = ops::tanh_act(x);
        float sum = 0.0f;
        for (size_t i = 0; i < 4; ++i)
            sum += y.raw_ptr()[i] * w[i];
        return sum;
    };

    // run backward once to get analytic grads
    Tensor y = ops::tanh_act(x);
    for (size_t i = 0; i < 4; ++i)
        y.grad().raw_ptr()[i] = w[i];
    y.backward();

    grad_check(x, loss_fn);
}

// ── softmax backward: grad check ──────────────────────────────────────────────
void test_softmax_backward_gradcheck() {
    auto x = std::make_shared<Tensor>(
        std::vector<size_t>{2, 3},
        std::vector<float>{0.5f, -0.3f, 1.2f,
                           -1.0f, 0.8f, 0.2f});
    float w[6] = {1.0f, 2.0f, 0.0f,
                  -0.7f, 1.3f, 0.4f};

    // loss = sum(w * softmax(x)) — non-uniform weights avoid trivial zero grad
    auto loss_fn = [&]() -> float {
        Tensor y = ops::softmax(x);
        float sum = 0.0f;
        for (size_t i = 0; i < 6; ++i)
            sum += y.raw_ptr()[i] * w[i];
        return sum;
    };

    // run backward once to get analytic grads
    Tensor y = ops::softmax(x);
    for (size_t i = 0; i < 6; ++i)
        y.grad().raw_ptr()[i] = w[i];
    y.backward();

    grad_check(x, loss_fn);
}

// ─────────────────────────────────────────────────────────────────────────────
int main() {
    std::cout << "══════════════════════════════════════════\n";
    std::cout << "  StakML — Backward / Autograd Tests\n";
    std::cout << "══════════════════════════════════════════\n";

    std::cout << "\n── relu ──────────────────────────────────\n";
    RUN_TEST(test_relu_backward_manual);
    RUN_TEST(test_relu_backward_gradcheck);

    std::cout << "\n── add ───────────────────────────────────\n";
    RUN_TEST(test_add_backward_gradcheck);

    std::cout << "\n── sub ───────────────────────────────────\n";
    RUN_TEST(test_sub_backward_gradcheck);

    std::cout << "\n── mul_scalar ────────────────────────────\n";
    RUN_TEST(test_mul_scalar_backward_gradcheck);

    std::cout << "\n── sigmoid ───────────────────────────────\n";
    RUN_TEST(test_sigmoid_backward_gradcheck);

    std::cout << "\n── tanh_act ──────────────────────────────\n";
    RUN_TEST(test_tanh_act_backward_gradcheck);

    std::cout << "\n── softmax ───────────────────────────────\n";
    RUN_TEST(test_softmax_backward_gradcheck);

    std::cout << "\n── embedding ─────────────────────────────\n";
    RUN_TEST(test_embedding_forward_and_errors);
    RUN_TEST(test_embedding_backward_repeated_ids_manual);
    RUN_TEST(test_embedding_backward_gradcheck);
    RUN_TEST(test_embedding_layer_integration);

    std::cout << "\n── gelu ──────────────────────────────────\n";
    RUN_TEST(test_gelu_backward_manual);
    RUN_TEST(test_gelu_backward_gradcheck);

    std::cout << "\n── layer_norm ────────────────────────────\n";
    RUN_TEST(test_layer_norm_forward_and_errors);
    RUN_TEST(test_layer_norm_backward_gradcheck_2d);
    RUN_TEST(test_layer_norm_backward_gradcheck_3d);

    std::cout << "\n── attention primitives ──────────────────\n";
    RUN_TEST(test_transpose_last2_gradcheck);
    RUN_TEST(test_reshape_gradcheck);
    RUN_TEST(test_softmax_3d_gradcheck);
    RUN_TEST(test_causal_mask_gradcheck);
    RUN_TEST(test_split_merge_heads_perm_and_gradcheck);

    std::cout << "\n── scaled dot-product attention ──────────\n";
    RUN_TEST(test_sdpa_backward_gradcheck);
    RUN_TEST(test_sdpa_causal_gradcheck_and_invariance);

    std::cout << "\n── MultiHeadAttention ────────────────────\n";
    RUN_TEST(test_mha_matches_per_head_forward);
    RUN_TEST(test_mha_causal_invariance);
    RUN_TEST(test_mha_backward_gradcheck);

    std::cout << "\n── TransformerBlock & GPT ────────────────\n";
    RUN_TEST(test_transformer_block_forward_and_gradcheck);
    RUN_TEST(test_gpt_params_reach_optimizer);
    RUN_TEST(test_gpt_overfit_sanity);

    std::cout << "\n── add_bias ──────────────────────────────\n";
    RUN_TEST(test_add_bias_backward_manual);

    std::cout << "\n── matmul ────────────────────────────────\n";
    RUN_TEST(test_matmul_backward_manual);
    RUN_TEST(test_matmul_backward_gradcheck);
    RUN_TEST(test_batched_matmul_backward_manual);
    RUN_TEST(test_batched_matmul_backward_gradcheck);

    std::cout << "\n── Linear (integration) ──────────────────\n";
    RUN_TEST(test_linear_backward_gradcheck);

    std::cout << "\n── edge cases ────────────────────────────\n";
    RUN_TEST(test_backward_on_leaf);

    std::cout << "\n══════════════════════════════════════════\n";
    std::cout << "  " << pass_count << " / " << (pass_count + fail_count) << " passed\n";
    std::cout << "══════════════════════════════════════════\n";
    return fail_count > 0 ? 1 : 0;
}