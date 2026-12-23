#include "stakml/tensor.hpp"
#include <iostream>
#include <cassert>
#include <cmath>

using namespace stakml;

// ─────────────────────────────────────────────────────────────────────────────
// Tiny test framework
// ─────────────────────────────────────────────────────────────────────────────
static int tests_run = 0, tests_passed = 0;

#define TEST(name) \
    void name(); \
    struct _Reg_##name { _Reg_##name() { \
        ++tests_run; \
        try { name(); ++tests_passed; std::cout << "  [PASS] " #name "\n"; } \
        catch (std::exception& e) { std::cout << "  [FAIL] " #name " — " << e.what() << "\n"; } \
    }} _reg_##name; \
    void name()

#define EXPECT_EQ(a, b) \
    if (!((a) == (b))) throw std::runtime_error(std::string("Expected equal: ") \
        + std::to_string(a) + " != " + std::to_string(b))

#define EXPECT_NEAR(a, b, eps) \
    if (std::abs((float)(a) - (float)(b)) > (eps)) \
        throw std::runtime_error(std::string("Expected near: ") \
            + std::to_string(a) + " vs " + std::to_string(b))

#define EXPECT_THROW(expr) \
    { bool threw = false; try { expr; } catch (...) { threw = true; } \
      if (!threw) throw std::runtime_error("Expected exception but none thrown"); }

// ─────────────────────────────────────────────────────────────────────────────
// Tests
// ─────────────────────────────────────────────────────────────────────────────

TEST(test_construction_zeros) {
    Tensor t({2, 3});
    EXPECT_EQ(t.ndim(), 2u);
    EXPECT_EQ(t.size(0), 2u);
    EXPECT_EQ(t.size(1), 3u);
    EXPECT_EQ(t.num_elements(), 6u);
    // all zeros
    for (size_t i = 0; i < 2; ++i)
        for (size_t j = 0; j < 3; ++j)
            EXPECT_NEAR(t.at({i,j}), 0.0f, 1e-6f);
}

TEST(test_construction_from_data) {
    Tensor t({2, 2}, {1.f, 2.f, 3.f, 4.f});
    EXPECT_NEAR(t.at({0,0}), 1.f, 1e-6f);
    EXPECT_NEAR(t.at({0,1}), 2.f, 1e-6f);
    EXPECT_NEAR(t.at({1,0}), 3.f, 1e-6f);
    EXPECT_NEAR(t.at({1,1}), 4.f, 1e-6f);
}

TEST(test_strides_row_major) {
    // shape {2,3,4} → strides must be {12, 4, 1}
    Tensor t({2, 3, 4});
    EXPECT_EQ(t.strides_[0], 12u);
    EXPECT_EQ(t.strides_[1],  4u);
    EXPECT_EQ(t.strides_[2],  1u);
}

TEST(test_reshape_zero_copy) {
    Tensor t({2, 3}, {1,2,3,4,5,6});
    Tensor r = t.reshape({3, 2});
    // Same underlying data pointer (shared buffer — zero copy)
    if (t.data_.get() != r.data_.get())
        throw std::runtime_error("reshape should share data buffer (zero copy)");
    EXPECT_EQ(r.size(0), 3u);
    EXPECT_EQ(r.size(1), 2u);
    EXPECT_NEAR(r.at({0,0}), 1.f, 1e-6f);
    EXPECT_NEAR(r.at({1,1}), 4.f, 1e-6f);
}

TEST(test_reshape_bad_size) {
    Tensor t({2, 3});
    EXPECT_THROW(t.reshape({4, 2}));
}

TEST(test_transpose) {
    // [[1,2,3],[4,5,6]]  →  [[1,4],[2,5],[3,6]]
    Tensor t({2, 3}, {1,2,3,4,5,6});
    Tensor tr = t.transpose();
    EXPECT_EQ(tr.size(0), 3u);
    EXPECT_EQ(tr.size(1), 2u);
    EXPECT_NEAR(tr.at({0,0}), 1.f, 1e-6f);
    EXPECT_NEAR(tr.at({0,1}), 4.f, 1e-6f);
    EXPECT_NEAR(tr.at({1,0}), 2.f, 1e-6f);
    EXPECT_NEAR(tr.at({2,1}), 6.f, 1e-6f);
    // transposed is NOT contiguous
    EXPECT_EQ(tr.is_contiguous(), false);
    // contiguous() copy should be
    Tensor tc = tr.contiguous();
    EXPECT_EQ(tc.is_contiguous(), true);
}

TEST(test_add) {
    Tensor a({2,2}, {1,2,3,4});
    Tensor b({2,2}, {10,20,30,40});
    Tensor c = a + b;
    EXPECT_NEAR(c.at({0,0}), 11.f, 1e-6f);
    EXPECT_NEAR(c.at({1,1}), 44.f, 1e-6f);
}

TEST(test_scalar_mul) {
    Tensor a({1,3}, {1,2,3});
    Tensor b = a * 3.0f;
    EXPECT_NEAR(b.at({0,1}), 6.f, 1e-6f);
    Tensor c = 2.0f * a;
    EXPECT_NEAR(c.at({0,2}), 6.f, 1e-6f);
}

TEST(test_matmul) {
    // (2×3) @ (3×2) → (2×2)
    // [[1,2,3],[4,5,6]] @ [[7,8],[9,10],[11,12]]
    // row0: 1*7+2*9+3*11=58,  1*8+2*10+3*12=64
    // row1: 4*7+5*9+6*11=139, 4*8+5*10+6*12=154
    Tensor a({2,3}, {1,2,3,4,5,6});
    Tensor b({3,2}, {7,8,9,10,11,12});
    Tensor c = a.matmul(b);
    EXPECT_EQ(c.size(0), 2u);
    EXPECT_EQ(c.size(1), 2u);
    EXPECT_NEAR(c.at({0,0}),  58.f, 1e-4f);
    EXPECT_NEAR(c.at({0,1}),  64.f, 1e-4f);
    EXPECT_NEAR(c.at({1,0}), 139.f, 1e-4f);
    EXPECT_NEAR(c.at({1,1}), 154.f, 1e-4f);
}

TEST(test_matmul_shape_mismatch) {
    Tensor a({2,3}), b({4,2});
    EXPECT_THROW(a.matmul(b));
}

TEST(test_matmul_batched_3d) {
    // Small batch (B=2, typically < omp_get_max_threads(): parallelizes inside each matmul)
    std::vector<float> a0 = {1,2,3, 4,5,6};
    std::vector<float> a1 = {2,0,1, -1,3,2};
    std::vector<float> b0 = {7,8, 9,10, 11,12};
    std::vector<float> b1 = {1,-2, 0,4, 3,5};

    Tensor A({2,2,3}, {1,2,3, 4,5,6,
                       2,0,1, -1,3,2});
    Tensor B({2,3,2}, {7,8, 9,10, 11,12,
                       1,-2, 0,4, 3,5});

    Tensor C = A.matmul(B);
    EXPECT_EQ(C.size(0), 2u);
    EXPECT_EQ(C.size(1), 2u);
    EXPECT_EQ(C.size(2), 2u);

    Tensor c0_ref = Tensor({2,3}, a0).matmul(Tensor({3,2}, b0));
    Tensor c1_ref = Tensor({2,3}, a1).matmul(Tensor({3,2}, b1));
    for (size_t i = 0; i < 2; ++i)
        for (size_t j = 0; j < 2; ++j) {
            EXPECT_NEAR(C.at({0,i,j}), c0_ref.at({i,j}), 1e-4f);
            EXPECT_NEAR(C.at({1,i,j}), c1_ref.at({i,j}), 1e-4f);
        }

    // Also verify 3-D transposed helpers against per-slice 2-D calls
    Tensor B_bt({2,2,3}, {1,2,3, 4,5,6,
                          -1,0,2, 3,1,-2});
    Tensor abt = A.matmul_A_BT(B_bt);
    EXPECT_EQ(abt.size(0), 2u);
    EXPECT_EQ(abt.size(1), 2u);
    EXPECT_EQ(abt.size(2), 2u);
    Tensor abt0 = Tensor({2,3}, a0).matmul_A_BT(Tensor({2,3}, {1,2,3, 4,5,6}));
    Tensor abt1 = Tensor({2,3}, a1).matmul_A_BT(Tensor({2,3}, {-1,0,2, 3,1,-2}));
    for (size_t i = 0; i < 2; ++i)
        for (size_t j = 0; j < 2; ++j) {
            EXPECT_NEAR(abt.at({0,i,j}), abt0.at({i,j}), 1e-4f);
            EXPECT_NEAR(abt.at({1,i,j}), abt1.at({i,j}), 1e-4f);
        }

    Tensor B_at({2,2,2}, {1,2, 3,4,
                          5,-1, 0,2});
    Tensor atb = A.matmul_AT_B(B_at);
    EXPECT_EQ(atb.size(0), 2u);
    EXPECT_EQ(atb.size(1), 3u);
    EXPECT_EQ(atb.size(2), 2u);
    Tensor atb0 = Tensor({2,3}, a0).matmul_AT_B(Tensor({2,2}, {1,2, 3,4}));
    Tensor atb1 = Tensor({2,3}, a1).matmul_AT_B(Tensor({2,2}, {5,-1, 0,2}));
    for (size_t k = 0; k < 3; ++k)
        for (size_t j = 0; j < 2; ++j) {
            EXPECT_NEAR(atb.at({0,k,j}), atb0.at({k,j}), 1e-4f);
            EXPECT_NEAR(atb.at({1,k,j}), atb1.at({k,j}), 1e-4f);
        }

    // Large batch (B >= omp_get_max_threads(): parallelizes across batches)
    size_t big_B = static_cast<size_t>(omp_get_max_threads()) + 1;
    Tensor Abig({big_B, 2, 3});
    Tensor Bbig({big_B, 3, 2});
    for (size_t b = 0; b < big_B; ++b) {
        for (size_t i = 0; i < 6; ++i) {
            Abig.raw_ptr()[b*6 + i] = static_cast<float>(b + 1) * 0.5f + static_cast<float>(i);
            Bbig.raw_ptr()[b*6 + i] = static_cast<float>(b + 1) * -0.25f + static_cast<float>(i) * 0.5f;
        }
    }
    Tensor Cbig = Abig.matmul(Bbig);
    EXPECT_EQ(Cbig.size(0), big_B);
    EXPECT_EQ(Cbig.size(1), 2u);
    EXPECT_EQ(Cbig.size(2), 2u);
    for (size_t b = 0; b < big_B; ++b) {
        std::vector<float> sa(Abig.raw_ptr() + b*6, Abig.raw_ptr() + (b+1)*6);
        std::vector<float> sb(Bbig.raw_ptr() + b*6, Bbig.raw_ptr() + (b+1)*6);
        Tensor ref = Tensor({2,3}, sa).matmul(Tensor({3,2}, sb));
        for (size_t i = 0; i < 2; ++i)
            for (size_t j = 0; j < 2; ++j)
                EXPECT_NEAR(Cbig.at({b,i,j}), ref.at({i,j}), 1e-4f);
    }
}

TEST(test_matmul_batched_errors) {
    // Batch mismatch
    EXPECT_THROW(Tensor({2,2,3}).matmul(Tensor({3,3,2})));
    EXPECT_THROW(Tensor({2,2,3}).matmul_A_BT(Tensor({3,2,3})));
    EXPECT_THROW(Tensor({2,2,3}).matmul_AT_B(Tensor({3,2,2})));

    // Inner / outer dimension mismatch
    EXPECT_THROW(Tensor({2,2,3}).matmul(Tensor({2,4,2})));
    EXPECT_THROW(Tensor({2,2,3}).matmul_A_BT(Tensor({2,2,4})));
    EXPECT_THROW(Tensor({2,2,3}).matmul_AT_B(Tensor({2,4,2})));

    // Mixed ranks
    EXPECT_THROW(Tensor({2,3}).matmul(Tensor({2,3,2})));
    EXPECT_THROW(Tensor({2,2,3}).matmul(Tensor({3,2})));
    EXPECT_THROW(Tensor({2,3}).matmul_A_BT(Tensor({2,2,3})));
    EXPECT_THROW(Tensor({2,2,3}).matmul_AT_B(Tensor({2,2})));

    // Non-contiguous 3-D inputs must throw
    Tensor nc({2,3,2});
    std::swap(nc.shape_[1], nc.shape_[2]);
    std::swap(nc.strides_[1], nc.strides_[2]); // shape {2,2,3}, strides {6,1,2}
    EXPECT_THROW(nc.matmul(Tensor({2,3,2})));
    EXPECT_THROW(Tensor({2,2,2}).matmul(nc));
    EXPECT_THROW(nc.matmul_A_BT(Tensor({2,2,3})));
    EXPECT_THROW(Tensor({2,2,3}).matmul_A_BT(nc));
    EXPECT_THROW(nc.matmul_AT_B(Tensor({2,2,2})));
    EXPECT_THROW(Tensor({2,2,2}).matmul_AT_B(nc));
}

TEST(test_relu) {
    Tensor t({1,5}, {-2, -0.5f, 0, 1, 3});
    Tensor r = t.relu();
    EXPECT_NEAR(r.at({0,0}), 0.f, 1e-6f);
    EXPECT_NEAR(r.at({0,1}), 0.f, 1e-6f);
    EXPECT_NEAR(r.at({0,2}), 0.f, 1e-6f);
    EXPECT_NEAR(r.at({0,3}), 1.f, 1e-6f);
    EXPECT_NEAR(r.at({0,4}), 3.f, 1e-6f);
}

TEST(test_sigmoid) {
    Tensor t({1,3}, {0.f, 100.f, -100.f});
    Tensor s = t.sigmoid();
    EXPECT_NEAR(s.at({0,0}), 0.5f, 1e-5f);
    EXPECT_NEAR(s.at({0,1}), 1.0f, 1e-4f);
    EXPECT_NEAR(s.at({0,2}), 0.0f, 1e-4f);
}

TEST(test_softmax) {
    Tensor t({1,3}, {1.f, 2.f, 3.f});
    Tensor s = t.softmax();
    // probabilities must sum to 1
    float total = s.at({0,0}) + s.at({0,1}) + s.at({0,2});
    EXPECT_NEAR(total, 1.0f, 1e-5f);
    // largest input → largest prob
    assert(s.at({0,2}) > s.at({0,1}) && s.at({0,1}) > s.at({0,0}));
}

TEST(test_sum_all) {
    Tensor t({2,3}, {1,2,3,4,5,6});
    EXPECT_NEAR(t.sum_all(), 21.f, 1e-5f);
}

TEST(test_sum_axis) {
    // [[1,2,3],[4,5,6]] sum axis=0 → [5,7,9]
    Tensor t({2,3}, {1,2,3,4,5,6});
    Tensor s = t.sum(0);
    EXPECT_EQ(s.num_elements(), 3u);
    EXPECT_NEAR(s.at({0}), 5.f, 1e-5f);
    EXPECT_NEAR(s.at({1}), 7.f, 1e-5f);
    EXPECT_NEAR(s.at({2}), 9.f, 1e-5f);
}

TEST(test_xavier_shape) {
    Tensor w = Tensor::xavier({64, 32});
    EXPECT_EQ(w.size(0), 64u);
    EXPECT_EQ(w.size(1), 32u);
    // mean should be near 0 for large tensor
    EXPECT_NEAR(w.mean_all(), 0.0f, 0.1f);
}

TEST(test_shared_memory_reshape) {
    // Modifying reshaped tensor must modify original (shared buffer)
    Tensor a({2,3}, {1,2,3,4,5,6});
    Tensor b = a.reshape({6});
    b.raw_ptr()[0] = 99.f;
    EXPECT_NEAR(a.at({0,0}), 99.f, 1e-6f); // shared!
}

// ─────────────────────────────────────────────────────────────────────────────
// Main
// ─────────────────────────────────────────────────────────────────────────────
int main() {
    std::cout << "\n══════════════════════════════════\n";
    std::cout << "  StakML — Tensor Tests\n";
    std::cout << "══════════════════════════════════\n\n";

    // Visual demo
    std::cout << "── Demo ──────────────────────────\n";
    Tensor w = Tensor::xavier({3, 3});
    w.print("xavier(3×3)");

    Tensor a({2,3}, {1,2,3,4,5,6});
    Tensor b({3,2}, {7,8,9,10,11,12});
    a.matmul(b).print("matmul result");

    a.relu().print("relu of a");

    std::cout << "\n── Tests ─────────────────────────\n";
    // (tests self-register and run via static constructors above)

    std::cout << "\n══════════════════════════════════\n";
    std::cout << "  " << tests_passed << " / " << tests_run << " passed\n";
    std::cout << "══════════════════════════════════\n\n";
    return (tests_passed == tests_run) ? 0 : 1;
}
