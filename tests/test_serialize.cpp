#include "stakml/tensor.hpp"
#include "stakml/ops.hpp"
#include "stakml/nn.hpp"
#include "stakml/loss.hpp"
#include "stakml/optim.hpp"
#include "stakml/serialize.hpp"
#include <cmath>
#include <iostream>
#include <string>
#include <cstdio>

using namespace stakml;

static int pass_count = 0;
static int fail_count = 0;

#define RUN_TEST(fn) do {                           \
    try {                                           \
        fn();                                       \
        std::cout << "  [PASS] " #fn "\n";          \
        ++pass_count;                               \
    } catch (std::exception& e) {                   \
        std::cout << "  [FAIL] " #fn "\n"           \
                  << "        " << e.what() <<"\n"; \
        ++fail_count;                               \
    }                                                \
} while(0)

#define ASSERT(cond) do {                           \
    if (!(cond)) throw std::runtime_error(          \
        "Assertion failed: " #cond                  \
        " at line " + std::to_string(__LINE__));    \
} while(0)

static nn::Sequential make_mlp() {
    return nn::Sequential({
        std::make_shared<nn::Linear>(4, 8),
        std::make_shared<nn::ReLU>(),
        std::make_shared<nn::Linear>(8, 3)
    });
}

// Save then load into a model with identical architecture but different
// (freshly Xavier-initialized) weights: after load, every parameter must
// match the saved model exactly, since save/load is a raw byte copy with
// no lossy conversion involved.
void test_save_load_round_trip_exact() {
    const std::string path = "/tmp/stakml_test_model.bin";

    nn::Sequential model_a = make_mlp();
    serialize::save_model(model_a, path);

    nn::Sequential model_b = make_mlp(); // different random init
    auto params_a = model_a.parameters();
    auto params_b = model_b.parameters();
    ASSERT(params_a.size() == params_b.size());

    // Sanity: the two independently-initialized models should actually
    // differ before loading, otherwise this test can't tell us anything.
    bool any_diff = false;
    for (size_t i = 0; i < params_a.size(); ++i) {
        for (size_t j = 0; j < params_a[i]->num_elements(); ++j) {
            if (params_a[i]->raw_ptr()[j] != params_b[i]->raw_ptr()[j]) {
                any_diff = true;
                break;
            }
        }
    }
    ASSERT(any_diff);

    serialize::load_model(model_b, path);

    for (size_t i = 0; i < params_a.size(); ++i) {
        ASSERT(params_a[i]->num_elements() == params_b[i]->num_elements());
        for (size_t j = 0; j < params_a[i]->num_elements(); ++j) {
            ASSERT(params_a[i]->raw_ptr()[j] == params_b[i]->raw_ptr()[j]);
        }
    }

    std::remove(path.c_str());
}

// After loading matching weights, forward-pass output on the same input
// must be identical, not just the raw parameter bytes.
void test_save_load_preserves_forward_output() {
    const std::string path = "/tmp/stakml_test_model_fwd.bin";

    nn::Sequential model_a = make_mlp();
    auto x = std::make_shared<Tensor>(Tensor::randn({2, 4}));
    Tensor out_a = model_a.forward(x);

    serialize::save_model(model_a, path);

    nn::Sequential model_b = make_mlp();
    serialize::load_model(model_b, path);
    Tensor out_b = model_b.forward(x);

    ASSERT(out_a.num_elements() == out_b.num_elements());
    for (size_t i = 0; i < out_a.num_elements(); ++i)
        ASSERT(out_a.raw_ptr()[i] == out_b.raw_ptr()[i]);

    std::remove(path.c_str());
}

// Loading from a path that doesn't exist should throw, not silently
// leave the model's parameters untouched or crash.
void test_load_missing_file_throws() {
    nn::Sequential model = make_mlp();
    bool threw = false;
    try {
        serialize::load_model(model, "/tmp/stakml_this_file_does_not_exist.bin");
    } catch (const std::exception&) {
        threw = true;
    }
    ASSERT(threw);
}

static nn::GPTConfig small_gpt_cfg() {
    nn::GPTConfig cfg;
    cfg.vocab_size = 10;
    cfg.block_size = 6;
    cfg.d_model    = 8;
    cfg.n_heads    = 2;
    cfg.n_layers   = 2;
    cfg.d_ff       = 16;
    return cfg;
}

void test_gpt_save_load_roundtrip() {
    const std::string path = "/tmp/stakml_test_gpt.bin";
    auto cfg = small_gpt_cfg();
    nn::GPT a(cfg);
    nn::GPT b(cfg);
    std::vector<int> ids = {0, 3, 5, 2};
    Tensor out_a = a.forward(ids, 1, 4);

    serialize::save_model(a, path);
    serialize::load_model(b, path);
    Tensor out_b = b.forward(ids, 1, 4);

    auto pa = a.parameters();
    auto pb = b.parameters();
    ASSERT(pa.size() == pb.size());
    for (size_t i = 0; i < pa.size(); ++i)
        for (size_t j = 0; j < pa[i]->num_elements(); ++j)
            ASSERT(pa[i]->raw_ptr()[j] == pb[i]->raw_ptr()[j]);
    for (size_t i = 0; i < out_a.num_elements(); ++i)
        ASSERT(out_a.raw_ptr()[i] == out_b.raw_ptr()[i]);

    // Mismatched architecture must throw
    nn::GPTConfig wrong_cfg = cfg;
    wrong_cfg.n_layers = 1;
    nn::GPT wrong(wrong_cfg);
    bool threw = false;
    try { serialize::load_model(wrong, path); } catch (const std::exception&) { threw = true; }
    ASSERT(threw);

    // Temp file must not be left behind after atomic rename
    std::ifstream tmp_check(path + ".tmp");
    ASSERT(!tmp_check.good());

    std::remove(path.c_str());
}

void test_gpt_resume_matches_uninterrupted() {
    const std::string ckpt = "/tmp/stakml_test_gpt_ckpt.bin";
    auto cfg = small_gpt_cfg();

    // Create two identical starting models
    nn::GPT ref(cfg);
    serialize::save_model(ref, ckpt + ".init");
    nn::GPT resumed(cfg);
    serialize::load_model(resumed, ckpt + ".init");
    std::remove((ckpt + ".init").c_str());

    // Use eps=1e-5f in this test so -ffast-math ~1e-9 rounding noise on Wk->b
    // (whose true gradient is mathematically 0 under softmax) isn't amplified
    // by 1/1e-8. Without -ffast-math, resume matches bit-for-bit even at 1e-8.
    optim::Adam opt_ref(ref.parameters(), 1e-2f, 0.9f, 0.999f, 1e-5f, 1e-3f);
    optim::Adam opt_res(resumed.parameters(), 1e-2f, 0.9f, 0.999f, 1e-5f, 1e-3f);

    std::vector<std::vector<int>> batches_in = {
        {1, 2, 3, 4},
        {4, 1, 2, 3},
        {2, 5, 0, 1},
        {3, 0, 4, 2},
        {0, 1, 5, 3},
        {5, 3, 1, 0},
    };
    std::vector<std::vector<int>> batches_tg = {
        {2, 3, 4, 5},
        {1, 2, 3, 0},
        {5, 0, 1, 4},
        {0, 4, 2, 1},
        {1, 5, 3, 2},
        {3, 1, 0, 4},
    };

    auto run_step = [&](nn::GPT& m, optim::Adam& o, size_t s) -> float {
        auto logits = std::make_shared<Tensor>(m.forward(batches_in[s], 1, 4));
        auto flat   = std::make_shared<Tensor>(ops::reshape(logits, {4, cfg.vocab_size}));
        auto lp     = std::make_shared<Tensor>(ops::log_softmax(flat));
        float loss  = ops::nll_loss(*lp, batches_tg[s]);
        lp->backward();
        o.step();
        o.zero_grad();
        return loss;
    };

    // Run ref uninterrupted for all 6 steps
    std::vector<float> ref_losses;
    for (size_t s = 0; s < 6; ++s)
        ref_losses.push_back(run_step(ref, opt_ref, s));

    // Run resumed for 3 steps, save full checkpoint (params + Adam + step)
    for (size_t s = 0; s < 3; ++s)
        run_step(resumed, opt_res, s);
    serialize::save_checkpoint(resumed.parameters(), opt_res, 3, ckpt);

    // Load into brand-new model & brand-new Adam optimizer
    nn::GPT loaded(cfg);
    optim::Adam opt_loaded(loaded.parameters(), 1e-2f, 0.9f, 0.999f, 1e-5f, 1e-3f);
    size_t loaded_step = serialize::load_checkpoint(loaded.parameters(), opt_loaded, ckpt);
    ASSERT(loaded_step == 3u);
    ASSERT(opt_loaded.t_ == 3u);

    // After load, parameters and Adam buffers must match resumed bit-for-bit
    auto pres = resumed.parameters();
    auto pl = loaded.parameters();
    for (size_t i = 0; i < pres.size(); ++i) {
        for (size_t j = 0; j < pres[i]->num_elements(); ++j)
            ASSERT(pres[i]->raw_ptr()[j] == pl[i]->raw_ptr()[j]);
        for (size_t j = 0; j < opt_res.m_[i].size(); ++j) {
            ASSERT(opt_res.m_[i][j] == opt_loaded.m_[i][j]);
            ASSERT(opt_res.v_[i][j] == opt_loaded.v_[i][j]);
        }
    }

    // Continue steps 3..5 and verify match against uninterrupted run
    // (1e-5f tolerance accounts for -ffast-math / AVX-512 alignment drift of ~1 ULP)
    for (size_t s = loaded_step; s < 6; ++s) {
        float l = run_step(loaded, opt_loaded, s);
        ASSERT(std::abs(l - ref_losses[s]) < 1e-5f);
    }
    ASSERT(opt_loaded.t_ == opt_ref.t_);

    auto pr = ref.parameters();
    for (size_t i = 0; i < pr.size(); ++i) {
        for (size_t j = 0; j < pr[i]->num_elements(); ++j)
            ASSERT(std::abs(pr[i]->raw_ptr()[j] - pl[i]->raw_ptr()[j]) < 1e-5f);
        for (size_t j = 0; j < opt_ref.m_[i].size(); ++j) {
            ASSERT(std::abs(opt_ref.m_[i][j] - opt_loaded.m_[i][j]) < 1e-5f);
            ASSERT(std::abs(opt_ref.v_[i][j] - opt_loaded.v_[i][j]) < 1e-5f);
        }
    }

    // Temp file cleaned up by atomic rename
    std::ifstream tmp_check(ckpt + ".tmp");
    ASSERT(!tmp_check.good());
    std::remove(ckpt.c_str());
}

int main() {
    std::cout << "══════════════════════════════════════════\n";
    std::cout << "  StakML — Serialize (save/load) Tests\n";
    std::cout << "══════════════════════════════════════════\n\n";

    RUN_TEST(test_save_load_round_trip_exact);
    RUN_TEST(test_save_load_preserves_forward_output);
    RUN_TEST(test_load_missing_file_throws);
    RUN_TEST(test_gpt_save_load_roundtrip);
    RUN_TEST(test_gpt_resume_matches_uninterrupted);

    std::cout << "\n══════════════════════════════════════════\n";
    std::cout << "  " << pass_count << " / "
              << (pass_count + fail_count) << " passed\n";
    std::cout << "══════════════════════════════════════════\n";

    return fail_count > 0 ? 1 : 0;
}