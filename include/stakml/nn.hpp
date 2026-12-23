#pragma once
#include "ops.hpp"
#include "conv_ops.hpp"   // ops::conv2d_forward, used by nn::Conv2d below

// ─────────────────────────────────────────────────────────────────────────────
// nn.hpp — neural network layers
//
// CONCEPT: What is a Layer?
//
//   A layer owns its parameters (W, b) as shared_ptr<Tensor>.
//   shared_ptr because:
//     - The graph nodes (inputs_) also hold ptrs to the same W, b
//     - When Week 3 accumulates gradients into W->grad_, both the
//       layer and the graph node see the same object — no sync needed
//
//   forward() takes shared_ptr<Tensor> in, returns Tensor out.
//   The returned Tensor has op_name_ and inputs_ set (via ops::).
//   That's the computation graph being built — one node per forward().
//
// ─────────────────────────────────────────────────────────────────────────────

namespace stakml {
namespace nn {

// ── Base Module ──────────────────────────────────────────────────────────────
struct Module {
    virtual ~Module() = default;
    
    // Every layer takes a shared pointer and returns a new Tensor node
    virtual Tensor forward(std::shared_ptr<Tensor> x) = 0;
    
    // By default, a layer has no parameters (e.g., ReLU)
    virtual std::vector<std::shared_ptr<Tensor>> parameters() const {
        return {}; 
    }
};

// ── Linear ───────────────────────────────────────────────────────────────────
// y = x @ W + b
//
//   x : {batch, in_features}
//   W : {in_features, out_features}
//   b : {1, out_features}
//   y : {batch, out_features}
//
struct Linear : public Module {
    size_t in_features;
    size_t out_features;

    std::shared_ptr<Tensor> W;
    std::shared_ptr<Tensor> b;

    Linear(size_t in, size_t out) : in_features(in), out_features(out) {
        W = std::make_shared<Tensor>(Tensor::xavier({in, out}));
        b = std::make_shared<Tensor>(Tensor::zeros({1, out}));
        W->requires_grad_ = true;
        b->requires_grad_ = true;
    }

    Tensor forward(std::shared_ptr<Tensor> x) override {
        if (x->ndim() != 2)
            throw std::runtime_error("Linear::forward: input must be 2-D {batch, in}");
        if (x->shape_[1] != in_features)
            throw std::runtime_error("Linear::forward: input cols must equal in_features");

        auto xW = std::make_shared<Tensor>(ops::matmul(x, W));
        return ops::add_bias(xW, b);
    }

    std::vector<std::shared_ptr<Tensor>> parameters() const override {
        return {W, b};
    }

    void print_info() const {
        std::cout << "Linear(" << in_features << " → " << out_features << ")"
                  << "  W:" << W->shape_str()
                  << "  b:" << b->shape_str() << "\n";
    }
};

// ── Embedding ────────────────────────────────────────────────────────────────
// Lookup table mapping integer token ids {B, T} → vectors {B, T, D}.
// Standalone (does not inherit Module) because inputs are integer ids rather
// than a float Tensor.
//
struct Embedding {
    size_t vocab_size;
    size_t embed_dim;

    std::shared_ptr<Tensor> W;

    Embedding(size_t vocab_size, size_t embed_dim, float init_std = 0.02f)
        : vocab_size(vocab_size), embed_dim(embed_dim)
    {
        W = std::make_shared<Tensor>(Tensor::randn({vocab_size, embed_dim}, 0.0f, init_std));
        W->requires_grad_ = true;
    }

    Tensor forward(const std::vector<int>& ids, size_t B, size_t T) const {
        return ops::embedding(W, ids, B, T);
    }

    std::vector<std::shared_ptr<Tensor>> parameters() const {
        return {W};
    }

    void print_info() const {
        std::cout << "Embedding(" << vocab_size << ", " << embed_dim << ")"
                  << "  W:" << W->shape_str() << "\n";
    }
};

// ── LayerNorm ────────────────────────────────────────────────────────────────
// Normalizes along the last dimension D (supports 2-D {N,D}, 3-D {B,T,D}, etc.).
//   y = gamma * (x - mean) / sqrt(var + eps) + beta
//
struct LayerNorm : public Module {
    size_t dim;
    float  eps;

    std::shared_ptr<Tensor> gamma;
    std::shared_ptr<Tensor> beta;

    explicit LayerNorm(size_t dim, float eps = 1e-5f) : dim(dim), eps(eps) {
        gamma = std::make_shared<Tensor>(Tensor::ones({1, dim}));
        beta  = std::make_shared<Tensor>(Tensor::zeros({1, dim}));
        gamma->requires_grad_ = true;
        beta->requires_grad_  = true;
    }

    Tensor forward(std::shared_ptr<Tensor> x) override {
        return ops::layer_norm(x, gamma, beta, eps);
    }

    std::vector<std::shared_ptr<Tensor>> parameters() const override {
        return {gamma, beta};
    }

    void print_info() const {
        std::cout << "LayerNorm(" << dim << ", eps=" << eps << ")"
                  << "  gamma:" << gamma->shape_str()
                  << "  beta:" << beta->shape_str() << "\n";
    }
};

// ── MultiHeadAttention ───────────────────────────────────────────────────────
// Self-attention over {B, T, d_model} → {B, T, d_model}.
// Splits and merges heads with true (B,T,H,d) <-> (B,H,T,d) permutations.
//
struct MultiHeadAttention : public Module {
    size_t d_model;
    size_t n_heads;
    size_t head_dim;
    bool   causal;

    std::shared_ptr<Linear> Wq;
    std::shared_ptr<Linear> Wk;
    std::shared_ptr<Linear> Wv;
    std::shared_ptr<Linear> Wo;

    MultiHeadAttention(size_t d_model, size_t n_heads, bool causal = false)
        : d_model(d_model), n_heads(n_heads), head_dim(0), causal(causal)
    {
        if (n_heads == 0 || d_model % n_heads != 0)
            throw std::runtime_error("MultiHeadAttention: d_model must be divisible by n_heads");
        head_dim = d_model / n_heads;
        Wq = std::make_shared<Linear>(d_model, d_model);
        Wk = std::make_shared<Linear>(d_model, d_model);
        Wv = std::make_shared<Linear>(d_model, d_model);
        Wo = std::make_shared<Linear>(d_model, d_model);
    }

    Tensor forward(std::shared_ptr<Tensor> x) override {
        if (x->ndim() != 3)
            throw std::runtime_error("MultiHeadAttention::forward: input must be 3-D {B, T, d_model}");
        if (!x->is_contiguous())
            throw std::runtime_error("MultiHeadAttention::forward: input must be contiguous");
        if (x->shape_[2] != d_model)
            throw std::runtime_error("MultiHeadAttention::forward: last dim must equal d_model");

        size_t B = x->shape_[0];
        size_t T = x->shape_[1];

        auto x2d = std::make_shared<Tensor>(ops::reshape(x, {B * T, d_model}));
        auto Q   = std::make_shared<Tensor>(ops::reshape(
                       std::make_shared<Tensor>(Wq->forward(x2d)), {B, T, d_model}));
        auto K   = std::make_shared<Tensor>(ops::reshape(
                       std::make_shared<Tensor>(Wk->forward(x2d)), {B, T, d_model}));
        auto V   = std::make_shared<Tensor>(ops::reshape(
                       std::make_shared<Tensor>(Wv->forward(x2d)), {B, T, d_model}));

        auto Qh = std::make_shared<Tensor>(ops::split_heads(Q, n_heads));
        auto Kh = std::make_shared<Tensor>(ops::split_heads(K, n_heads));
        auto Vh = std::make_shared<Tensor>(ops::split_heads(V, n_heads));

        auto attn = std::make_shared<Tensor>(
                        ops::scaled_dot_product_attention(Qh, Kh, Vh, causal));
        auto merged = std::make_shared<Tensor>(ops::merge_heads(attn, B, n_heads));

        auto out2d = std::make_shared<Tensor>(
                         Wo->forward(std::make_shared<Tensor>(ops::reshape(merged, {B * T, d_model}))));
        return ops::reshape(out2d, {B, T, d_model});
    }

    std::vector<std::shared_ptr<Tensor>> parameters() const override {
        return {Wq->W, Wq->b, Wk->W, Wk->b, Wv->W, Wv->b, Wo->W, Wo->b};
    }

    void print_info() const {
        std::cout << "MultiHeadAttention(d_model=" << d_model
                  << ", n_heads=" << n_heads
                  << ", causal=" << (causal ? "true" : "false") << ")\n";
    }
};

// ── TransformerBlock (pre-LayerNorm) ─────────────────────────────────────────
//   h1  = x + attn(ln1(x))
//   out = h1 + fc2(gelu(fc1(ln2(h1))))
//
struct TransformerBlock : public Module {
    size_t d_model;
    size_t n_heads;
    size_t d_ff;
    bool   causal;

    std::shared_ptr<LayerNorm>          ln1;
    std::shared_ptr<MultiHeadAttention> attn;
    std::shared_ptr<LayerNorm>          ln2;
    std::shared_ptr<Linear>             fc1;
    std::shared_ptr<Linear>             fc2;

    TransformerBlock(size_t d_model, size_t n_heads, size_t d_ff, bool causal = true)
        : d_model(d_model), n_heads(n_heads), d_ff(d_ff), causal(causal)
    {
        ln1  = std::make_shared<LayerNorm>(d_model);
        attn = std::make_shared<MultiHeadAttention>(d_model, n_heads, causal);
        ln2  = std::make_shared<LayerNorm>(d_model);
        fc1  = std::make_shared<Linear>(d_model, d_ff);
        fc2  = std::make_shared<Linear>(d_ff, d_model);
    }

    Tensor forward(std::shared_ptr<Tensor> x) override {
        if (x->ndim() != 3)
            throw std::runtime_error("TransformerBlock::forward: input must be 3-D {B, T, d_model}");
        if (!x->is_contiguous())
            throw std::runtime_error("TransformerBlock::forward: input must be contiguous");
        if (x->shape_[2] != d_model)
            throw std::runtime_error("TransformerBlock::forward: last dim must equal d_model");

        size_t B = x->shape_[0];
        size_t T = x->shape_[1];

        // Sub-layer 1: pre-LN + self-attention + residual
        auto n1 = std::make_shared<Tensor>(ln1->forward(x));
        auto a  = std::make_shared<Tensor>(attn->forward(n1));
        auto h1 = std::make_shared<Tensor>(ops::add(x, a));

        // Sub-layer 2: pre-LN + MLP(GELU) + residual
        auto n2   = std::make_shared<Tensor>(ln2->forward(h1));
        auto n2_2 = std::make_shared<Tensor>(ops::reshape(n2, {B * T, d_model}));
        auto f1   = std::make_shared<Tensor>(fc1->forward(n2_2));
        auto g    = std::make_shared<Tensor>(ops::gelu(f1));
        auto f2   = std::make_shared<Tensor>(fc2->forward(g));
        auto mlp  = std::make_shared<Tensor>(ops::reshape(f2, {B, T, d_model}));

        return ops::add(h1, mlp);
    }

    std::vector<std::shared_ptr<Tensor>> parameters() const override {
        std::vector<std::shared_ptr<Tensor>> params;
        for (auto& p : ln1->parameters())  params.push_back(p);
        for (auto& p : attn->parameters()) params.push_back(p);
        for (auto& p : ln2->parameters())  params.push_back(p);
        for (auto& p : fc1->parameters())  params.push_back(p);
        for (auto& p : fc2->parameters())  params.push_back(p);
        return params;
    }

    void print_info() const {
        std::cout << "TransformerBlock(d_model=" << d_model
                  << ", n_heads=" << n_heads
                  << ", d_ff=" << d_ff
                  << ", causal=" << (causal ? "true" : "false") << ")\n";
    }
};

// ── GPT ──────────────────────────────────────────────────────────────────────
// Decoder-only causal Transformer:
//   tok_emb + pos_emb → N × TransformerBlock(causal=true) → ln_f → lm_head
//
struct GPTConfig {
    size_t vocab_size = 65;
    size_t block_size = 64;
    size_t d_model    = 128;
    size_t n_heads    = 4;
    size_t n_layers   = 4;
    size_t d_ff       = 512;
    float  emb_std    = 0.02f;
};

struct GPT {
    GPTConfig config;

    std::shared_ptr<Embedding> tok_emb;
    std::shared_ptr<Embedding> pos_emb;
    std::vector<std::shared_ptr<TransformerBlock>> blocks;
    std::shared_ptr<LayerNorm> ln_f;
    std::shared_ptr<Linear>    lm_head;

    explicit GPT(const GPTConfig& cfg) : config(cfg) {
        if (cfg.vocab_size == 0 || cfg.block_size == 0 || cfg.d_model == 0)
            throw std::runtime_error("GPT: vocab_size, block_size, and d_model must be > 0");
        if (cfg.n_heads == 0 || cfg.d_model % cfg.n_heads != 0)
            throw std::runtime_error("GPT: d_model must be divisible by n_heads");

        tok_emb = std::make_shared<Embedding>(cfg.vocab_size, cfg.d_model, cfg.emb_std);
        pos_emb = std::make_shared<Embedding>(cfg.block_size, cfg.d_model, cfg.emb_std);
        for (size_t i = 0; i < cfg.n_layers; ++i)
            blocks.push_back(std::make_shared<TransformerBlock>(
                cfg.d_model, cfg.n_heads, cfg.d_ff, /*causal=*/true));
        ln_f    = std::make_shared<LayerNorm>(cfg.d_model);
        lm_head = std::make_shared<Linear>(cfg.d_model, cfg.vocab_size);
        lm_head->W = std::make_shared<Tensor>(
            Tensor::randn({cfg.d_model, cfg.vocab_size}, 0.0f, cfg.emb_std));
        lm_head->W->requires_grad_ = true;
    }

    // ids: flat {B, T} integer token ids in [0, vocab_size), with T <= block_size.
    // Returns logits of shape {B, T, vocab_size}.
    Tensor forward(const std::vector<int>& ids, size_t B, size_t T) const {
        if (T == 0 || T > config.block_size)
            throw std::runtime_error("GPT::forward: T must be in [1, block_size]");
        if (ids.size() != B * T)
            throw std::runtime_error("GPT::forward: ids.size() must equal B * T");

        std::vector<int> pos_ids(B * T);
        for (size_t b = 0; b < B; ++b)
            for (size_t t = 0; t < T; ++t)
                pos_ids[b * T + t] = static_cast<int>(t);

        auto te = std::make_shared<Tensor>(tok_emb->forward(ids, B, T));
        auto pe = std::make_shared<Tensor>(pos_emb->forward(pos_ids, B, T));
        auto x  = std::make_shared<Tensor>(ops::add(te, pe));

        for (const auto& blk : blocks)
            x = std::make_shared<Tensor>(blk->forward(x));

        auto xn     = std::make_shared<Tensor>(ln_f->forward(x));
        auto x2d    = std::make_shared<Tensor>(ops::reshape(xn, {B * T, config.d_model}));
        auto logits = std::make_shared<Tensor>(lm_head->forward(x2d));
        return ops::reshape(logits, {B, T, config.vocab_size});
    }

    std::vector<std::shared_ptr<Tensor>> parameters() const {
        std::vector<std::shared_ptr<Tensor>> params;
        for (auto& p : tok_emb->parameters()) params.push_back(p);
        for (auto& p : pos_emb->parameters()) params.push_back(p);
        for (const auto& blk : blocks)
            for (auto& p : blk->parameters()) params.push_back(p);
        for (auto& p : ln_f->parameters())    params.push_back(p);
        for (auto& p : lm_head->parameters()) params.push_back(p);
        return params;
    }

    size_t num_parameters() const {
        size_t total = 0;
        for (const auto& p : parameters()) total += p->num_elements();
        return total;
    }

    void print_info() const {
        std::cout << "GPT(vocab=" << config.vocab_size
                  << ", block=" << config.block_size
                  << ", d_model=" << config.d_model
                  << ", n_heads=" << config.n_heads
                  << ", n_layers=" << config.n_layers
                  << ", d_ff=" << config.d_ff
                  << ", params=" << num_parameters() << ")\n";
    }
};

// ── Activations ──────────────────────────────────────────────────────────────
struct ReLU : public Module {
    Tensor forward(std::shared_ptr<Tensor> x) override {
        return ops::relu(x);
    }
};

struct Sigmoid : public Module {
    Tensor forward(std::shared_ptr<Tensor> x) override {
        return ops::sigmoid(x);
    }
};

struct GELU : public Module {
    Tensor forward(std::shared_ptr<Tensor> x) override {
        return ops::gelu(x);
    }
};

// ── Dropout ──────────────────────────────────────────────────────────────────
// Inverted dropout: during training, randomly zeros activations with
// probability p, and scales survivors by 1/(1-p) so the expected
// magnitude is unchanged at test time.
//
// At inference (training_ = false), forward() is a pure pass-through.
// You must call set_training(false) before your test loop.
//
// BACKWARD: gradient flows through only the positions that weren't
// zeroed in the forward pass — same mask, same scale.
//
struct Dropout : public Module {
    float p_;           // drop probability (e.g. 0.5)
    bool  training_;
    std::mt19937 rng_;

    explicit Dropout(float p = 0.5f)
        : p_(p), training_(true), rng_(std::random_device{}()) {}

    void set_training(bool mode) { training_ = mode; }

    Tensor forward(std::shared_ptr<Tensor> x) override {
        if (!training_) return *x;   // test mode: identity

        size_t n = x->num_elements();
        float scale = 1.0f / (1.0f - p_);

        // Build the mask once — save it for backward
        auto mask = std::make_shared<std::vector<float>>(n);
        std::bernoulli_distribution dist(1.0f - p_);
        const float* xp = x->raw_ptr();
        float*       mp = mask->data();
        for (size_t i = 0; i < n; ++i)
            mp[i] = dist(rng_) ? scale : 0.0f;

        Tensor result(x->shape_);
        float* rp = result.raw_ptr();
        for (size_t i = 0; i < n; ++i)
            rp[i] = xp[i] * mp[i];

        result.op_name_ = "dropout";
        result.inputs_  = {x};
        result.grad();
        auto grad_out = result.grad_;

        result.backward_fn_ = [x, grad_out, mask]() {
            size_t n = x->num_elements();
            const float* gop = grad_out->raw_ptr();
            const float* mp  = mask->data();
            float*       gxp = x->grad().raw_ptr();
            for (size_t i = 0; i < n; ++i)
                gxp[i] += gop[i] * mp[i];  // same mask, same scale
        };

        return result;
    }
};

// ── Sequential ───────────────────────────────────────────────────────────────
// CONCEPT: chains layers so you can write:
//
//   Sequential model({ fc1, relu_layer, fc2, softmax_layer });
//   Tensor out = model.forward(x);
//
struct Sequential : public Module {
    std::vector<std::shared_ptr<Module>> layers;

    // Constructor takes an initializer list of shared_ptr<Module>
    Sequential(std::initializer_list<std::shared_ptr<Module>> init) 
        : layers(init) {}

    Tensor forward(std::shared_ptr<Tensor> x) override {
        if (layers.empty()) throw std::runtime_error("Sequential model is empty");

        std::shared_ptr<Tensor> current_input = x;
        
        for (size_t i = 0; i < layers.size(); ++i) {
            Tensor out = layers[i]->forward(current_input);
            
            // If it's the last layer, just return the final Tensor
            if (i == layers.size() - 1) {
                return out;
            }
            // Otherwise, wrap it in a shared_ptr to pass to the next layer
            current_input = std::make_shared<Tensor>(out);
        }
        return *current_input; // Fallback
    }

    std::vector<std::shared_ptr<Tensor>> parameters() const override {
        std::vector<std::shared_ptr<Tensor>> all_params;
        for (const auto& layer : layers) {
            auto layer_params = layer->parameters();
            all_params.insert(all_params.end(), layer_params.begin(), layer_params.end());
        }
        return all_params;
    }

    void set_training(bool mode) {
        for (auto& layer : layers) {
            // dynamic_cast returns nullptr if the layer isn't a Dropout — safe
            if (auto* d = dynamic_cast<Dropout*>(layer.get()))
                d->set_training(mode);
        }
    }
};

// ── Conv2d ───────────────────────────────────────────────────────────────────
// Standard 2D convolution layer.
//
//   in_channels  : C_in  (e.g. 3 for RGB)
//   out_channels : C_out (number of filters)
//   kernel_size  : kH = kW (square kernels only for now)
//   stride       : step size (default 1)
//   padding      : zero-padding (default 0; use 1 with 3×3 for "same" padding)
//
// Weights: {C_out, C_in, kH, kW}  — Xavier init
// Bias:    {C_out}
//
struct Conv2d : public Module {
    size_t in_channels;
    size_t out_channels;
    size_t kernel_size;
    size_t stride;
    size_t padding;

    std::shared_ptr<Tensor> W;     // {C_out, C_in, kH, kW}
    std::shared_ptr<Tensor> bias;  // {C_out}

    Conv2d(size_t in_ch, size_t out_ch, size_t ksize,
           size_t stride = 1, size_t padding = 0)
        : in_channels(in_ch), out_channels(out_ch),
          kernel_size(ksize), stride(stride), padding(padding)
    {
        // Xavier init for 4D kernel
        // fan_in  = C_in  * kH * kW
        // fan_out = C_out * kH * kW
        W    = std::make_shared<Tensor>(
                   Tensor::xavier({out_ch, in_ch, ksize, ksize}));
        bias = std::make_shared<Tensor>(
                   Tensor::zeros({out_ch}));

        W->requires_grad_    = true;
        bias->requires_grad_ = true;
    }

    Tensor forward(std::shared_ptr<Tensor> x) override {
        if (x->ndim() != 4)
            throw std::runtime_error("Conv2d::forward: input must be 4-D {N, C, H, W}");
        if (x->shape_[1] != in_channels)
            throw std::runtime_error("Conv2d::forward: input channel mismatch");

        return ops::conv2d_forward(x, W, bias, stride, padding);
    }

    std::vector<std::shared_ptr<Tensor>> parameters() const override {
        return {W, bias};
    }

    void print_info() const {
        std::cout << "Conv2d(" << in_channels << " → " << out_channels
                  << ", kernel=" << kernel_size << "x" << kernel_size
                  << ", stride=" << stride << ", padding=" << padding << ")\n";
    }
};


// ── MaxPool2d ─────────────────────────────────────────────────────────────────
// 2×2 max pooling with stride=2 (halves spatial dimensions).
//
// Forward: for each 2×2 window, take the maximum value.
// Backward: gradient flows only through the position that held the max.
//           (other positions get zero gradient — they didn't contribute)
//
// We save the "argmax mask" during forward so backward knows where to route.
//
struct MaxPool2d : public Module {
    size_t pool_size;   // typically 2
    size_t pool_stride; // typically 2

    MaxPool2d(size_t size = 2, size_t stride = 2)
        : pool_size(size), pool_stride(stride) {}

    Tensor forward(std::shared_ptr<Tensor> x) override {
        if (x->ndim() != 4)
            throw std::runtime_error("MaxPool2d::forward: input must be 4-D {N,C,H,W}");

        size_t N    = x->shape_[0];
        size_t C    = x->shape_[1];
        size_t H    = x->shape_[2];
        size_t W    = x->shape_[3];

        size_t H_out = (H - pool_size) / pool_stride + 1;
        size_t W_out = (W - pool_size) / pool_stride + 1;

        Tensor result({N, C, H_out, W_out}, 0.0f);

        // mask stores the flat index in x->data_ of the winning element
        // per output position — needed for backward
        auto mask = std::make_shared<std::vector<size_t>>(N * C * H_out * W_out);

        const float* inp = x->raw_ptr();
        float*       out = result.raw_ptr();
        size_t*      msk = mask->data();

        #pragma omp parallel for schedule(static) collapse(2)
        for (size_t n = 0; n < N; ++n)
        for (size_t c = 0; c < C; ++c)
        for (size_t h = 0; h < H_out; ++h)
        for (size_t w = 0; w < W_out; ++w)
        {
            size_t out_idx = n*(C*H_out*W_out) + c*(H_out*W_out) + h*W_out + w;

            // Scan the pool_size × pool_size window
            float  best_val = -std::numeric_limits<float>::infinity();
            size_t best_inp = 0;

            for (size_t ph = 0; ph < pool_size; ++ph)
            for (size_t pw = 0; pw < pool_size; ++pw)
            {
                size_t h_in = h * pool_stride + ph;
                size_t w_in = w * pool_stride + pw;
                size_t inp_idx = n*(C*H*W) + c*(H*W) + h_in*W + w_in;

                if (inp[inp_idx] > best_val) {
                    best_val = inp[inp_idx];
                    best_inp = inp_idx;
                }
            }

            out[out_idx] = best_val;
            msk[out_idx] = best_inp;
        }

        result.op_name_ = "maxpool2d";
        result.inputs_  = {x};

        result.grad_ = std::make_shared<Tensor>(result.shape_, 0.0f);
        auto grad_out = result.grad_;

        result.backward_fn_ = [x, grad_out, mask,
                                N, C, H_out, W_out, this]() {
            const float*  gop = grad_out->raw_ptr();
            float*        gxp = x->grad().raw_ptr();
            const size_t* msk = mask->data();
            size_t total = N * C * H_out * W_out;

            if (pool_stride >= pool_size) {
                // Non-overlapping windows (the common case, e.g. 2x2/stride 2):
                // every msk[i] is a distinct input index, so no two threads
                // ever write the same gxp element — safe to parallelize.
                #pragma omp parallel for schedule(static)
                for (size_t i = 0; i < total; ++i)
                    gxp[msk[i]] += gop[i];
            } else {
                // Overlapping windows: the same input pixel can be the max
                // for multiple output positions, so parallel writes to gxp
                // could race. Stay serial in this (currently unused) case.
                for (size_t i = 0; i < total; ++i)
                    gxp[msk[i]] += gop[i];
            }
        };

        return result;
    }

    // No learnable parameters
    std::vector<std::shared_ptr<Tensor>> parameters() const override { return {}; }
};


// ── Flatten ───────────────────────────────────────────────────────────────────
// Reshapes {N, C, H, W} → {N, C*H*W}
// Bridges the conv stack and the linear stack.
//
// Backward: just reshape the gradient back to {N, C, H, W}.
//
struct Flatten : public Module {
    Tensor forward(std::shared_ptr<Tensor> x) override {
        size_t N    = x->shape_[0];
        size_t rest = x->num_elements() / N;

        // contiguous() ensures row-major layout before reshape
        Tensor flat = x->contiguous().reshape({N, rest});

        flat.op_name_ = "flatten";
        flat.inputs_  = {x};

        flat.grad_ = std::make_shared<Tensor>(flat.shape_, 0.0f);
        auto grad_out = flat.grad_;
        auto x_shape  = x->shape_;

        flat.backward_fn_ = [x, grad_out, x_shape]() {
            // gradient has same elements, just different shape
            accumulate(x->grad().raw_ptr(), grad_out->raw_ptr(), x->num_elements());
        };

        return flat;
    }

    std::vector<std::shared_ptr<Tensor>> parameters() const override { return {}; }
};

} // namespace nn
} // namespace stakml