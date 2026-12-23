#include "stakml/nn.hpp"
#include "stakml/loss.hpp"
#include "stakml/optim.hpp"
#include "stakml/serialize.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <random>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

using namespace stakml;

namespace {

struct Args {
    size_t steps        = 1000;
    size_t batch        = 16;
    size_t seq          = 64;
    size_t d_model      = 128;
    size_t heads        = 4;
    size_t layers       = 4;
    size_t d_ff         = 0;       // 0 -> 4 * d_model
    float  lr           = 1e-3f;
    bool   lr_set       = false;
    size_t eval_every   = 50;
    size_t eval_batches = 5;
    std::string ckpt      = "artifacts/gpt_latest.bin";
    std::string best_ckpt = "artifacts/gpt_best.bin";
    std::string data_path;
    bool   resume       = false;
    bool   overfit_one  = false;
    size_t sample_len   = 200;
    float  temp         = 0.8f;
    std::string prompt  = "\n";
    uint32_t seed       = 42;
};

Args parse_args(int argc, char** argv) {
    Args a;
    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        auto next = [&]() -> std::string {
            if (i + 1 >= argc) throw std::runtime_error("Missing value for " + arg);
            return argv[++i];
        };
        if (arg == "--steps")             a.steps = std::stoul(next());
        else if (arg == "--batch")        a.batch = std::stoul(next());
        else if (arg == "--seq")          a.seq = std::stoul(next());
        else if (arg == "--d-model")      a.d_model = std::stoul(next());
        else if (arg == "--heads")        a.heads = std::stoul(next());
        else if (arg == "--layers")       a.layers = std::stoul(next());
        else if (arg == "--d-ff")         a.d_ff = std::stoul(next());
        else if (arg == "--lr")           { a.lr = std::stof(next()); a.lr_set = true; }
        else if (arg == "--eval-every")   a.eval_every = std::stoul(next());
        else if (arg == "--eval-batches") a.eval_batches = std::stoul(next());
        else if (arg == "--ckpt")         a.ckpt = next();
        else if (arg == "--best-ckpt")    a.best_ckpt = next();
        else if (arg == "--data")         a.data_path = next();
        else if (arg == "--resume")       a.resume = true;
        else if (arg == "--overfit-one-batch") a.overfit_one = true;
        else if (arg == "--sample-len")   a.sample_len = std::stoul(next());
        else if (arg == "--temp")         a.temp = std::stof(next());
        else if (arg == "--prompt")       a.prompt = next();
        else if (arg == "--seed")         a.seed = static_cast<uint32_t>(std::stoul(next()));
        else if (arg == "--help" || arg == "-h") {
            std::cout
                << "Usage: train_gpt [options]\n"
                << "  --steps N          Training steps (default: 1000)\n"
                << "  --batch B          Batch size (default: 16)\n"
                << "  --seq T            Context length / block size (default: 64)\n"
                << "  --d-model D        Embedding width (default: 128)\n"
                << "  --heads H          Attention heads (default: 4)\n"
                << "  --layers L         Transformer blocks (default: 4)\n"
                << "  --d-ff F           MLP hidden width (default: 4 * d_model)\n"
                << "  --lr LR            Adam learning rate (default: 1e-3, or 3e-3 for overfit)\n"
                << "  --eval-every N     Eval & checkpoint interval (default: 50)\n"
                << "  --eval-batches N   Batches per val eval (default: 5)\n"
                << "  --ckpt PATH        Latest full checkpoint path (default: artifacts/gpt_latest.bin)\n"
                << "  --best-ckpt PATH   Best val checkpoint path (default: artifacts/gpt_best.bin)\n"
                << "  --resume           Resume from --ckpt (params + Adam state + step)\n"
                << "  --overfit-one-batch Fix one batch and log loss curve + ms/step\n"
                << "  --sample-len N     Characters to sample at end (default: 200)\n"
                << "  --temp T           Sampling temperature (default: 0.8)\n"
                << "  --prompt STR       Prompt string for sampling (default: newline)\n"
                << "  --data PATH        Path to input.txt\n"
                << "  --seed N           RNG seed (default: 42)\n";
            std::exit(0);
        } else {
            throw std::runtime_error("Unknown argument: " + arg);
        }
    }
    if (a.d_ff == 0) a.d_ff = 4 * a.d_model;
    if (a.overfit_one && !a.lr_set) a.lr = 3e-3f;
    return a;
}

std::string resolve_data_path(const std::string& explicit_path) {
    if (!explicit_path.empty()) return explicit_path;
    for (const std::string& cand : {
             "data/tiny_shakespeare/input.txt",
             "../data/tiny_shakespeare/input.txt"}) {
        if (std::filesystem::exists(cand)) return cand;
    }
    throw std::runtime_error(
        "Tiny Shakespeare not found. Run ./scripts/download_tiny_shakespeare.sh first.");
}

std::string read_file(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("Failed to open dataset: " + path);
    std::ostringstream ss;
    ss << in.rdbuf();
    return ss.str();
}

void ensure_parent_dir(const std::string& path) {
    std::filesystem::path p(path);
    if (p.has_parent_path())
        std::filesystem::create_directories(p.parent_path());
}

void get_batch(const std::vector<int>& data,
               size_t B, size_t T,
               std::mt19937& rng,
               std::vector<int>& x_ids,
               std::vector<int>& y_ids) {
    if (data.size() <= T + 1)
        throw std::runtime_error("Dataset split too small for requested sequence length");
    std::uniform_int_distribution<size_t> dist(0, data.size() - T - 1);
    x_ids.resize(B * T);
    y_ids.resize(B * T);
    for (size_t b = 0; b < B; ++b) {
        size_t start = dist(rng);
        for (size_t t = 0; t < T; ++t) {
            x_ids[b * T + t] = data[start + t];
            y_ids[b * T + t] = data[start + t + 1];
        }
    }
}

float eval_loss(const nn::GPT& model,
                const std::vector<int>& data,
                size_t B, size_t T,
                size_t num_batches,
                uint32_t seed) {
    std::mt19937 rng(seed);
    std::vector<int> x_ids, y_ids;
    float total = 0.0f;
    for (size_t i = 0; i < num_batches; ++i) {
        get_batch(data, B, T, rng, x_ids, y_ids);
        auto logits = std::make_shared<Tensor>(model.forward(x_ids, B, T));
        auto flat   = std::make_shared<Tensor>(ops::reshape(logits, {B * T, model.config.vocab_size}));
        auto lp     = std::make_shared<Tensor>(ops::log_softmax(flat));
        total += ops::nll_loss(*lp, y_ids);
    }
    return total / static_cast<float>(num_batches);
}

std::string sample_text(const nn::GPT& model,
                        const std::string& prompt,
                        const std::unordered_map<char, int>& stoi,
                        const std::vector<char>& itos,
                        size_t sample_len,
                        float temp,
                        std::mt19937& rng) {
    std::vector<int> ctx;
    for (char c : prompt) {
        auto it = stoi.find(c);
        if (it != stoi.end()) ctx.push_back(it->second);
    }
    if (ctx.empty()) ctx.push_back(0);

    std::string out = prompt;
    size_t V = model.config.vocab_size;
    size_t block = model.config.block_size;
    float inv_temp = (temp > 1e-6f) ? (1.0f / temp) : 1.0f;

    for (size_t step = 0; step < sample_len; ++step) {
        size_t start = (ctx.size() > block) ? (ctx.size() - block) : 0;
        std::vector<int> window(ctx.begin() + static_cast<std::ptrdiff_t>(start), ctx.end());
        size_t T = window.size();

        Tensor logits = model.forward(window, 1, T);
        const float* last = logits.raw_ptr() + (T - 1) * V;

        int next_id = 0;
        if (temp <= 1e-6f) {
            float best = last[0];
            for (size_t j = 1; j < V; ++j) {
                if (last[j] > best) { best = last[j]; next_id = static_cast<int>(j); }
            }
        } else {
            float max_val = last[0] * inv_temp;
            for (size_t j = 1; j < V; ++j)
                max_val = std::max(max_val, last[j] * inv_temp);
            std::vector<float> probs(V);
            float sum = 0.0f;
            for (size_t j = 0; j < V; ++j) {
                probs[j] = std::exp(last[j] * inv_temp - max_val);
                sum += probs[j];
            }
            std::discrete_distribution<int> dist(probs.begin(), probs.end());
            next_id = dist(rng);
        }
        ctx.push_back(next_id);
        out.push_back(itos[static_cast<size_t>(next_id)]);
    }
    return out;
}

} // namespace

int main(int argc, char** argv) {
    try {
        Args args = parse_args(argc, argv);
        std::string data_path = resolve_data_path(args.data_path);
        std::string text = read_file(data_path);

        // Build deterministic sorted character vocabulary
        std::set<char> chars(text.begin(), text.end());
        std::vector<char> itos(chars.begin(), chars.end());
        std::unordered_map<char, int> stoi;
        for (size_t i = 0; i < itos.size(); ++i)
            stoi[itos[i]] = static_cast<int>(i);

        std::vector<int> tokens;
        tokens.reserve(text.size());
        for (char c : text) tokens.push_back(stoi[c]);

        size_t split = static_cast<size_t>(static_cast<double>(tokens.size()) * 0.9);
        std::vector<int> train_data(tokens.begin(), tokens.begin() + static_cast<std::ptrdiff_t>(split));
        std::vector<int> val_data(tokens.begin() + static_cast<std::ptrdiff_t>(split), tokens.end());

        nn::GPTConfig cfg;
        cfg.vocab_size = itos.size();
        cfg.block_size = args.seq;
        cfg.d_model    = args.d_model;
        cfg.n_heads    = args.heads;
        cfg.n_layers   = args.layers;
        cfg.d_ff       = args.d_ff;

        std::cout << "Dataset: " << data_path << " (" << text.size() << " chars, vocab=" << cfg.vocab_size << ")\n";
        std::cout << "Expected random initial loss ln(V) = " << std::fixed << std::setprecision(4)
                  << std::log(static_cast<float>(cfg.vocab_size)) << "\n";

        nn::GPT model(cfg);
        model.print_info();

        auto params = model.parameters();
        optim::Adam opt(params, args.lr);

        size_t start_step = 0;
        float best_val = 1e30f;
        if (args.resume) {
            start_step = serialize::load_checkpoint(params, opt, args.ckpt);
            std::cout << "Resumed from " << args.ckpt << " at step " << start_step
                      << " (adam t_=" << opt.t_ << ")\n";
        }

        std::mt19937 rng(args.seed);
        std::vector<int> x_ids, y_ids;
        if (args.overfit_one) {
            get_batch(train_data, args.batch, args.seq, rng, x_ids, y_ids);
            std::cout << "Mode: overfit-one-batch (B=" << args.batch << ", T=" << args.seq
                      << ", lr=" << args.lr << ", steps=" << args.steps << ")\n";
        }

        auto t_run_start = std::chrono::steady_clock::now();
        double ms_accum = 0.0;
        size_t ms_count = 0;

        for (size_t step = start_step; step < args.steps; ++step) {
            if (!args.overfit_one)
                get_batch(train_data, args.batch, args.seq, rng, x_ids, y_ids);

            auto t0 = std::chrono::steady_clock::now();
            auto logits = std::make_shared<Tensor>(model.forward(x_ids, args.batch, args.seq));
            auto flat   = std::make_shared<Tensor>(ops::reshape(logits, {args.batch * args.seq, cfg.vocab_size}));
            auto lp     = std::make_shared<Tensor>(ops::log_softmax(flat));
            float loss  = ops::nll_loss(*lp, y_ids);

            lp->backward();
            opt.step();
            opt.zero_grad();
            auto t1 = std::chrono::steady_clock::now();

            double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
            ms_accum += ms;
            ++ms_count;

            size_t next_step = step + 1;
            bool should_log = (step == start_step) ||
                              (next_step % args.eval_every == 0) ||
                              (next_step == args.steps);

            if (should_log) {
                double avg_ms = ms_accum / static_cast<double>(ms_count);
                double elapsed_s = std::chrono::duration<double>(t1 - t_run_start).count();
                std::cout << "step " << std::setw(4) << next_step
                          << " | train_loss " << std::fixed << std::setprecision(4) << loss
                          << " | " << std::setprecision(1) << avg_ms << " ms/step"
                          << " | elapsed " << std::setprecision(1) << elapsed_s << " s";

                if (!args.overfit_one) {
                    float val_loss = eval_loss(model, val_data, args.batch, args.seq,
                                               args.eval_batches, args.seed + 1000u);
                    std::cout << " | val_loss " << std::setprecision(4) << val_loss;

                    ensure_parent_dir(args.ckpt);
                    serialize::save_checkpoint(params, opt, next_step, args.ckpt);

                    if (val_loss < best_val) {
                        best_val = val_loss;
                        ensure_parent_dir(args.best_ckpt);
                        serialize::save_checkpoint(params, opt, next_step, args.best_ckpt);
                        std::cout << " [best saved]";
                    }
                }
                std::cout << "\n" << std::flush;
                ms_accum = 0.0;
                ms_count = 0;
            }
        }

        if (!args.overfit_one && args.sample_len > 0) {
            std::mt19937 s_rng(args.seed + 999u);
            std::cout << "\n── Sample ─────────────────────────────────\n"
                      << sample_text(model, args.prompt, stoi, itos, args.sample_len, args.temp, s_rng)
                      << "\n───────────────────────────────────────────\n";
        }
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << "\n";
        return 1;
    }
}
