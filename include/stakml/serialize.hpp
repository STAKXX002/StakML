#pragma once
#include "nn.hpp"
#include "optim.hpp"
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

// ─────────────────────────────────────────────────────────────────────────────
// serialize.hpp — Model & Training Checkpoint Saving and Loading
// ─────────────────────────────────────────────────────────────────────────────

namespace stakml {
namespace serialize {

namespace detail {
constexpr uint32_t kParamsMagic     = 0x4D4B5453u; // "STKM"
constexpr uint32_t kCheckpointMagic = 0x504B4353u; // "SCKP"
constexpr uint32_t kFormatVersion   = 1u;

inline void write_u32(std::ofstream& out, uint32_t v) {
    out.write(reinterpret_cast<const char*>(&v), sizeof(v));
}

inline void write_u64(std::ofstream& out, uint64_t v) {
    out.write(reinterpret_cast<const char*>(&v), sizeof(v));
}

inline uint32_t read_u32(std::ifstream& in, const std::string& ctx) {
    uint32_t v = 0;
    in.read(reinterpret_cast<char*>(&v), sizeof(v));
    if (!in) throw std::runtime_error(ctx + ": failed reading u32");
    return v;
}

inline uint64_t read_u64(std::ifstream& in, const std::string& ctx) {
    uint64_t v = 0;
    in.read(reinterpret_cast<char*>(&v), sizeof(v));
    if (!in) throw std::runtime_error(ctx + ": failed reading u64");
    return v;
}

inline void finish_atomic_write(std::ofstream& out,
                                const std::string& tmp_path,
                                const std::string& final_path) {
    out.flush();
    bool ok = out.good();
    out.close();
    if (!ok || !out.good()) {
        std::remove(tmp_path.c_str());
        throw std::runtime_error("Failed writing checkpoint: " + final_path);
    }
    if (std::rename(tmp_path.c_str(), final_path.c_str()) != 0) {
        std::remove(tmp_path.c_str());
        throw std::runtime_error("Failed renaming temp checkpoint to: " + final_path);
    }
}
} // namespace detail

// ── Legacy Sequential helpers (unchanged raw format) ─────────────────────────
inline void save_model(const nn::Sequential& model, const std::string& filepath) {
    std::ofstream out(filepath, std::ios::binary);
    if (!out) {
        throw std::runtime_error("Failed to open file for saving: " + filepath);
    }

    auto params = model.parameters();
    for (const auto& p : params) {
        out.write(reinterpret_cast<const char*>(p->raw_ptr()), p->num_elements() * sizeof(float));
    }
}

inline void load_model(nn::Sequential& model, const std::string& filepath) {
    std::ifstream in(filepath, std::ios::binary);
    if (!in) {
        throw std::runtime_error("Failed to open file for loading: " + filepath);
    }

    auto params = model.parameters();
    for (auto& p : params) {
        in.read(reinterpret_cast<char*>(p->raw_ptr()), p->num_elements() * sizeof(float));
    }
}

// ── Generic validated, atomic parameter save/load ────────────────────────────
inline void save_params(const std::vector<std::shared_ptr<Tensor>>& params,
                        const std::string& filepath) {
    const std::string tmp_path = filepath + ".tmp";
    std::ofstream out(tmp_path, std::ios::binary | std::ios::trunc);
    if (!out)
        throw std::runtime_error("Failed to open temp file for saving: " + tmp_path);

    detail::write_u32(out, detail::kParamsMagic);
    detail::write_u32(out, detail::kFormatVersion);
    detail::write_u64(out, static_cast<uint64_t>(params.size()));
    for (const auto& p : params) {
        uint64_t n = static_cast<uint64_t>(p->num_elements());
        detail::write_u64(out, n);
        out.write(reinterpret_cast<const char*>(p->raw_ptr()),
                  static_cast<std::streamsize>(n * sizeof(float)));
    }
    detail::finish_atomic_write(out, tmp_path, filepath);
}

inline void load_params(const std::vector<std::shared_ptr<Tensor>>& params,
                        const std::string& filepath) {
    std::ifstream in(filepath, std::ios::binary);
    if (!in)
        throw std::runtime_error("Failed to open file for loading: " + filepath);

    const std::string ctx = "load_params(" + filepath + ")";
    uint32_t magic = detail::read_u32(in, ctx);
    uint32_t ver   = detail::read_u32(in, ctx);
    if (magic != detail::kParamsMagic || ver != detail::kFormatVersion)
        throw std::runtime_error(ctx + ": invalid header or version");

    uint64_t count = detail::read_u64(in, ctx);
    if (count != params.size())
        throw std::runtime_error(ctx + ": parameter count mismatch");

    for (size_t i = 0; i < params.size(); ++i) {
        uint64_t n = detail::read_u64(in, ctx);
        if (n != params[i]->num_elements())
            throw std::runtime_error(ctx + ": parameter size mismatch at index " + std::to_string(i));
        in.read(reinterpret_cast<char*>(params[i]->raw_ptr()),
                static_cast<std::streamsize>(n * sizeof(float)));
        if (!in)
            throw std::runtime_error(ctx + ": truncated parameter data at index " + std::to_string(i));
    }
}

// ── Atomic full training checkpoint (params + Adam m/v/t + step count) ───────
inline void save_checkpoint(const std::vector<std::shared_ptr<Tensor>>& params,
                            const optim::Adam& opt,
                            size_t step,
                            const std::string& filepath) {
    if (opt.m_.size() != params.size() || opt.v_.size() != params.size())
        throw std::runtime_error("save_checkpoint: optimizer buffer count mismatch");

    const std::string tmp_path = filepath + ".tmp";
    std::ofstream out(tmp_path, std::ios::binary | std::ios::trunc);
    if (!out)
        throw std::runtime_error("Failed to open temp checkpoint for saving: " + tmp_path);

    detail::write_u32(out, detail::kCheckpointMagic);
    detail::write_u32(out, detail::kFormatVersion);
    detail::write_u64(out, static_cast<uint64_t>(step));
    detail::write_u64(out, static_cast<uint64_t>(opt.t_));
    detail::write_u64(out, static_cast<uint64_t>(params.size()));

    for (size_t i = 0; i < params.size(); ++i) {
        uint64_t n = static_cast<uint64_t>(params[i]->num_elements());
        if (opt.m_[i].size() != n || opt.v_[i].size() != n)
            throw std::runtime_error("save_checkpoint: Adam state size mismatch at index " + std::to_string(i));
        detail::write_u64(out, n);
        std::streamsize bytes = static_cast<std::streamsize>(n * sizeof(float));
        out.write(reinterpret_cast<const char*>(params[i]->raw_ptr()), bytes);
        out.write(reinterpret_cast<const char*>(opt.m_[i].data()), bytes);
        out.write(reinterpret_cast<const char*>(opt.v_[i].data()), bytes);
    }
    detail::finish_atomic_write(out, tmp_path, filepath);
}

inline size_t load_checkpoint(const std::vector<std::shared_ptr<Tensor>>& params,
                              optim::Adam& opt,
                              const std::string& filepath) {
    if (opt.m_.size() != params.size() || opt.v_.size() != params.size())
        throw std::runtime_error("load_checkpoint: optimizer buffer count mismatch");

    std::ifstream in(filepath, std::ios::binary);
    if (!in)
        throw std::runtime_error("Failed to open checkpoint for loading: " + filepath);

    const std::string ctx = "load_checkpoint(" + filepath + ")";
    uint32_t magic = detail::read_u32(in, ctx);
    uint32_t ver   = detail::read_u32(in, ctx);
    if (magic != detail::kCheckpointMagic || ver != detail::kFormatVersion)
        throw std::runtime_error(ctx + ": invalid checkpoint header or version");

    uint64_t step   = detail::read_u64(in, ctx);
    uint64_t adam_t = detail::read_u64(in, ctx);
    uint64_t count  = detail::read_u64(in, ctx);
    if (count != params.size())
        throw std::runtime_error(ctx + ": parameter count mismatch");

    for (size_t i = 0; i < params.size(); ++i) {
        uint64_t n = detail::read_u64(in, ctx);
        if (n != params[i]->num_elements() || opt.m_[i].size() != n || opt.v_[i].size() != n)
            throw std::runtime_error(ctx + ": parameter/Adam size mismatch at index " + std::to_string(i));
        std::streamsize bytes = static_cast<std::streamsize>(n * sizeof(float));
        in.read(reinterpret_cast<char*>(params[i]->raw_ptr()), bytes);
        in.read(reinterpret_cast<char*>(opt.m_[i].data()), bytes);
        in.read(reinterpret_cast<char*>(opt.v_[i].data()), bytes);
        if (!in)
            throw std::runtime_error(ctx + ": truncated checkpoint data at index " + std::to_string(i));
    }

    opt.t_ = static_cast<size_t>(adam_t);
    return static_cast<size_t>(step);
}

// ── Convenience overloads for nn::GPT ────────────────────────────────────────
inline void save_model(const nn::GPT& model, const std::string& filepath) {
    save_params(model.parameters(), filepath);
}

inline void load_model(nn::GPT& model, const std::string& filepath) {
    load_params(model.parameters(), filepath);
}

} // namespace serialize
} // namespace stakml
