#include <algorithm>
#include "server-d1a.h"

#include "json.h"
extern "C" {
#include "hash/sha256/sha256.h"
}

#include <array>
#include <cmath>
#include <cstring>
#include <fstream>
#include <stdexcept>

namespace {
constexpr const char * e2b_base = "google/gemma-4-E2B-it";
constexpr const char * e4b_base = "google/gemma-4-E4B-it";
constexpr const char * e2b_revision = "3e22461f65e89153144f8adb70e3b8c2cc9845a7";
constexpr const char * e4b_revision = "ee0ef6023621cff504d758262d4e04895a5af4a2";
constexpr int rank_head = 256;

std::string file_digest(const std::string & path) {
    std::ifstream file(path, std::ios::binary);
    if (!file) {
        throw std::runtime_error("cannot read bundle member " + path);
    }
    sha256_t hash;
    sha256_init(&hash);
    std::vector<unsigned char> buffer(1024 * 1024);
    while (file) {
        file.read(reinterpret_cast<char *>(buffer.data()), buffer.size());
        sha256_update(&hash, buffer.data(), file.gcount());
    }
    if (!file.eof()) {
        throw std::runtime_error("failed to hash " + path);
    }
    std::array<unsigned char, 32> digest;
    sha256_final(&hash, digest.data());
    const char digits[] = "0123456789abcdef";
    std::string result;
    for (auto byte : digest) {
        result += digits[byte >> 4];
        result += digits[byte & 15];
    }
    return result;
}
}

server_d1a_profile server_d1a_check_bundle(const std::string & config, const std::string & backbone,
                             const std::string & adapter, const std::string & head, const std::string & projector) {
    std::ifstream stream(config, std::ios::binary | std::ios::ate);
    if (!stream || stream.tellg() > 1024 * 1024) {
        throw std::runtime_error("missing or oversized decision config");
    }
    stream.seekg(0);
    const std::string text((std::istreambuf_iterator<char>(stream)), {});
    const auto spec = common_json::parse(text);
    if (spec.at("format") != "d1a-pointer-v1" ||
            !((spec.at("base_model") == e2b_base && spec.at("base_revision") == e2b_revision) ||
              (spec.at("base_model") == e4b_base && spec.at("base_revision") == e4b_revision)) ||
            spec.at("adapter_sha256") != file_digest(adapter) || spec.at("head_sha256") != file_digest(head)) {
        throw std::runtime_error("decision bundle configuration or fingerprint mismatch");
    }
    const auto & allowed = spec.at("backbone_sha256");
    if (!allowed.is_object() || !allowed.contains(file_digest(backbone))) {
        throw std::runtime_error("backbone SHA-256 is absent from the decision bundle");
    }
    if (!projector.empty()) {
        const auto & projectors = spec.at("projector_sha256");
        if (!projectors.is_object() || !projectors.contains(file_digest(projector))) {
            throw std::runtime_error("projector SHA-256 is absent from the decision bundle");
        }
    }
    const int width = spec.at("base_model") == e2b_base ? 1536 : 2560;
    const auto & pointer = spec.at("pointer");
    if (pointer.at("hidden_size") != width || pointer.at("projection_size") != rank_head ||
            spec.at("attention") != "causal") {
        throw std::runtime_error("incompatible D1A pointer or attention configuration");
    }
    return {width, pointer.at("temperature").get<float>()};
}

server_d1a_head::server_d1a_head(const std::string & path, int model_width) : width(model_width) {
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    if (!file || file.tellg() > std::streamoff(2 * (width + 1) * rank_head * sizeof(float) + 65536)) {
        throw std::runtime_error("missing or oversized D1A head");
    }
    ggml_context * ctx = nullptr;
    gguf_context_ptr meta(gguf_init_from_file(path.c_str(), {false, &ctx}));
    weights.reset(ctx);
    if (!meta || !weights || gguf_get_n_tensors(meta.get()) != 4) {
        throw std::runtime_error("invalid D1A head GGUF");
    }
    auto key = [&](const char * name, gguf_type expected) {
        const int64_t i = gguf_find_key(meta.get(), name);
        if (i < 0 || gguf_get_kv_type(meta.get(), i) != expected) {
            throw std::runtime_error(std::string("invalid head metadata: ") + name);
        }
        return i;
    };
    if (std::string(gguf_get_val_str(meta.get(), key("decision.type", GGUF_TYPE_STRING))) != "d1a-pointer-v1" ||
        std::string(gguf_get_val_str(meta.get(), key("decision.base", GGUF_TYPE_STRING))) != (width == 1536 ? e2b_base : e4b_base) ||
        std::string(gguf_get_val_str(meta.get(), key("decision.base_revision", GGUF_TYPE_STRING))) != (width == 1536 ? e2b_revision : e4b_revision)) {
        throw std::runtime_error("incompatible decision head");
    }
    temperature = gguf_get_val_f32(meta.get(), key("decision.temperature", GGUF_TYPE_FLOAT32));
    if (!std::isfinite(temperature) || temperature <= 0) {
        throw std::runtime_error("invalid head temperature");
    }
    for (const char * role : {"q", "k"}) {
        for (const bool matrix : {true, false}) {
            const auto name = std::string(role) + (matrix ? ".weight" : ".bias");
            auto * t = ggml_get_tensor(ctx, name.c_str());
            if (!t || t->type != GGML_TYPE_F32 || t->ne[0] != (matrix ? width : rank_head) ||
                    t->ne[1] != (matrix ? rank_head : 1) || t->ne[2] != 1 || t->ne[3] != 1) {
                throw std::runtime_error("invalid pointer tensor " + name);
            }
            const auto * data = ggml_get_data_f32(t);
            for (int64_t i = 0; i < ggml_nelements(t); ++i) {
                if (!std::isfinite(data[i])) {
                    throw std::runtime_error("nonfinite pointer tensor " + name);
                }
            }
        }
    }
    auto dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    cpu.reset(dev ? ggml_backend_dev_init(dev, nullptr) : nullptr);
    if (!cpu) {
        throw std::runtime_error("D1A pointer head requires a CPU backend");
    }
}

std::vector<float> server_d1a_head::score(const float * query, const std::vector<const float *> & options) const {
    if (!query || options.empty() || options.size() > 255) {
        throw std::runtime_error("invalid pointer readout rows");
    }
    // Inputs, two projected matrices, bias and dot-product outputs, plus graph metadata.
    const size_t bytes = 65536 + ggml_graph_overhead_custom(32, false) +
        sizeof(float) * (options.size() + 1) * (width + 2 * rank_head + 4);
    ggml_context_ptr ctx(ggml_init({bytes, nullptr, false}));
    if (!ctx) {
        throw std::bad_alloc();
    }
    auto project = [&](const char * role, ggml_tensor * rows) {
        auto tensor = [&](const char * suffix) {
            return ggml_get_tensor(weights.get(), (std::string(role) + suffix).c_str());
        };
        return ggml_add(ctx.get(), ggml_mul_mat(ctx.get(), tensor(".weight"), rows), tensor(".bias"));
    };
    auto * q = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, width);
    auto * k = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, width, options.size());
    std::memcpy(q->data, query, width * sizeof(float));
    for (size_t i = 0; i < options.size(); ++i) {
        std::memcpy(ggml_get_data_f32(k) + i * width, options[i], width * sizeof(float));
    }
    auto * scores = ggml_scale(ctx.get(), ggml_mul_mat(ctx.get(), project("k", k), project("q", q)),
                               1.0f / std::sqrt(float(rank_head)));
    auto * graph = ggml_new_graph_custom(ctx.get(), 32, false);
    ggml_build_forward_expand(graph, scores);
    if (ggml_backend_graph_compute(cpu.get(), graph) != GGML_STATUS_SUCCESS) {
        throw std::runtime_error("pointer head evaluation failed");
    }
    const float * data = ggml_get_data_f32(scores);
    if (!std::all_of(data, data + options.size(), [](float score) { return std::isfinite(score); })) {
        throw std::runtime_error("nonfinite D1A pointer score");
    }
    return {data, data + options.size()};
}
