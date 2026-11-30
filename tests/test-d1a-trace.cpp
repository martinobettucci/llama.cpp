#include "arg.h"
#include "fit.h"
#include "hash/hash.h"
#include "common.h"
#include "server-decision.h"
#include "../src/llama-ext.h"
#include "ggml-backend.h"

#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <stdexcept>

struct layer_trace {
    std::vector<int32_t> positions;
    std::map<std::string, std::vector<float>> tensors;
    int width = 0;
    bool invalid = false;
};

static bool record_layer(ggml_tensor * tensor, bool ask, void * data) {
    const std::string name = ggml_get_name(tensor);
    if (name.rfind("l_out-", 0) != 0) { return false; }
    if (ask) { return true; }
    auto & trace = *static_cast<layer_trace *>(data);
    if (tensor->type != GGML_TYPE_F32 || tensor->ne[0] != trace.width ||
            trace.positions.back() >= tensor->ne[1] || trace.tensors.count(name)) {
        trace.invalid = true;
        return false;
    }
    auto & rows = trace.tensors[name];
    rows.resize(trace.positions.size() * tensor->ne[0]);
    for (size_t i = 0; i < trace.positions.size(); ++i) {
        ggml_backend_tensor_get(tensor, rows.data() + i * tensor->ne[0],
                                trace.positions[i] * tensor->nb[1], tensor->ne[0] * sizeof(float));
    }
    return true;
}

static std::string probe_chat(llama_context * ctx) {
    llama_memory_clear(llama_get_memory(ctx), true);
    auto tokens = common_tokenize(ctx, "A client has requested a refund.", true, false);
    if (llama_decode(ctx, llama_batch_get_one(tokens.data(), tokens.size()))) {
        throw std::runtime_error("isolated chat prefill failed");
    }
    auto n = llama_vocab_n_tokens(llama_model_get_vocab(llama_get_model(ctx)));
    return hash_sha256_hex(llama_get_logits_ith(ctx, -1), n*sizeof(float));
}

static json context_memory(llama_context * ctx) {
    json result = json::array();
    for (const auto & r : common_memory_breakdown_rows(ctx)) {
        result.push_back(json{{"backend", r.name}, {"model_bytes", r.model},
                              {"context_bytes", r.context}, {"compute_bytes", r.compute}});
    }
    return result;
}

int main(int argc, char ** argv) {
    const bool two_contexts = argc >= 2 && std::string(argv[1]) == "--two-contexts";
    if (two_contexts) {
        argv[1] = argv[0];
        ++argv;
        --argc;
    }
    if (argc < 6) {
        std::cerr << "usage: test-d1a-trace [--two-contexts] REFERENCE-ROWS.jsonl OUTPUT-DIR HEAD.gguf -m MODEL --lora ADAPTER\n";
        return 2;
    }
    std::ifstream fixtures(argv[1]);
    const std::filesystem::path output(argv[2]);
    const std::string head = argv[3];
    argv[3] = argv[0];
    common_init();
    common_params params;
    if (!common_params_parse(argc - 3, argv + 3, params, LLAMA_EXAMPLE_SERVER) || params.lora_adapters.size() != 1) {
        return 2;
    }
    std::string first;
    if (!std::getline(fixtures, first)) { return 1; }
    const json fixture = json::parse(first);
    const auto & expected = fixture.at("expected");
    if (expected.size() != 1) { throw std::invalid_argument("trace requires one question"); }
    const auto & row = expected.begin().value();
    const auto ids = row.at("ids").get<llama_tokens>();
    layer_trace trace;
    trace.positions = row.at("markers").get<std::vector<int32_t>>();
    trace.positions.push_back(row.at("pointer").get<int32_t>());
    if (trace.positions.size() < 2 || trace.positions.front() < 0 ||
            !std::is_sorted(trace.positions.begin(), trace.positions.end()) || trace.positions.back() >= (int32_t) ids.size() ||
            ids.size() > (size_t) params.n_ubatch || ids.size() > (size_t) params.n_batch) {
        throw std::invalid_argument("trace must fit one microbatch with valid marker positions");
    }
    params.warmup = false;
    params.cb_eval = record_layer;
    params.cb_eval_user_data = &trace;
    params.pooling_type = LLAMA_POOLING_TYPE_NONE;
    llama_backend_init();
    auto runtime = common_init_from_params(params);
    auto * ctx = runtime->context();
    if (!ctx) { return 1; }
    trace.width = llama_model_n_embd(runtime->model());
    llama_context_ptr chat;
    std::string initial_chat;
    if (two_contexts) {
        auto settings = common_context_params_to_llama(params);
        settings.cb_eval = nullptr;
        settings.cb_eval_user_data = nullptr;
        chat.reset(llama_init_from_model(runtime->model(), settings));
        if (!chat || llama_get_model(chat.get()) != llama_get_model(ctx)) {
            throw std::runtime_error("failed to attach a separate chat context to the original backbone");
        }
        initial_chat = probe_chat(chat.get());
    }
    server_decision_context decision;
    decision.init_d1a(runtime->model(), head);
    llama_set_embeddings_only(ctx);
    common_batch batch(ctx);
    for (size_t i = 0; i < ids.size(); ++i) { batch.add(ids[i], i, 0, true); }
    if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get()) != 0) { return 1; }
    llama_synchronize(ctx);
    if (trace.invalid || trace.tensors.size() != (size_t) llama_model_n_layer(runtime->model())) {
        throw std::runtime_error("missing or invalid residual trace");
    }
    auto & final_rows = trace.tensors["result_norm"];
    std::vector<const float *> options;
    for (auto pos : trace.positions) {
        const float * v = llama_get_embeddings_ith(ctx, pos);
        if (!v) { throw std::runtime_error("missing output embedding"); }
        final_rows.insert(final_rows.end(), v, v + trace.width);
        options.push_back(v);
    }
    const auto * query = options.back();
    options.pop_back();
    const auto scores = decision.d1a->score(query, options);
    const auto questions = decision.parse_questions(fixture.at("request"), false);
    auto answer = decision.format_answer(questions.front(), {scores});
    std::filesystem::create_directories(output);
    for (const auto & tensor : trace.tensors) {
        std::ofstream stream(output / (tensor.first + ".f32"), std::ios::binary);
        stream.write(reinterpret_cast<const char *>(tensor.second.data()), tensor.second.size()*sizeof(float));
        if (!stream) { throw std::runtime_error("cannot write tensor"); }
    }
    std::ofstream meta(output / "trace.json");
    json summary = {{"case_id", fixture.at("id")}, {"ids", ids}, {"positions", trace.positions},
                    {"width", trace.width}, {"layers", llama_model_n_layer(runtime->model())}, {"scores", scores},
                    {"temperature", decision.d1a->temperature}, {"answer", answer},
                    {"decision_context", context_memory(ctx)}};
    if (chat) {
        const auto final_chat = probe_chat(chat.get());
        if (initial_chat != final_chat) { throw std::runtime_error("decision affected isolated chat context"); }
        summary["chat_context"] = context_memory(chat.get());
        summary["separate_chat_logits_sha256"] = final_chat;
    }
    meta << summary.dump() << std::endl;
    return meta ? 0 : 1;
}
