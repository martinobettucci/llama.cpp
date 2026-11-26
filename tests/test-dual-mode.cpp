#include "server-context.h"
#include "arg.h"
#include "fit.h"
#include "hash/hash.h"
#include "../src/llama-model.h"

#include <algorithm>
#include <chrono>
#include <fstream>
#include <map>
#include <tuple>

#include <cmath>
#include <future>
#include <iostream>
#include <stdexcept>
#include <thread>

static json invoke(const server_http_context::handler_t & handler, const json & body) {
    const std::function<bool()> stop = [] { return false; };
    const server_http_req req = {{}, {}, "", "", body.dump(), {}, stop};
    auto result = handler(req);
    if (result->status != 200) {
        throw std::runtime_error(result->data);
    }
    return json::parse(result->data);
}

static void require(bool value, const char * msg) {
    if (!value) { throw std::runtime_error(msg); }
}

using tensor_location = std::tuple<const void *, const void *, size_t>;

static std::vector<tensor_location> allocations(const llama_model * model) {
    std::vector<tensor_location> result;
    for (const auto & entry : model->tensors_by_name) {
        const auto * t = entry.second;
        result.emplace_back(t->buffer, t->data, ggml_nbytes(t));
    }
    require(!result.empty(), "backbone has no tensor allocations");
    return result;
}

static void memory_report(const llama_context * ctx, const std::string & phase) {
    auto rows = json::array();
    for (const auto & r : common_memory_breakdown_rows(ctx)) {
        rows.push_back(json{{"backend", r.name}, {"model_bytes", r.model}, {"context_bytes", r.context},
                            {"compute_bytes", r.compute}});
    }
    std::cout << json{{"phase", phase}, {"backend_memory", rows}}.dump() << std::endl;
}

static std::string logits_fingerprint(llama_context * ctx) {
    llama_memory_clear(llama_get_memory(ctx), true);
    auto tokens = common_tokenize(ctx, "A client has requested a refund.", true, false);
    auto batch = llama_batch_get_one(tokens.data(), tokens.size());
    require(llama_decode(ctx, batch) == 0, "logit probe prefill failed");
    const float * logits = llama_get_logits_ith(ctx, -1);
    require(logits != nullptr, "logit probe has no vocabulary output");
    const size_t n = llama_vocab_n_tokens(llama_model_get_vocab(llama_get_model(ctx)));
    const auto digest = hash_sha256_hex(logits, n * sizeof(float));
    llama_memory_clear(llama_get_memory(ctx), true);
    return digest;
}

int main(int argc, char ** argv) {
    const bool hybrid = std::any_of(argv + 1, argv + argc, [](const char * arg) {
        return std::string(arg) == "--decision-head";
    });
    std::string cases;
    if (argc >= 3 && std::string(argv[1]) == "--cases") {
        cases = argv[2];
        argv[2] = argv[0];
        argv += 2;
        argc -= 2;
    }
    common_params params;
    if (!common_params_parse(argc, argv, params, LLAMA_EXAMPLE_SERVER)) {
        return 1;
    }
    common_init();
    llama_backend_init();
    server_context ctx;
    server_routes routes(params, ctx);
    if (!ctx.load_model(params)) { return 1; }
    routes.update_meta(ctx);
    auto model = llama_get_model(ctx.get_llama_context());
    const auto locations = allocations(model);
    memory_report(ctx.get_llama_context(), "after_load");
    const auto initial_logits = logits_fingerprint(ctx.get_llama_context());
    auto loop = std::thread([&] { ctx.start_loop(); });
    int status = 0;
    try {
        json chat = json::parse(R"({"messages":[{"role":"user","content":"Reply with the word blue."}],
            "temperature":0,"max_tokens":4,"seed":42,"logprobs":true})");
        auto generate = [&] { return invoke(routes.post_chat_completions, chat).at("choices").at(0); };
        json first = generate();
        std::cout << json{{"chat", first}}.dump() << std::endl;
        if (hybrid) {
            json questions = json::parse(R"({
                "team":{"type":"choice","instructions":"Which team should handle this?",
                    "criteria":{"billing":"payments","technical":"technical problems"}},
                "refund":{"type":"noul","instructions":"Does the customer want a refund?"},
                "priority":{"type":"score","instructions":"How urgent is this?","criteria":["low","medium","high"]}
            })");
            json request = {{"state", "I was charged twice. Please refund the second payment."}, {"questions", questions}};
            auto decide = [&](const json & input) {
                const auto result = invoke(routes.post_systemone, input);
                require(result.at("usage").at("output_tokens") == 0, "decision generated tokens");
                return result.at("answers");
            };
            const auto answers = decide(request);
            std::cout << json{{"answers", answers}}.dump() << std::endl;
            for (const auto & item : questions.items()) {
                auto single = request;
                single["questions"] = {{item.key(), item.value()}};
                auto answer = decide(single).at(item.key());
                if (item.key() == "refund") {
                    require(std::abs(answer.at("noul").get<double>() - answers.at("refund").at("noul").get<double>()) < 0.001, "grouped noul differs");
                } else {
                    double total = 0;
                    for (const auto & p : answer.at("probabilities").items()) {
                        double value = p.value().get<double>();
                        require(std::abs(value - answers.at(item.key()).at("probabilities").at(p.key()).get<double>()) < 0.001, "grouped probabilities differ");
                        total += value;
                    }
                    require(std::abs(total - 1) < 1e-6, "probabilities do not sum to one");
                }
            }
            if (!cases.empty()) {
                std::ifstream stream(cases);
                require(stream.good(), "cannot open cases file");
                std::string line;
                while (std::getline(stream, line)) {
                    const json item = json::parse(line);
                    auto start = std::chrono::steady_clock::now();
                    auto response = invoke(routes.post_systemone, item.at("request"));
                    std::chrono::duration<double> elapsed = std::chrono::steady_clock::now() - start;
                    std::cout << json{{"case_id", item.at("id")}, {"seconds", elapsed.count()},
                                      {"response", response}}.dump() << std::endl;
                }
            }
            auto mixed = std::async(std::launch::async, [&] { return decide(request); });
            require(generate().at("message") == first.at("message"), "generation changed between modes");
            require(mixed.get().at("team").at("choice") == answers.at("team").at("choice"), "mixed decision changed");
            // Leave the scheduler in generative mode before inspecting the full vocabulary.
            require(generate().at("message") == first.at("message"), "final chat differs");
        }
    } catch (const std::exception & e) {
        std::cerr << e.what() << std::endl;
        status = 1;
    }
    ctx.terminate();
    loop.join();
    require(llama_get_model(ctx.get_llama_context()) == model, "model reloaded");
    require(allocations(model) == locations, "backbone tensor allocations changed");
    memory_report(ctx.get_llama_context(), "after_requests");
    if (status == 0) {
        const auto final_logits = logits_fingerprint(ctx.get_llama_context());
        std::cout << json{{"logits_sha256_before", initial_logits}, {"logits_sha256_after", final_logits}}.dump() << std::endl;
        require(initial_logits == final_logits, "full vocabulary logits changed after mode switches");
    }
    std::cout << json{{"stable_tensor_allocations", locations.size()}}.dump() << std::endl;
    return status;
}
