#include "server-decision.h"
#include "common.h"

#include <fstream>
#include <iostream>
#include <stdexcept>

// Check the exact causal rows against fixtures produced by the original D1A encoder.
int main(int argc, char ** argv) {
    if (argc != 4) {
        std::cerr << "usage: test-d1a-encoding MODEL.gguf HEAD.gguf reference-rows.jsonl\n";
        return 2;
    }
    common_init();
    llama_backend_init();
    auto params = llama_model_default_params();
    params.n_gpu_layers = 0;
    llama_model_ptr model(llama_model_load_from_file(argv[1], params));
    if (!model) { return 1; }
    server_decision_context decision;
    decision.init_d1a(model.get(), argv[2]);
    std::ifstream cases(argv[3]);
    if (!cases) { return 1; }
    std::string line;
    size_t rows = 0;
    while (std::getline(cases, line)) {
        const auto example = json::parse(line);
        const auto & body = example.at("request");
        const auto questions = decision.parse_questions(body, false);
        std::vector<raw_buffer> files;
        const auto state = decision.prepare_state(decision.parse_state(body, files));
        for (const auto & q : questions) {
            server_task task(SERVER_TASK_TYPE_DECISION);
            decision.fill_task(state, questions, q, 0, files, nullptr, {}, task);
            const auto & expected = example.at("expected").at(q.id);
            if (task.tokens.get_tokens() != expected.at("ids").get<llama_tokens>() ||
                task.decision.markers != expected.at("markers").get<decltype(task.decision.markers)>() ||
                task.decision.pointer != expected.at("pointer").get<decltype(task.decision.pointer)>()) {
                const auto & actual = task.tokens.get_tokens();
                const auto ids = expected.at("ids").get<llama_tokens>();
                size_t i = 0;
                while (i < actual.size() && i < ids.size() && actual[i] == ids[i]) { ++i; }
                std::cerr << example.at("id").get<std::string>() << " question " << q.id << " mismatch at token " << i
                          << " (actual length " << actual.size() << ", expected " << ids.size() << ")\n";
                return 1;
            }
            ++rows;
        }
    }
    std::cout << json{{"matching_causal_rows", rows}}.dump() << std::endl;
    return rows == 0;
}
