#pragma once

// Include after invoke() and require() in the model-backed server test.
static void check_chat_contracts(server_routes & routes) {
    const auto raw = invoke(routes.post_completions_oai, json::parse(
            R"({"prompt":"The capital of France is","temperature":0,"max_tokens":5})"));
    require(!raw.at("choices").at(0).at("text").get<std::string>().empty(), "empty completion");

    const auto structured = invoke(routes.post_chat_completions, json::parse(R"({
        "messages":[{"role":"user","content":"Reply with the JSON object containing status equal to ok."}],
        "temperature":0,"max_tokens":96,
        "response_format":{"type":"json_schema","json_schema":{"name":"result","schema":{
            "type":"object","properties":{"status":{"type":"string","enum":["ok"]}},
            "required":["status"],"additionalProperties":false}}}
    })"));
    auto payload = json::parse(structured.at("choices").at(0).at("message").at("content").get<std::string>());
    require(payload.at("status") == "ok", "structured output violates schema");

    const auto tool = invoke(routes.post_chat_completions, json::parse(R"({
        "messages":[{"role":"user","content":"Use the lookup tool for order 18."}],
        "temperature":0,"max_tokens":128,"tool_choice":"required",
        "tools":[{"type":"function","function":{"name":"lookup","description":"Find an order",
            "parameters":{"type":"object","properties":{"order":{"type":"integer"}},"required":["order"]}}}]
    })"));
    const auto call = tool.at("choices").at(0).at("message").at("tool_calls").at(0).at("function");
    require(call.at("name") == "lookup", "wrong tool");
    require(json::parse(call.at("arguments").get<std::string>()).at("order") == 18, "wrong tool arguments");
}

static void benchmark_chat(server_routes & routes, size_t repetitions) {
    json body = json::parse(R"({"messages":[{"role":"user","content":"List the planets and describe each in one sentence."}],
        "temperature":0,"max_tokens":32,"seed":42,"cache_prompt":false,"stream":true})");
    const std::function<bool()> stop = [] { return false; };
    const server_http_req req = {{}, {}, "", "", body.dump(), {}, stop};
    for (size_t i = 0; i <= repetitions; ++i) {
        auto start = std::chrono::steady_clock::now();
        auto elapsed = [&] { return std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count(); };
        auto result = routes.post_chat_completions(req);
        require(result->status == 200 && result->is_stream(), "stream request failed");
        double ttft = 0;
        json timings;
        auto consume = [&](const std::string & data) {
            std::istringstream lines(data);
            std::string line;
            while (std::getline(lines, line)) {
                if (line.rfind("data: ", 0) != 0 || line.find("[DONE]") != std::string::npos) {
                    continue;
                }
                const auto event = json::parse(line.substr(6));
                if (event.contains("timings")) { timings = event.at("timings"); }
                for (const auto & choice : event.at("choices")) {
                    const auto & delta = choice.at("delta");
                    for (const char * key : {"content", "reasoning_content"}) {
                        if (!ttft && delta.contains(key) && delta.at(key).is_string() &&
                                !delta.at(key).get<std::string>().empty()) { ttft = elapsed(); }
                    }
                }
            }
        };
        std::string next;
        while (result->next(next)) {
            consume(next);
            next.clear();
        }
        consume(next);
        require(ttft > 0 && !timings.is_null(), "missing stream timing");
        if (i > 0) {
            std::cout << json{{"chat_run", i}, {"ttft_s", ttft}, {"total_s", elapsed()}, {"timings", timings}}.dump() << std::endl;
        }
    }
}
