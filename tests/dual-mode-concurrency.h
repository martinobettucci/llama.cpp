#pragma once

// Exercise cancellation at the stream boundary, then enqueue distinct chat and decision requests together.
static void stress_routes(server_routes & routes, size_t pairs) {
    json chat = {{"messages", json::array({{{"role", "user"}, {"content", "List the integers from one to one hundred."}}})},
                 {"max_tokens", 96}, {"temperature", 0}, {"stream", true}};
    bool stopped = false;
    const std::function<bool()> stop = [&] { return stopped; };
    const server_http_req request = {{}, {}, "", "", chat.dump(), {}, stop};
    {
        auto stream = routes.post_chat_completions(request);
        require(stream->status == 200 && stream->is_stream(), "failed to open cancellable chat stream");
        std::string chunk;
        require(stream->next(chunk), "chat stream ended before cancellation");
        stopped = true;
        require(!stream->next(chunk), "chat stream continued after cancellation");
    }

    const auto ask = [&](bool yes) {
        return json{{"state", yes ? "The customer explicitly requests a refund." : "The customer explicitly refuses a refund."},
                    {"questions", {{"q", {{"type", "noul"}, {"instructions", "Does the customer want a refund?"}}}}}};
    };
    auto probability = [&](bool yes) {
        const auto result = invoke(routes.post_systemone, ask(yes));
        require(result.at("usage").at("output_tokens") == 0, "decision generated tokens during stress");
        return result.at("answers").at("q").at("noul").get<double>();
    };
    auto reply = [&](bool blue) {
        json body = {{"messages", json::array({{{"role", "user"}, {"content", blue ? "Reply with the word blue." : "Reply with the word green."}}})},
                     {"max_tokens", 6}, {"temperature", 0}, {"seed", 42}};
        return invoke(routes.post_chat_completions, body).at("choices").at(0).at("message");
    };
    const double baseline[] = {probability(false), probability(true)};
    const json messages[] = {reply(false), reply(true)};
    require(baseline[1] - baseline[0] > .5, "stress decision controls lack separation");
    require(messages[0] != messages[1], "stress chat controls lack separation");
    std::vector<std::future<void>> workers;
    std::promise<void> start;
    auto ready = start.get_future().share();
    for (size_t i = 0; i < pairs; ++i) {
        const bool variant = i % 2;
        workers.push_back(std::async(std::launch::async, [&, variant] {
            ready.wait();
            require(std::abs(probability(variant)-baseline[variant]) < .001, "mixed decision differs from isolated control");
        }));
        workers.push_back(std::async(std::launch::async, [&, variant] {
            ready.wait();
            require(reply(variant) == messages[variant], "mixed chat differs from isolated control");
        }));
    }
    start.set_value();
    for (auto & worker : workers) { worker.get(); }
    std::cout << json{{"cancelled_streams", 1}, {"completed_mixed_requests", 2*pairs}}.dump() << std::endl;
}
