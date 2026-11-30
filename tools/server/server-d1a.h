#pragma once

#include "ggml-cpp.h"

#include <string>
#include <vector>

struct server_d1a_profile {
    int width;
    float temperature;
};

server_d1a_profile server_d1a_check_bundle(const std::string & config, const std::string & backbone,
                             const std::string & adapter, const std::string & head,
                             const std::string & projector = {});

// D1A E2B-it and E4B-it, F32 pointer readout from post-final-norm hidden states.
struct server_d1a_head {
    ggml_context_ptr weights;
    ggml_backend_ptr cpu;
    const int width;
    float temperature = 1.0f;

    server_d1a_head(const std::string & path, int model_width);
    std::vector<float> score(const float * query, const std::vector<const float *> & options) const;
};
