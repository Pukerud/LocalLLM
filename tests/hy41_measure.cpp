// Link against the pinned llama.cpp build; never starts a listener or loads weights.
#include "arg.h"
#include "common.h"
#include "fit.h"
#include <iostream>
#include <unistd.h>

int main(int argc, char ** argv) try {
    if (geteuid() != 1000) return 1;
    common_init();
    common_params params;
    if (!common_params_parse(argc, argv, params, LLAMA_EXAMPLE_SERVER)) return 2;
    if (!params.kv_unified || params.n_parallel != 2 || params.kv_unified_per_slot != 1048576 ||
        params.n_ctx != params.n_parallel * params.kv_unified_per_slot || params.fit_params) return 3;
    llama_backend_init();
    auto model = common_model_params_to_llama(params);
    auto ctx = common_context_params_to_llama(params);
    uint32_t trained = 0, total = 0;
    const auto rows = common_fit_measure(params.model.get_paths(), &model, &ctx, &trained, &total, GGML_LOG_LEVEL_WARN);
    if (trained != 1048576 || total != 2097152 || ctx.n_seq_max != 2) return 4;
    std::cout << "trained=" << trained << " pool=" << total << " sequences=" << ctx.n_seq_max << "\n";
    for (const auto & r : rows) {
        std::cout << r.name << " MiB weights=" << (r.model >> 20) << " context=" << (r.context >> 20)
                  << " compute=" << (r.compute >> 20) << " total=" << ((r.model + r.context + r.compute) >> 20) << "\n";
    }
    llama_backend_free();
    return 0;
} catch (const std::exception & e) {
    std::cerr << e.what() << '\n';
    return 5;
}
