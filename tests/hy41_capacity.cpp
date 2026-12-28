// Exercise the actual pinned HY4 KV allocator with two interleaved sequences.
// No model weights, GPU buffers, inference, or access to a running service.
#include "llama.h"
#include "llama-batch.h"
#include "llama-kv-cache-dsa-iswa.h"
#include <cstdlib>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <unistd.h>

static void need(bool ok, const char * reason) {
    if (!ok) throw std::runtime_error(reason);
}

int main(int argc, char ** argv) try {
    const auto * visible = std::getenv("CUDA_VISIBLE_DEVICES");
    need(argc == 3 && geteuid() == 1000 && visible && !visible[0], "Use UID1000, hidden GPUs, first shard and Engram");
    constexpr int window = 1048576, batch = 512, micro = 64;
    llama_backend_init();
    auto mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    mp.no_alloc = true;
    mp.load_mode = LLAMA_LOAD_MODE_NONE;
    const char * files[] = {argv[1], argv[2]};
    std::unique_ptr<llama_model, decltype(&llama_model_free)> model(
        llama_model_load_from_splits(files, 2, mp), llama_model_free);
    need(model && llama_model_n_ctx_train(model.get()) == window, "Wrong model geometry");
    auto cp = llama_context_default_params();
    cp.n_ctx = window * 2;
    cp.n_seq_max = 2;
    cp.n_batch = batch;
    cp.n_ubatch = micro;
    cp.kv_unified = true;
    // Match common_params (the server), not the C API's full-size SWA default.
    cp.swa_full = false;
    cp.op_offload = false;
    cp.type_k = cp.type_v = GGML_TYPE_Q8_0;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    std::unique_ptr<llama_context, decltype(&llama_free)> ctx(llama_init_from_model(model.get(), cp), llama_free);
    need(ctx && llama_n_ctx(ctx.get()) == 2*window, "Wrong pool");
    auto * mem = dynamic_cast<llama_kv_cache_dsa_iswa *>(llama_get_memory(ctx.get()));
    need(mem && mem->get_swa()->get_size() < 2*window, "Expected HY4 DSA + sliding-window memory");
    auto * mla = mem->get_dsa()->get_mla();
    auto * lid = mem->get_dsa()->get_lid();
    need(mla->get_size() == 2*window && lid->get_size() == 2*window, "Undersized full-attention caches");
    std::unique_ptr<llama_batch_ext, decltype(&llama_batch_ext_free)> b(llama_batch_ext_init(ctx.get()), llama_batch_ext_free);
    need(b && b->n_pos_per_embd == GGML_MROPE_SECTIONS, "Unexpected HY4 positions");
    llama_batch_allocr alloc(b->n_pos_per_embd);
    for (int first = 0; first < window; first += batch/2) {
        llama_batch_ext_clear(b.get());
        for (int s : {0, 1}) {
            for (int pos = first; pos < first + batch/2; ++pos) {
                const int i = llama_batch_ext_add_token(b.get(), s, 100 + s);
                const llama_pos coords[GGML_MROPE_SECTIONS] = {pos, pos, pos, 0};
                need(i >= 0 && llama_batch_ext_set_pos(b.get(), i, coords), "Bad position");
            }
        }
        need(alloc.init(*b, *llama_model_get_vocab(model.get()), false), "Batch rejected");
        auto plan = mem->init_batch(alloc, micro, false);
        need(plan && plan->get_status() == LLAMA_MEMORY_STATUS_SUCCESS, "Pool ran out of cells");
        do { need(plan->apply(), "Allocation failed"); } while (plan->next());
    }
    for (int s : {0, 1}) {
        need(mem->seq_pos_max(s) == window-1, "Short SWA history");
        for (auto * kv : {mla, lid}) {
            need(kv->seq_pos_min(s) == 0 && kv->seq_pos_max(s) == window-1, "Missing full history");
        }
    }
    need(mem->seq_rm(0, 0, -1), "Could not release first sequence");
    for (auto * kv : {mla, lid}) {
        need(kv->seq_pos_max(0) == -1 && kv->seq_pos_min(1) == 0 && kv->seq_pos_max(1) == window-1,
             "Releasing one sequence affected the other");
    }
    std::cout << "KV metadata: 2 x 1048576 positions in MLA and indexer, independent release passed\n";
    return 0;
} catch (const std::exception & e) {
    std::cerr << e.what() << '\n';
    return 1;
}
