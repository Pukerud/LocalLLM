// Build against the pinned llama.cpp tree. Model geometry and template only; real CPU vision.
#include "llama.h"
#include "chat.h"
#include "mtmd.h"
#include <algorithm>
#include <cmath>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <vector>

static void check(bool ok, const char * reason) {
    if (!ok) throw std::runtime_error(reason);
}

static std::vector<float> embed(mtmd_context * vision, int channel) {
    constexpr unsigned side = 112;
    std::vector<unsigned char> pixels(side * side * 3, 0);
    for (size_t i = 0; i < pixels.size(); i += 3) pixels[i + channel] = 255;
    std::unique_ptr<mtmd_bitmap, decltype(&mtmd_bitmap_free)> bmp(mtmd_bitmap_init(side, side, pixels.data()), mtmd_bitmap_free);
    check(bmp != nullptr, "bitmap");
    const mtmd_bitmap * input = bmp.get();
    auto prompt = std::string(mtmd_default_marker());
    const mtmd_input_text text{prompt.c_str(), prompt.size(), true, true};
    std::unique_ptr<mtmd_input_chunks, decltype(&mtmd_input_chunks_free)> chunks(mtmd_input_chunks_init(), mtmd_input_chunks_free);
    check(mtmd_tokenize(vision, chunks.get(), &text, &input, 1) == 0, "image preprocessing");
    for (size_t i = 0; i < mtmd_input_chunks_size(chunks.get()); ++i) {
        const auto * chunk = mtmd_input_chunks_get(chunks.get(), i);
        if (mtmd_input_chunk_get_type(chunk) != MTMD_INPUT_CHUNK_TYPE_IMAGE) continue;
        const size_t count = mtmd_input_chunk_get_n_tokens(chunk);
        check(count > 0 && count <= 256, "image token bound");
        check(mtmd_encode_chunk(vision, chunk) == 0, "Glimmer encode");
        auto * data = mtmd_get_output_embd(vision);
        check(data && std::all_of(data, data + count * 6656, [](float v) { return std::isfinite(v); }), "non-finite vision output");
        std::cout << "finite image tokens: " << count << " x 6656\n";
        return {data, data + count * 6656};
    }
    throw std::runtime_error("image missing");
}

int main(int argc, char ** argv) try {
    check(argc == 4, "target, projector and assistant required");
    llama_backend_init();
    auto params = llama_model_default_params();
    params.n_gpu_layers = 0;
    params.no_alloc = true;
    params.load_mode = LLAMA_LOAD_MODE_NONE;
    using Model = std::unique_ptr<llama_model, decltype(&llama_model_free)>;
    Model model(llama_model_load_from_file(argv[1], params), llama_model_free);
    check(model && llama_model_n_ctx_train(model.get()) == 1048576 && llama_model_n_embd_inp(model.get()) == 6656 &&
          llama_model_n_layer(model.get()) == 52 && llama_model_n_swa(model.get()) == 2048, "Glimmer geometry");
    const auto * vocab = llama_model_get_vocab(model.get());
    check(llama_vocab_n_tokens(vocab) == 202048 && llama_vocab_eot(vocab) == 200008, "vocabulary");
    Model draft(llama_model_load_from_file(argv[3], params), llama_model_free);
    check(draft && llama_model_dflash_variant(draft.get()) == LLAMA_DFLASH_VARIANT_DFLASH2 &&
          llama_model_n_layer(draft.get()) == 5 && llama_model_n_swa(draft.get()) == 2048, "DFlash2 geometry");
    const auto tmpls = common_chat_templates_init(model.get(), "");
    common_chat_templates_inputs in;
    common_chat_msg user;
    user.role = "user";
    user.content = "Use get_status for city Rome";
    in.messages.push_back(user);
    in.tools.push_back({"get_status", "Synthetic status lookup", R"({"type":"object","properties":{"city":{"type":"string"}},"required":["city"]})"});
    in.reasoning_format = COMMON_REASONING_FORMAT_DEEPSEEK;
    const auto tpl = common_chat_templates_apply(tmpls.get(), in);
    const auto rendered = tpl.prompt.str();
    check(tpl.supports_thinking && tpl.format == COMMON_CHAT_FORMAT_PEG_NATIVE &&
          rendered.find("Reasoning strength: 512.") != std::string::npos && rendered.find("get_status") != std::string::npos &&
          rendered.find(user.content) != std::string::npos, "default xhigh and tool template");
    auto vp = mtmd_context_params_default();
    vp.use_gpu = false;
    vp.n_threads = 3;
    vp.warmup = false;
    vp.image_max_tokens = 256;
    std::unique_ptr<mtmd_context, decltype(&mtmd_free)> vision(mtmd_init_from_file(argv[2], model.get(), vp), mtmd_free);
    check(vision && mtmd_support_vision(vision.get()), "vision not loaded");
    auto red = embed(vision.get(), 0);
    auto blue = embed(vision.get(), 2);
    check(red.size() == blue.size() && red != blue, "image embeddings not distinct");
    std::cout << "Glimmer native 1M, DFlash2, xhigh, PEG and distinct CPU vision embeddings passed\n";
    return 0;
} catch (const std::exception & e) {
    std::cerr << e.what() << '\n';
    return 1;
}
