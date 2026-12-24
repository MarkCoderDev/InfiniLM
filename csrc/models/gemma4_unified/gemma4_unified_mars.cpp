#ifdef INFINILM_GEMMA_MARS
#include "gemma4_unified_config.hpp"
#include "global_state/forward_context.hpp"
#include "models/models_registry.hpp"

#include <ATen/ATen.h>
#include <ATen/record_function.h>
#include <c10/core/InferenceMode.h>
#include <c10/cuda/CUDAGuard.h>
#include <infini/ops.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <stdexcept>
#include <string_view>

namespace infinilm::models::gemma4_unified {
namespace {
using at::TensorOptions;
using backends::AttentionBackend;
using engine::distributed::RankInfo;
using runtime::DataType;
using runtime::Runtime;
using runtime::Tensor;

// Opt-in dispatcher audit on this worker only. InfiniOps GEMM operands are
// checked separately in linear(). No data copies or tensor reductions here.
class DeviceTrace {
public:
    explicit DeviceTrace(int index) : index_(index) {
        if (active_) {
            throw std::logic_error("Nested Gemma device trace");
        }
        handle_ = at::addThreadLocalCallback(
            at::RecordFunctionCallback(start, end)
                .needsInputs(true)
                .needsOutputs(true)
                .scopes({at::RecordScope::FUNCTION}));
        active_ = this;
    }

    DeviceTrace(const DeviceTrace &) = delete;
    DeviceTrace &operator=(const DeviceTrace &) = delete;
    ~DeviceTrace() {
        active_ = nullptr;
        at::removeCallback(handle_);
    }

    void finish(size_t past, size_t length, size_t images, size_t clips, size_t layers) const {
        std::fprintf(stderr, "GEMMA_DEVICE mars:%d past=%zu length=%zu images=%zu audio=%zu layers=%zu "
                             "aten=%zu gpu_inputs=%zu gpu_outputs=%zu host_scalars=%zu off_device=%zu first=%s\n",
                     index_, past, length, images, clips, layers, ops_, inputs_, outputs_,
                     host_scalars_, off_device_, first_.empty() ? "none" : first_.c_str());
        if (!ops_ || !inputs_ || !outputs_ || off_device_ || starts_ != ops_ || ends_ != ops_) {
            throw std::runtime_error("Gemma device trace failed or did not observe tensor operations");
        }
    }

private:
    void inspect(const char *name, const at::Tensor &tensor, bool output) {
        if (!tensor.defined()) {
            return;
        }
        if (tensor.is_cuda() && tensor.get_device() == index_) {
            ++(output ? outputs_ : inputs_);
        } else if (tensor.device().is_cpu() && tensor.dim() == 0 && tensor.unsafeGetTensorImpl()->is_wrapped_number()) {
            // ATen converts numeric literals into zero-dimensional scalar operands.
            ++host_scalars_;
        } else {
            ++off_device_;
            if (first_.empty()) {
                first_ = name;
            }
        }
    }

    void inspect(const char *name, const c10::IValue &value, bool output) {
        if (value.isTensor()) {
            inspect(name, value.toTensor(), output);
        } else if (value.isTensorList()) {
            for (const auto &tensor : value.toTensorVector()) {
                inspect(name, tensor, output);
            }
        } else if (value.isList()) {
            for (const auto &item : value.toListRef()) {
                inspect(name, item, output);
            }
        } else if (value.isTuple()) {
            for (const auto &item : value.toTupleRef().elements()) {
                inspect(name, item, output);
            }
        }
    }

    static std::unique_ptr<at::ObserverContext> start(const at::RecordFunction &fn) {
        if (active_) {
            ++active_->ops_;
            for (const auto &arg : fn.inputs()) {
                active_->inspect(fn.name(), arg, false);
            }
            ++active_->starts_;
        }
        return nullptr;
    }

    static void end(const at::RecordFunction &fn, at::ObserverContext *) {
        if (active_) {
            for (const auto &result : fn.outputs()) {
                active_->inspect(fn.name(), result, true);
            }
            ++active_->ends_;
        }
    }

    inline static thread_local DeviceTrace *active_ = nullptr;
    at::CallbackHandle handle_;
    int index_;
    size_t ops_ = 0, inputs_ = 0, outputs_ = 0, host_scalars_ = 0, off_device_ = 0;
    size_t starts_ = 0, ends_ = 0;
    std::string first_;
};

// InfiniLM retains ownership of all weights, input buffers, KV and outputs.
// The Mars torch image exposes HPCC through its CUDA-compatible ATen backend.
// The caller guards the worker's actual stream for the lifetime of every view.
at::Tensor device_view(const Tensor &tensor, const Runtime &runtime) {
    if (!tensor || tensor->device() != runtime.device() || !tensor->is_contiguous()) {
        throw std::invalid_argument("Gemma requires a contiguous tensor on the worker device");
    }
    at::ScalarType dtype;
    switch (tensor->dtype()) {
    case DataType::kFloat32:
        dtype = at::kFloat;
        break;
    case DataType::kBFloat16:
        dtype = at::kBFloat16;
        break;
    case DataType::kInt32:
        dtype = at::kInt;
        break;
    case DataType::kInt64:
        dtype = at::kLong;
        break;
    default:
        throw std::invalid_argument("Unsupported Gemma tensor dtype");
    }
    const auto &shape = tensor->shape();
    std::vector<int64_t> sizes(shape.begin(), shape.end());
    return at::from_blob(const_cast<std::byte *>(tensor->data()), sizes,
                         TensorOptions().dtype(dtype).device(at::kCUDA, runtime.device().index()));
}

// All text projections use [tokens, in] @ [out, in]^T without a physical transpose.
at::Tensor linear(Runtime &runtime, const at::Tensor &input, const at::Tensor &weight) {
    namespace ops = infini::ops;
    const auto x = input.contiguous();
    if (x.dim() != 2 || weight.dim() != 2 || x.size(1) != weight.size(1)
        || !weight.is_contiguous() || !x.is_cuda() || weight.device() != x.device()
        || x.scalar_type() != at::kBFloat16 || weight.scalar_type() != at::kBFloat16) {
        throw std::invalid_argument("Invalid Gemma BF16 projection operands");
    }
    auto out = at::empty({x.size(0), weight.size(0)}, x.options());
    const size_t m = x.size(0), n = weight.size(0), k = x.size(1);
    const auto device = runtime.device();
    constexpr auto dtype = DataType::kBFloat16;
    ops::Handle handle;
    handle.set_stream(runtime.stream());
    const ops::Tensor a{x.data_ptr(), {m, k}, dtype, device};
    const ops::Tensor b{weight.data_ptr(), {k, n}, dtype, device, {1, static_cast<std::ptrdiff_t>(k)}};
    const ops::Tensor c{out.data_ptr(), {m, n}, dtype, device};
    ops::Gemm::Call(handle, ops::Gemm::DefaultConfig(device.type()), a, b, c);
    return out;
}

at::Tensor rms_norm(const at::Tensor &x, double eps, const at::Tensor &weight = {}) {
    auto fp = x.to(at::kFloat);
    auto normalized = fp * (fp.pow(2).mean(-1, true) + eps).pow(-0.5);
    if (weight.defined()) {
        normalized = normalized * weight.to(at::kFloat);
    }
    return normalized.to(x.scalar_type());
}

// Match Transformers' FP32 initialization of non-trainable RoPE constants.
// Device pow rounds some frequencies differently. Upload the two tables once
// at model creation; positions and all per-request math stay on Mars.
at::Tensor rotary_frequencies(const AttentionGeometry &geometry, Runtime &runtime) {
    const auto options = TensorOptions().dtype(at::kFloat).device(at::kCPU);
    const auto dim = static_cast<int64_t>(geometry.head_dim);
    const auto rotated = static_cast<int64_t>(geometry.rotary_dim);
    auto powers = at::arange(0, rotated, 2, options) / dim;
    auto inv = at::pow(geometry.rope_theta, powers).reciprocal();
    // Proportional RoPE keeps the original head dimension as denominator.
    if (rotated < dim) {
        inv = at::cat({inv, at::zeros({(dim - rotated) / 2}, options)});
    }
    return inv.to(at::Device(at::kCUDA, runtime.device().index()));
}

struct Rotary {
    at::Tensor cosine;
    at::Tensor sine;

    Rotary(const at::Tensor &positions, const at::Tensor &inv) {
        auto phase = positions.to(at::kFloat).view({-1, 1, 1}) * inv;
        phase = at::cat({phase, phase}, -1);
        cosine = phase.cos().to(at::kBFloat16);
        sine = phase.sin().to(at::kBFloat16);
    }

    at::Tensor apply(const at::Tensor &input) const {
        auto halves = input.chunk(2, -1);
        return input * cosine + at::cat({-halves[1], halves[0]}, -1) * sine;
    }
};

// Inputs are [token, head, dim]. Cache is [2, batch=1, kv_heads, capacity, dim].
// Use one matmul per query head in the 512-wide global layers. Grouping those
// queries into taller matrices changes BF16 scores on the Mars provider.
at::Tensor attention(const at::Tensor &query, const at::Tensor &key,
                     const at::Tensor &value, const at::Tensor &cache,
                     int64_t past, int64_t window, int64_t extent,
                     const std::vector<size_t> &image_ranges) {
    const auto length = query.size(0);
    const auto total = past + length;
    auto keys = cache[0][0];
    auto values = cache[1][0];
    keys.narrow(1, past, length).copy_(key.transpose(0, 1));
    values.narrow(1, past, length).copy_(value.transpose(0, 1));
    const int64_t begin = window ? std::max<int64_t>(0, past + 1 - window) : 0;
    // Mirror the reference static cache's matrix geometry. Trimming masked
    // columns changes BF16 accumulation on Mars. Never read stale KV slots.
    const auto valid = total - begin;
    const auto width = std::max(valid, window ? std::min(extent, window) : extent);
    const auto groups = query.size(1) / key.size(1);
    auto expand = [&](const at::Tensor &source) {
        auto slice = source.narrow(1, begin, valid);
        if (width > valid) {
            slice = at::constant_pad_nd(slice, {0, 0, 0, width - valid}, 0);
        }
        return slice.unsqueeze(1).expand({-1, groups, -1, -1}).reshape({query.size(1), width, query.size(2)});
    };
    auto scores = at::bmm(query.transpose(0, 1), expand(keys).transpose(1, 2));
    if (length > 1 || width > valid) {
        const auto options = query.options().dtype(at::kLong);
        auto delta = at::arange(past, total, options).unsqueeze(1) - at::arange(begin, begin + width, options);
        auto masked = delta.lt(0);
        if (window) {
            // Only local layers allow bidirectional attention inside one image.
            // Ranges are relative to this query, not to the full KV history.
            for (size_t i = 0; i < image_ranges.size(); i += 2) {
                const int64_t start = image_ranges[i];
                const int64_t count = image_ranges[i + 1] - image_ranges[i];
                masked.narrow(0, start, count).narrow(1, past - begin + start, count).fill_(false);
            }
            masked = masked.logical_or(delta.ge(window));
        }
        scores.masked_fill_(masked, -std::numeric_limits<float>::infinity());
    }
    auto probabilities = at::softmax(scores, -1, at::kFloat).to(query.scalar_type());
    return at::bmm(probabilities, expand(values)).transpose(0, 1).reshape({length, -1});
}

class Gemma4UnifiedForConditionalGeneration final : public InfinilmModel {
public:
    Gemma4UnifiedForConditionalGeneration(Runtime &runtime, std::shared_ptr<config::ModelConfig> model_config,
                                          const RankInfo &rank, AttentionBackend backend)
        : config_(model_config->get_config_json()) {
        if (rank.world_size != 1 || runtime.device().type() != runtime::Device::Type::kMars
            || backend != AttentionBackend::STATIC_ATTN
            || model_config->get_dtype() != DataType::kBFloat16
            || model_config->get_kv_cache_dtype() != DataType::kBFloat16) {
            throw std::invalid_argument("Gemma 4 Unified requires one Mars device, BF16 and static cache");
        }
        model_config_ = std::move(model_config);
        const auto &text = model_config_->get_config_json().at("text_config");
        // Preserve the checkpoint's vision blocks by default. The 5.20.2
        // static generate path on Mars instead passes causal masks to all layers.
        const auto &bidirectional = text.at("use_bidirectional_attention");
        if (!bidirectional.is_null() && bidirectional != "vision") {
            throw std::invalid_argument("Unsupported Gemma bidirectional attention mode");
        }
        vision_blocks_ = bidirectional == "vision";
        if (const auto *mode = std::getenv("INFINILM_GEMMA_VISION_MASK")) {
            if (std::string_view(mode) == "hf-static") {
                vision_blocks_ = false;
            } else if (std::string_view(mode) != "checkpoint") {
                throw std::invalid_argument("Expected INFINILM_GEMMA_VISION_MASK=checkpoint or hf-static");
            }
        }
        epsilon_ = text.at("rms_norm_eps").get<double>();
        softcap_ = text.value("final_logit_softcapping", 0.0);
        if (!std::isfinite(softcap_) || softcap_ < 0
            || text.at("hidden_activation") != "gelu_pytorch_tanh") {
            throw std::invalid_argument("Unsupported Gemma activation or logit softcap");
        }
        // Identity checkpoint mapping. A tied output head reads the original
        // embedding buffer; it does not require a second safetensors entry.
        for (const auto &[name, shape] : config_.checkpoint_shapes()) {
            bind_weight(name, weights::Weight(runtime, shape, DataType::kBFloat16));
        }
        c10::InferenceMode inference;
        c10::cuda::CUDAStreamGuard guard(c10::cuda::getStreamFromExternal(
            reinterpret_cast<cudaStream_t>(runtime.stream()), runtime.device().index()));
        for (size_t i = 0; i < config_.sliding_layers.size(); ++i) {
            auto &inv = config_.uses_sliding_window(i) ? sliding_inv_ : global_inv_;
            if (!inv.defined()) {
                inv = rotary_frequencies(config_.attention(i), runtime);
            }
        }
    }

    void reset_cache(const cache::CacheConfig *options, global_state::ForwardContext &context,
                     AttentionBackend backend, const RankInfo &rank) override {
        if (!options) {
            context.kv_cache_vec.clear();
            cache_config_.reset();
            return;
        }
        cache::validate_backend_cache_config(options, backend);
        const auto *kv = dynamic_cast<const cache::StaticKVCacheConfig *>(options);
        if (!kv || kv->max_batch_size() != 1 || !kv->max_cache_len()
            || kv->max_cache_len() > config_.max_positions) {
            throw std::invalid_argument("Gemma requires a bounded single-row static cache");
        }
        auto &runtime = context.require_runtime();
        cache::validate_cache_runtime(runtime, rank);
        std::vector<Tensor> layers;
        for (size_t i = 0; i < config_.sliding_layers.size(); ++i) {
            const auto &g = config_.attention(i);
            // Attention only reads populated positions up to past + length.
            layers.push_back(Tensor::empty(runtime, {2, 1, g.kv_heads, kv->max_cache_len(), g.head_dim},
                                           DataType::kBFloat16));
        }
        cache_config_ = options->unique_copy();
        context.kv_cache_vec = std::move(layers);
    }

    Output forward(const Input &input, global_state::ForwardContext &context) const override {
        auto &runtime = context.require_runtime();
        runtime.assertOwnerThread();
        if (runtime.isGraphRecording() || !input.input_ids || !input.position_ids
            || input.input_ids.value()->ndim() != 2 || input.input_ids.value()->size(0) != 1
            || context.kv_cache_vec.size() != config_.sliding_layers.size()) {
            throw std::invalid_argument("Gemma supports one eager sequence with static KV");
        }
        const auto &metadata = context.attn_metadata;
        const auto length = input.input_ids.value()->size(1);
        const auto capacity = context.kv_cache_vec.front()->size(3);
        if (!metadata.first_past_sequence_length || !metadata.first_total_sequence_length
            || !length || input.position_ids.value()->numel() != length
            || length > capacity || input.static_kv_extent > capacity
            || *metadata.first_past_sequence_length > capacity - length
            || *metadata.first_past_sequence_length + length != *metadata.first_total_sequence_length) {
            throw std::invalid_argument("Invalid Gemma sequence lengths or cache capacity");
        }
        const auto past = *metadata.first_past_sequence_length;
        c10::InferenceMode inference;
        c10::cuda::CUDAStreamGuard guard(c10::cuda::getStreamFromExternal(
            reinterpret_cast<cudaStream_t>(runtime.stream()), runtime.device().index()));
        std::optional<DeviceTrace> trace;
        if (const auto *flag = std::getenv("INFINILM_GEMMA_DEVICE_TRACE"); flag && std::string_view(flag) == "1") {
            trace.emplace(runtime.device().index());
        }
        auto weight = [&](const std::string &name) {
            return device_view(local_weights_.at(name).tensor(), runtime);
        };
        auto ids = device_view(*input.input_ids, runtime).reshape({-1}).to(at::kLong);
        auto positions = device_view(*input.position_ids, runtime);
        const std::string text = "model.language_model.";
        auto embedding = weight(text + "embed_tokens.weight");
        auto scale = at::full({}, std::sqrt(static_cast<double>(config_.hidden_size)), embedding.options());
        auto hidden = at::embedding(embedding, ids) * scale;
        const auto ranges = input.visual_token_ranges.value_or(std::vector<size_t>{});
        const auto images = input.pixel_values ? input.pixel_values->size() : 0;
        if (ranges.size() != 2 * images || (images && (!input.image_grid_thw || input.image_grid_thw->size() != images))) {
            throw std::invalid_argument("Gemma requires a grid and a placeholder span per image");
        }
        for (size_t i = 0; i < images; ++i) {
            const auto start = ranges[2 * i], end = ranges[2 * i + 1];
            if (start >= end || end > length || (i && start < ranges[2 * i - 1])) {
                throw std::invalid_argument("Invalid Gemma image token span");
            }
            auto patches = device_view(input.pixel_values->at(i), runtime);
            auto grid = device_view(input.image_grid_thw->at(i), runtime);
            auto features = project_image(runtime, patches, grid, end - start);
            hidden.narrow(0, start, end - start).copy_(features);
        }
        const auto clips = input.audio_features ? input.audio_features->size() : 0;
        const auto audio_ranges = input.audio_token_ranges.value_or(std::vector<size_t>{});
        if (audio_ranges.size() != 2 * clips) {
            throw std::invalid_argument("Gemma requires a placeholder span per audio clip");
        }
        for (size_t i = 0; i < clips; ++i) {
            const auto start = audio_ranges[2 * i], end = audio_ranges[2 * i + 1];
            if (start >= end || end > length || (i && start < audio_ranges[2 * i - 1])) {
                throw std::invalid_argument("Invalid Gemma audio token span");
            }
            for (size_t j = 0; j < ranges.size(); j += 2) {
                if (start < ranges[j + 1] && end > ranges[j]) {
                    throw std::invalid_argument("Image and audio spans overlap");
                }
            }
            // The processor supplies valid raw waveform frames, one per token.
            // No audio tower, FFT or separate learned feature extractor.
            auto frames = device_view(input.audio_features->at(i), runtime);
            auto projection = weight("model.embed_audio.embedding_projection.weight");
            if (frames.dim() != 2 || frames.size(0) != static_cast<int64_t>(end - start)
                || frames.size(1) != projection.size(1)) {
                throw std::invalid_argument("Audio waveform frames do not match the Gemma audio span or projection");
            }
            const auto eps = model_config_->get_config_json().at("audio_config").at("rms_norm_eps").get<double>();
            auto normalized = rms_norm(frames.to(at::kBFloat16), eps);
            hidden.narrow(0, start, end - start).copy_(linear(runtime, normalized, projection));
        }
        const std::vector<size_t> causal;
        const auto &image_blocks = vision_blocks_ ? ranges : causal;
        std::optional<Rotary> sliding, global;
        for (size_t i = 0; i < config_.sliding_layers.size(); ++i) {
            const auto &g = config_.attention(i);
            const auto is_sliding = config_.uses_sliding_window(i);
            auto &rotary = is_sliding ? sliding : global;
            if (!rotary) {
                rotary.emplace(positions, is_sliding ? sliding_inv_ : global_inv_);
            }
            const auto layer = text + "layers." + std::to_string(i) + ".";
            auto norm = [&](const at::Tensor &x, const std::string &suffix) {
                return rms_norm(x, epsilon_, weight(layer + suffix + ".weight"));
            };
            auto project = [&](const at::Tensor &x, const std::string &suffix) {
                return linear(runtime, x, weight(layer + suffix + ".weight"));
            };
            const int64_t dim = g.head_dim;
            const int64_t seq = length;
            auto x = norm(hidden, "input_layernorm");
            auto query = project(x, "self_attn.q_proj").view({seq, -1, dim});
            auto key = project(x, "self_attn.k_proj").view({seq, -1, dim});
            auto value = g.shared_key_value_projection ? key : project(x, "self_attn.v_proj").view({seq, -1, dim});
            query = rotary->apply(norm(query, "self_attn.q_norm"));
            key = rotary->apply(norm(key, "self_attn.k_norm"));
            value = rms_norm(value, epsilon_);
            const auto kv = device_view(context.kv_cache_vec.at(i), runtime);
            auto heads = attention(query, key, value, kv, past, is_sliding ? config_.sliding_window : 0,
                                   input.static_kv_extent, image_blocks);
            hidden = hidden + norm(project(heads, "self_attn.o_proj"), "post_attention_layernorm");

            x = norm(hidden, "pre_feedforward_layernorm");
            auto gate = at::gelu(project(x, "mlp.gate_proj"), "tanh");
            auto mlp = project(gate * project(x, "mlp.up_proj"), "mlp.down_proj");
            hidden = (hidden + norm(mlp, "post_feedforward_layernorm")) * weight(layer + "layer_scalar");
        }
        hidden = rms_norm(hidden, epsilon_, weight(text + "norm.weight"));
        const size_t count = input.sample_all_positions ? length : 1;
        auto output = linear(runtime, hidden.narrow(0, length - count, count),
                             config_.tied_embeddings ? embedding : weight("lm_head.weight"));
        if (softcap_ > 0) {
            output = at::tanh(output / softcap_) * softcap_;
        }
        auto logits = Tensor::empty(runtime, {1, count, config_.vocab_size}, DataType::kBFloat16);
        auto states = Tensor::empty(runtime, {1, length, config_.hidden_size}, DataType::kBFloat16);
        device_view(logits, runtime)[0].copy_(output);
        device_view(states, runtime)[0].copy_(hidden);
        if (trace) {
            trace->finish(past, length, images, clips, config_.sliding_layers.size());
        }
        return {logits, states};
    }

private:
    // HF Gemma4UnifiedVisionEmbedder consumes raw merged RGB patches. The
    // processor certifies row-major patch order and strips only trailing padding
    // from the placeholder count. Preserve the padded GEMM geometry here.
    at::Tensor project_image(Runtime &runtime, const at::Tensor &patches, const at::Tensor &grid, int64_t count) const {
        auto weight = [&](const std::string &suffix) {
            return device_view(local_weights_.at("model.vision_embedder." + suffix).tensor(), runtime);
        };
        auto layer_norm = [&](const at::Tensor &x, const std::string &name) {
            return at::layer_norm(x, {x.size(-1)}, weight(name + ".weight"), weight(name + ".bias"), 1e-5);
        };
        if (grid.dim() != 1 || grid.size(0) != 3 || grid.scalar_type() != at::kLong
            || patches.dim() != 2 || count > patches.size(0) || patches.size(1) != weight("patch_dense.weight").size(1)) {
            throw std::invalid_argument("Invalid Gemma image grid or patch dimensions");
        }
        auto x = layer_norm(patches.to(at::kBFloat16), "patch_ln1");
        // Match the 3-D biased Linear in the checkpoint's vision embedder.
        // Adding the bias after a BF16 GEMM introduces a separate rounding step.
        x = at::linear(x.unsqueeze(0), weight("patch_dense.weight"), weight("patch_dense.bias")).squeeze(0);
        x = layer_norm(x, "patch_ln2");
        auto indices = at::arange(x.size(0), grid.options());
        const auto width = grid[2];
        auto positions = weight("pos_embedding");
        auto xx = indices.remainder(width);
        auto yy = at::floor_divide(indices, width);
        auto padding = indices.ge(count);
        auto pos = positions.select(1, 0).index_select(0, xx.masked_fill(padding, 0))
                 + positions.select(1, 1).index_select(0, yy.masked_fill(padding, 0));
        x = layer_norm(x + pos.masked_fill(padding.unsqueeze(1), 0), "pos_norm");
        const double eps = model_config_->get_config_json().at("vision_config").at("rms_norm_eps").get<double>();
        auto projection = device_view(local_weights_.at("model.embed_vision.embedding_projection.weight").tensor(), runtime);
        return linear(runtime, rms_norm(x, eps), projection).narrow(0, 0, count);
    }

    Gemma4UnifiedConfig config_;
    at::Tensor sliding_inv_, global_inv_;
    bool vision_blocks_;
    double epsilon_;
    double softcap_;
};

[[maybe_unused]] const bool registered = [] {
    register_causal_lm_model("gemma4_unified",
                             [](std::shared_ptr<config::ModelConfig> config, Runtime &runtime, RankInfo rank,
                                AttentionBackend backend, layers::moe::EPConfig, bool use_mla) {
                                 if (use_mla) {
                                     throw std::invalid_argument("Gemma 4 Unified does not support MLA");
                                 }
                                 return std::make_shared<Gemma4UnifiedForConditionalGeneration>(runtime, std::move(config), rank, backend);
                             });
    return true;
}();
} // namespace
} // namespace infinilm::models::gemma4_unified
#endif
