#pragma once
// Declarative op-graph executor for encoder-style NPU models.
//
// A model is a flat list of `Op`s over named row-major float buffers
// ([rows, cols]); `Linear` runs on XDNA2 through the shared
// `NpuQuantGemmEngine` (Q8 bfp16ebs8 path, weights resident in BOs), every
// other op runs on the host. The same executor serves bidirectional BERT
// encoders (bge-m3 / bge-reranker) and causal GQA Qwen3 encoders
// (Qwen3-Embedding / Qwen3-Reranker); only the graph description and the
// weight table differ.
//
// Compiled only when MBUFO_ENABLE_NPU=ON.

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <map>
#include <memory>
#include <mutex>
#include <span>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "src/core/compute/npu/npu_device_gemm.hpp"
#include "src/core/compute/npu/npu_host_attention.hpp"
#include "src/core/compute/npu/npu_quant_gemm.hpp"

namespace mbufo::core::npu::graph {

// ---------------------------------------------------------------- weights --

enum class TensorKind : std::uint8_t { kF32, kBf16, kF16, kQ8_0 };

/// Read-only weight tensor, row-major [rows, cols] (GGUF `[ne0=cols, ne1=rows]`
/// order). Non-owning over GGUF mmap / an external F32 table, or owning.
struct Tensor {
  TensorKind kind{TensorKind::kF32};
  std::size_t rows{1};
  std::size_t cols{0};
  const void* data{nullptr};
  std::vector<float> owned;  ///< backs `data` when the tensor owns its floats

  [[nodiscard]] static Tensor ViewF32(const float* p, std::size_t rows,
                                      std::size_t cols);
  [[nodiscard]] static Tensor Owned(std::vector<float> v, std::size_t rows,
                                    std::size_t cols);
  [[nodiscard]] static Tensor View(TensorKind kind, const void* p,
                                   std::size_t rows, std::size_t cols);

  /// Dequantize / convert row `r` into `dst[cols]`.
  void ReadRow(std::size_t r, float* dst) const;
  /// Dequantize the whole tensor into `out` (resized to rows*cols).
  void ReadAll(std::vector<float>* out) const;
};

class WeightStore {
public:
  void Put(std::string name, Tensor t) { map_[std::move(name)] = std::move(t); }
  [[nodiscard]] const Tensor* Find(const std::string& name) const {
    const auto it = map_.find(name);
    return it == map_.end() ? nullptr : &it->second;
  }

private:
  std::unordered_map<std::string, Tensor> map_;
};

// ------------------------------------------------------------------- ops ---

enum class OpKind : std::uint8_t {
  kEmbed,      ///< out = table[ids] (+ pos[t]) (+ type_row) , * scale
  kLayerNorm,  ///< out = LN(in) * w + b
  kRmsNorm,    ///< out = rms(in * scale) * (in * scale) * w   (w empty = unit
               ///< weight)
  kLinear,     ///< out = in @ W^T (+ bias)   -- NPU engine GEMM
  kAttention,  ///< out = softmax(QK^T/sqrt(d)) V (GQA, causal|bidir, QK-norm,
               ///< RoPE)
  kGelu,       ///< out = gelu(in)  (exact erf)
  kSwiGlu,     ///< out = silu(in) * in2
  kGeGlu,      ///< out = gelu_tanh(in) * in2
  kGlu,        ///< out = a * sigmoid(b), a and b the halves of in's columns
  kDepthwiseSilu,  ///< out = silu(conv(in) + b), one filter w[taps, cols] per
                   ///< column over the rows, centred, zero padding
  kResidual,       ///< out = (in + in2) * scale
  kPool,           ///< out[texts, cols] = cls | mean | last row of each text
  kL2Norm,         ///< out = in / ||in||  (per row)
  kRowDot,  ///< out[rows, k] = dot(in[row], W.row(ids[j]))  (lm-head probe)
};

enum class PoolMode : std::uint8_t { kCls, kMean, kLast };

struct Op {
  OpKind kind{OpKind::kResidual};
  std::string out;
  std::string in;
  std::string in2;  ///< second input (Residual/SwiGlu up/Attention K)
  std::string in3;  ///< Attention V
  std::string w;    ///< weight / table / norm scale
  std::string b;    ///< bias / norm shift / Embed position table
  std::string w2;   ///< Embed token-type table / Attention q_norm
  std::string w3;   ///< Attention k_norm
  float eps{1e-5F};
  float scale{1.0F};
  // Attention
  std::uint32_t heads{0};
  std::uint32_t kv_heads{0};
  std::uint32_t head_dim{0};
  bool causal{false};
  float rope_theta{0.0F};  ///< 0 = no RoPE; NEOX split-half rotation otherwise
  bool v_norm{false};      ///< weightless per-head RMSNorm on V (Gemma)
  std::uint32_t window{
      0};  ///< >0: only keys with |i-j| <= window (sliding window)
  float attn_scale{-1.0F};  ///< score scale; < 0 = 1/sqrt(head_dim)
  // Linear
  bool host_f32{false};  ///< run this Linear on the host in fp32
                         ///< (precision-critical heads)
  // Pool
  PoolMode pool{PoolMode::kCls};
  // RowDot
  std::vector<std::uint32_t> ids;
};

struct Graph {
  std::string name;
  std::vector<Op> ops;
  std::string output;  ///< buffer returned by Run()
};

// --------------------------------------------------------------- builders --

struct BertGraphConfig {
  std::size_t layers{24};
  std::size_t hidden{1024};
  std::size_t heads{16};
  std::size_t inter{4096};
  float eps{1e-5F};
};

/// Post-norm BERT/XLM-R encoder, CLS output: weight names
/// `tok`, `pos`, `type`, `emb_ln.w/b`, `L{i}.{q,k,v,o,up,down}.{w,b}`,
/// `L{i}.attn_ln.w/b`, `L{i}.out_ln.w/b`. Output buffer = `cls` [1, hidden].
[[nodiscard]] Graph BuildBertClsGraph(const BertGraphConfig& cfg);

struct Qwen3GraphConfig {
  std::size_t layers{28};
  std::size_t hidden{1024};
  std::size_t heads{16};
  std::size_t kv_heads{8};
  std::size_t head_dim{128};
  std::size_t inter{3072};
  float eps{1e-6F};
  float rope_theta{1000000.0F};
};

/// Pre-norm causal GQA Qwen3 (QK-norm + RoPE + SwiGLU), last-token pooling.
/// Weight names `tok`, `out_norm.w`, `L{i}.attn_norm.w`, `L{i}.{q,k,v,o}.w`,
/// `L{i}.q_norm.w`, `L{i}.k_norm.w`, `L{i}.ffn_norm.w`,
/// `L{i}.{gate,up,down}.w`. Embedding variant: output `emb` [1, hidden]
/// (final-norm + L2).
[[nodiscard]] Graph BuildQwen3EmbeddingGraph(const Qwen3GraphConfig& cfg);
/// Reranker variant: output `logits` [1, ids.size()] (final-norm, lm-head rows
/// of `ids`, tied to `tok`).
[[nodiscard]] Graph BuildQwen3RerankGraph(const Qwen3GraphConfig& cfg,
                                          std::vector<std::uint32_t> probe_ids);

struct EmbGemma2GraphConfig {
  std::size_t layers{24};
  std::size_t hidden{512};
  std::size_t ffn{2048};
  std::size_t heads{4};
  std::size_t head_dim_local{256};
  std::size_t head_dim_full{512};
  std::size_t kv_local{2};
  std::size_t kv_full{1};
  std::size_t sliding_window{512};
  std::size_t ple_dim{512};
  float eps{1e-6F};
  float rope_local{10000.0F};
  float rope_full{1000000.0F};
  float embed_scale{1.0F};
  std::vector<std::uint8_t> layer_is_full;  ///< per layer: 1 = full attention
  std::vector<float> layer_scalar;          ///< per layer output scalar
};

/// EmbeddingGemma 2: bidirectional Gemma-style encoder (sliding-window / full
/// attention layers, QK-norm + weightless V-norm + RoPE, unscaled scores,
/// pre+post RMSNorms, GeGLU FFN, per-layer input embeddings), final RMSNorm,
/// mean pool, fp32 host out_proj, L2. Weight names `tok`, `final_norm.w`,
/// `ple_norm.w`, `out_proj.w`,
/// `L{i}.{in_norm,post_attn,pre_ffn,post_ffn,q_norm,k_norm, ple_post}.w`,
/// `L{i}.{q,k,v,o,gate,up,down,ple_proj,ple_gate,ple_out}.w`. Output buffer
/// `emb` [1, out_dim].
[[nodiscard]] Graph BuildEmbGemma2Graph(const EmbGemma2GraphConfig& cfg);

// --------------------------------------------------------------- executor --

struct RunStats {
  double total_ms{0.0};
  double npu_ms{0.0};     ///< time inside NpuQuantGemmEngine kernel chains
  double linear_ms{0.0};  ///< wall time of all Linear ops (pack + NPU + unpack)
  double attention_ms{0.0};
  double other_host_ms{0.0};
};

enum class LinearBackend : std::uint8_t {
  kNpuQ8,     ///< NPU engine, Q8 bfp16ebs8 resident BOs
  kHostF32,   ///< exact host fp32 reference (no NPU; for regression checks)
  kNpuDevice  ///< NPU engine, activations resident on the device, sums and bias
              ///< on the device (NpuDeviceGemm); the other ops still run on the
              ///< host and the graph buffers are uploaded and downloaded around
              ///< each Linear
};

[[nodiscard]] constexpr bool UsesEngine(LinearBackend b) noexcept {
  return b == LinearBackend::kNpuQ8 || b == LinearBackend::kNpuDevice;
}

/// Pre-rounds an [N, K] weight to the values the Q8 packer represents exactly (shared exponent per group of
/// 8 along K), removing the packer's floor bias. Call before packing.
void RoundBfp16Ebs8NK(float* w, std::size_t N, std::size_t K);

class GraphExecutor {
public:
  GraphExecutor() = default;
  GraphExecutor(const GraphExecutor&) = delete;
  GraphExecutor& operator=(const GraphExecutor&) = delete;

  /// Binds graph + weights. `weights` must outlive the executor. For
  /// kNpuQ8 every Linear weight is packed into resident BOs through `engine`
  /// (shared; must be Init()ed). Validates every referenced weight.
  [[nodiscard]] bool Prepare(Graph graph, const WeightStore* weights,
                             std::shared_ptr<NpuQuantGemmEngine> engine,
                             LinearBackend backend, std::string* error);

  /// A second executor of the same graph for another thread: it has buffers of
  /// its own and shares the packed weights of `other`, so one can use the host
  /// while the other waits for the NPU. Not for kNpuDevice.
  [[nodiscard]] bool PrepareLane(const GraphExecutor& other,
                                 std::string* error);

  /// Runs the graph for token `ids`. Writes the output buffer row-major to
  /// `out` (rows*cols floats; rows==1 for the pooled outputs).
  [[nodiscard]] bool Run(std::span<const std::uint32_t> ids,
                         std::vector<float>* out, RunStats* stats,
                         std::string* error);

  /// Runs several texts at once: their rows are stacked, so every Linear is one
  /// larger GEMM, while positions, attention and pooling stay per text. The
  /// output has one row per text. `prefix` (causal graphs only) is the start
  /// that all texts have in common and `texts` hold what follows it: it runs
  /// once, and its keys and values stay for the next call.
  [[nodiscard]] bool RunBatch(
      std::span<const std::span<const std::uint32_t>> texts,
      std::span<const std::uint32_t> prefix, std::vector<float>* out,
      RunStats* stats, std::string* error);

  /// Like Run, for graphs that start from a dense activation instead of token
  /// ids (ASR audio tower): `x` ([rows, cols] row-major) is bound to the buffer
  /// `input_name` before the ops run. The graph must not contain
  /// kEmbed/kRowDot. `lengths` splits the rows into independent texts, as
  /// RunBatch does; their sum is `rows`, and no op may change the number of
  /// rows then.
  [[nodiscard]] bool RunFrom(const std::string& input_name, const float* x,
                             std::size_t rows, std::size_t cols,
                             std::vector<float>* out, RunStats* stats,
                             std::string* error,
                             std::span<const std::size_t> lengths = {});

  /// Resident BOs (default) keep every packed weight on the device: fastest,
  /// but a large model (EmbeddingGemma 2) exhausts the NPU buffer-object pool.
  /// With `false` the packed blocks stay in host memory and are streamed per
  /// call, like NpuEmbGemma2Runtime does. Set before Prepare().
  void set_resident_weights(bool v) noexcept { resident_weights_ = v; }

  /// Drops every packed weight / buffer and the engine reference. Waits for an
  /// in-flight Run (they share one mutex); later Runs fail with "not prepared".
  void Release();

  [[nodiscard]] bool prepared() const noexcept { return prepared_; }
  [[nodiscard]] const Graph& graph() const noexcept { return graph_; }

private:
  /// Rows of one text in the current run and the position of its first row.
  using Segment = HostAttentionSegment;
  /// Keys and values of the last shared prefix at one attention op.
  struct PrefixKv {
    std::vector<float> k, v;
  };
  struct Buf {
    std::vector<float> v;
    std::size_t rows{0};
    std::size_t cols{0};
    std::uint64_t gen{
        0};  ///< changes whenever the buffer is rewritten (device upload cache)
  };
  struct DevIn {
    NpuDeviceMatrix m;
    std::uint64_t gen{0};
  };
  bool RunOps(std::span<const std::uint32_t> ids, std::vector<float>* out,
              RunStats* stats, std::string* error);
  bool RunOp(std::size_t index, std::span<const std::uint32_t> ids,
             RunStats* stats, std::string* error);
  /// Joins Linears that follow each other on the same input into one matrix.
  void PlanFusion();
  bool PackFused(std::size_t first, std::string* error);
  /// True when an op after `index` reads what buffer `name` holds now.
  bool ReadLater(std::size_t index, const std::string& name) const;
  /// Storage for an op's output, reused between runs (a new allocation of this
  /// size is mostly page faults).
  std::vector<float> Take(std::size_t n);
  Buf* Get(const std::string& name) {
    const auto it = bufs_.find(name);
    return it == bufs_.end() ? nullptr : &it->second;
  }

  mutable std::mutex mu_;
  std::atomic<bool> prepared_{false};
  bool resident_weights_{true};
  Graph graph_;
  const WeightStore* weights_{nullptr};
  std::shared_ptr<NpuQuantGemmEngine> engine_;
  LinearBackend backend_{LinearBackend::kNpuQ8};
  /// What Prepare makes of the weights; read-only afterwards.
  struct Held {
    std::unordered_map<std::string, QuantWeightMatrix> packed;
    std::unordered_map<std::string, std::vector<float>> hostw;  // kHostF32 only
    std::unordered_map<std::string, std::vector<float>> bias;   // resolved f32
    std::unordered_map<std::string, std::vector<float>>
        small;  // norm scales etc.
  };
  std::shared_ptr<Held> held_ = std::make_shared<Held>();
  std::unordered_map<std::string, Buf> bufs_;
  std::vector<std::vector<float>> spare_;
  std::vector<std::size_t> fused_;  // per op: Linears run by it, 0 = done
  /// Row-local ops (SwiGLU, GLU, residual, RMSNorm) right behind the Linears of
  /// op i run on each row as it leaves the NPU: tail_[i] of them, and
  /// in_tail_ marks the ones done that way.
  void PlanTails();
  bool RunWithTail(std::size_t index, RunStats* st, std::string* error);
  std::vector<std::size_t> tail_;
  std::vector<bool> in_tail_;
  std::vector<Segment> segs_;       // the run's texts; the prefix comes first
  std::size_t skip_texts_{0};       // leading segments without an output row
  std::vector<std::uint32_t> prefix_ids_;        // what prefix_kv_ holds
  std::vector<PrefixKv> prefix_kv_;              // per op; attention only
  std::size_t prefix_have_{0}, prefix_rows_{0};  // cached / in this run
  /// RoPE cos/sin rows by (theta, head_dim), grown to the longest input seen.
  std::map<std::pair<float, std::size_t>, std::vector<float>> rope_tables_;
  // kNpuDevice only
  std::unique_ptr<NpuDeviceGemm> dev_;
  std::unordered_map<std::string, NpuDeviceBias> dev_bias_;
  std::unordered_map<std::string, DevIn> dev_in_;  // per input buffer name
  std::unordered_map<std::string, NpuDeviceMatrix> dev_out_;  // pooled by shape
  std::uint64_t gen_counter_{0};
};

/// Process-wide shared quant GEMM engine (lazy; one HRX session for every
/// graph model so BO memory is paid once). Returns nullptr + error on failure.
[[nodiscard]] std::shared_ptr<NpuQuantGemmEngine> SharedQuantEngine(
    std::string* error);
/// Drops the process-wide engine reference (models still holding it keep it).
void ReleaseSharedQuantEngine();
/// True when no model holds the shared engine (nothing on the HRX device).
[[nodiscard]] bool SharedQuantEngineIdle();

}  // namespace mbufo::core::npu::graph
