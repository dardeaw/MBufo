// DFly2 block drafter (AngelSpec `dfly2`, Hy4 Flash): see hy4_dfly.hpp.
// Reference: angelspec/models/draft/{dflash.py,hy4_mla.py} and the
// training-side block layout in angelspec/models/dflash.py.

#include "runtime/hy4_dfly.hpp"

#if !defined(_WIN32)
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#else
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif
#include <hip/hip_runtime.h>

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstring>
#include <gufo/ext/experimental/managed_alloc.hpp>
#include <gufo/ext/json.hpp>
#include <numeric>
#include <string>
#include <utility>
#include <vector>

#include "kernels/rocm/hy4_kernels.h"
#include "runtime/hy4_internal.hpp"

namespace mbufo::models::hy4_flash {

namespace {

constexpr std::uint32_t kHidden = 3072;
constexpr std::uint32_t kInter = 9216;
// Drafts score the head's first kHeadPrefix rows (the BPE's earlier, more
// frequent tokens) and up to kTableRows later rows whose tokens the session
// holds (53 MB): a slot reads 214 MB of the head plus its table instead of 394
// (E35).
constexpr std::uint32_t kHeadPrefix = 65536;
constexpr std::uint32_t kTableRows = 16384;
constexpr std::uint32_t kHeads = 32;
constexpr std::uint32_t kQLora = 1024;
constexpr std::uint32_t kKvLora = 512;
constexpr std::uint32_t kNope = 192;
constexpr std::uint32_t kRope = 64;
constexpr std::uint32_t kHeadK = kNope + kRope;
constexpr std::uint32_t kHeadV = 256;
constexpr std::uint32_t kLatent = kKvLora + kRope;
constexpr std::uint32_t kLayers = 5;
// DFly2.1's logit correction.
constexpr std::uint32_t kLcRank = 128;
constexpr std::uint32_t kLcSlots = 7;
constexpr std::uint64_t kLcRowBytes = kLcRank / 32 * 34;  // Q8_0
constexpr float kEps = 1e-5f;
// AngelSpec's config: the drafter's layer i reads the target's sparse layer
// kTargetLayers[i] (target_kv_layers = target_index_layer, 0-based).
constexpr std::uint32_t kTargetLayers[kLayers] = {25, 29, 33, 37, 41};
constexpr std::int32_t kMaskToken = 120009;

bool Fail(std::string* error, const std::string& what) {
  if (error) *error = what;
  return false;
}

#define HY4_CHECK(expr)                                                          \
  do {                                                                           \
    if ((expr) != 0) return Fail(error, std::string("hy4 dfly: failed: ") + #expr); \
  } while (0)

template <typename T>
bool DeviceAlloc(T** p, std::size_t count, std::vector<void*>* owned) {
  void* v = nullptr;
  const std::size_t bytes = std::max<std::size_t>(count, 1) * sizeof(T);
  if (mbufo::hip::AllocateDevice(&v, bytes) != hipSuccess) return false;
  if (hipMemset(v, 0, bytes) != hipSuccess || hipDeviceSynchronize() != hipSuccess) {
    (void)hipFree(v);
    return false;
  }
  owned->push_back(v);
  *p = static_cast<T*>(v);
  return true;
}

constexpr std::uint64_t kQ8BlockBytes = 34;
constexpr std::uint64_t kQ4KBlockBytes = 144;

float Bf16(std::uint16_t v) {
  const std::uint32_t bits = std::uint32_t{v} << 16;
  float f;
  std::memcpy(&f, &bits, sizeof f);
  return f;
}

// A mapped safetensors file.
class SafeTensors {
public:
  ~SafeTensors() {
#if defined(_WIN32)
    if (map_ != nullptr) UnmapViewOfFile(map_);
    if (mapping_ != nullptr) CloseHandle(mapping_);
#else
    if (map_ != MAP_FAILED) munmap(map_, size_);
#endif
  }
  bool Open(const std::string& path, std::string* error) {
#if defined(_WIN32)
    HANDLE file = CreateFileA(path.c_str(), GENERIC_READ, FILE_SHARE_READ,
                              nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL,
                              nullptr);
    if (file == INVALID_HANDLE_VALUE)
      return Fail(error, "hy4 dfly: cannot open " + path);
    LARGE_INTEGER li{};
    if (!GetFileSizeEx(file, &li) || li.QuadPart < 8) {
      CloseHandle(file);
      return Fail(error, "hy4 dfly: cannot read " + path);
    }
    size_ = static_cast<std::size_t>(li.QuadPart);
    mapping_ = CreateFileMappingA(file, nullptr, PAGE_READONLY, 0, 0, nullptr);
    CloseHandle(file);
    if (mapping_ == nullptr) return Fail(error, "hy4 dfly: cannot map " + path);
    map_ = MapViewOfFile(mapping_, FILE_MAP_READ, 0, 0, size_);
    if (map_ == nullptr) {
      CloseHandle(mapping_);
      mapping_ = nullptr;
      return Fail(error, "hy4 dfly: cannot map " + path);
    }
#else
    const int fd = open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) return Fail(error, "hy4 dfly: cannot open " + path);
    struct stat st{};
    if (fstat(fd, &st) != 0 || st.st_size < 8) {
      close(fd);
      return Fail(error, "hy4 dfly: cannot read " + path);
    }
    size_ = static_cast<std::size_t>(st.st_size);
    map_ = mmap(nullptr, size_, PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd);
    if (map_ == MAP_FAILED) return Fail(error, "hy4 dfly: cannot map " + path);
#endif
    std::uint64_t header = 0;
    std::memcpy(&header, map_, 8);
    if (header > size_ - 8) return Fail(error, "hy4 dfly: bad safetensors header");
    data_ = static_cast<const std::uint8_t*>(map_) + 8 + header;
    try {
      header_ = json::parse(std::string_view(static_cast<const char*>(map_) + 8, header));
    } catch (const std::exception& e) {
      return Fail(error, std::string("hy4 dfly: bad safetensors header: ") + e.what());
    }
    return true;
  }
  [[nodiscard]] bool Has(const std::string& name) const {
    return header_.find(name) != nullptr;
  }
  // Pointer to raw BF16 bytes of tensor `name`, checking its shape.
  bool RawBf16(const std::string& name,
               std::initializer_list<std::uint64_t> shape,
               const std::uint8_t** out, std::uint64_t* count_out,
               std::string* error) const {
    const json::Value* t = header_.find(name);
    if (!t) return Fail(error, "hy4 dfly: missing tensor " + name);
    if (t->member_str("dtype") != "BF16") return Fail(error, "hy4 dfly: " + name + " is not BF16");
    const json::Value* dims = t->find("shape");
    const json::Value* offsets = t->find("data_offsets");
    if (!dims || !offsets || offsets->items().size() != 2) return Fail(error, "hy4 dfly: bad entry " + name);
    std::vector<std::uint64_t> want(shape);
    if (dims->items().size() != want.size()) return Fail(error, "hy4 dfly: unexpected shape of " + name);
    std::uint64_t count = 1;
    for (std::size_t i = 0; i < want.size(); ++i) {
      if (dims->items()[i].as_size() != want[i]) return Fail(error, "hy4 dfly: unexpected shape of " + name);
      count *= want[i];
    }
    const std::uint64_t begin = offsets->items()[0].as_size();
    const std::uint64_t end = offsets->items()[1].as_size();
    if (end - begin != count * 2 || data_ + end > static_cast<const std::uint8_t*>(map_) + size_) {
      return Fail(error, "hy4 dfly: bad extent of " + name);
    }
    *out = data_ + begin;
    *count_out = count;
    return true;
  }
  // The BF16 or F32 tensor `name` as floats, checking its shape.
  bool Read(const std::string& name, std::initializer_list<std::uint64_t> shape,
            std::vector<float>* out, std::string* error) const {
    const json::Value* t = header_.find(name);
    if (!t)
      return Fail(error, "hy4 dfly: missing tensor " + name);
    const std::string dtype = t->member_str("dtype");
    if (dtype != "BF16" && dtype != "F32")
      return Fail(error, "hy4 dfly: " + name + " is not BF16 or F32");
    const json::Value* dims = t->find("shape");
    const json::Value* offsets = t->find("data_offsets");
    if (!dims || !offsets || offsets->items().size() != 2)
      return Fail(error, "hy4 dfly: bad entry " + name);
    std::vector<std::uint64_t> want(shape);
    if (dims->items().size() != want.size())
      return Fail(error, "hy4 dfly: unexpected shape of " + name);
    std::uint64_t count = 1;
    for (std::size_t i = 0; i < want.size(); ++i) {
      if (dims->items()[i].as_size() != want[i])
        return Fail(error, "hy4 dfly: unexpected shape of " + name);
      count *= want[i];
    }
    const std::uint64_t elem_bytes = dtype == "F32" ? 4 : 2;
    const std::uint64_t begin = offsets->items()[0].as_size();
    const std::uint64_t end = offsets->items()[1].as_size();
    if (end - begin != count * elem_bytes ||
        data_ + end > static_cast<const std::uint8_t*>(map_) + size_) {
      return Fail(error, "hy4 dfly: bad extent of " + name);
    }
    out->resize(count);
    const std::uint8_t* src = data_ + begin;
    if (dtype == "F32") {
      std::memcpy(out->data(), src, count * sizeof(float));
    } else {
      for (std::uint64_t i = 0; i < count; ++i) {
        std::uint16_t v;
        std::memcpy(&v, src + 2 * i, 2);
        (*out)[i] = Bf16(v);
      }
    }
    return true;
  }

private:
#if defined(_WIN32)
  HANDLE mapping_ = nullptr;
  void* map_ = nullptr;
#else
  void* map_ = MAP_FAILED;
#endif
  std::size_t size_ = 0;
  const std::uint8_t* data_ = nullptr;
  json::Value header_;
};

}  // namespace

struct Drafter::LayerWeights {
  Tensor attn_norm, q_a, q_a_norm, q_b, kv_a, kv_a_norm, wk_b, wv_b, gate, o, post_proj_norm, sinks;
  Tensor ffn_norm, ffn_gate, ffn_up, ffn_down;
  // MoE FFN weights (DFly2-B6).
  Tensor gate_inp, exp_bias, routed_down, routed_up;
  Tensor gate_shexp, up_shexp, down_shexp;
  Tensor gate_exps, up_exps, down_exps;
  Tensor combine_norm;
};

struct Drafter::Buffers {
  // R = kMaxSessions * kBlock rows (every session's block), S =
  // kMaxSessions (one slot per session).
  std::int32_t* tokens = nullptr;  // [R]
  std::int32_t* pos = nullptr;     // [R]
  std::int32_t* iota = nullptr;    // [max selection] 0, 1, ...
  std::int32_t* prev = nullptr;    // [S] the token before each slot
  std::int32_t* best = nullptr;    // [S] each slot's draft
  std::int32_t* table_new = nullptr;  // [S][table_capacity_] tokens to add
  float* best_work = nullptr;      // hy4_argmax_work_floats()
  float* conf = nullptr;           // [S] confidence logits
  float* x = nullptr;              // [R][hidden] residual
  float* xn = nullptr;             // [R][hidden]
  float* y = nullptr;              // [R][hidden]
  float* cat = nullptr;            // [S][2 hidden]
  float* f = nullptr;              // [S][hidden]
  float* qr = nullptr;             // [R][q_lora]
  float* q = nullptr;              // [R][heads][head_k]
  float* kva = nullptr;            // [R][latent]
  float* qfull = nullptr;          // [R][heads][latent]
  float* attn_work = nullptr;      // hy4_dfly_attention_work(kBlock, kHeads)
  std::uint64_t attn_work_floats = 0;
  float* att = nullptr;            // [R][heads][kv_lora]
  float* attv = nullptr;           // [R][heads][head_v]
  float* gate = nullptr;           // [R][heads][head_v]
  float* ffa = nullptr;            // [R][inter]
  float* ffb = nullptr;
  float* ffc = nullptr;
  // MoE scratch (DFly2-B6).
  float* moe_latent = nullptr;       // [R][moe_latent_]
  float* moe_shared = nullptr;       // [R][hidden]
  float* moe_sum = nullptr;          // [R][moe_latent_]
  float* moe_logits = nullptr;       // [R][moe_num_experts_]
  std::int32_t* moe_ids = nullptr;   // [R][moe_top_k_]
  float* moe_w = nullptr;            // [R][moe_top_k_]
  std::int32_t* moe_plan = nullptr;  // hy4_expert_plan_ints()
  // AttentiveCorrection scratch (DFly2-B6).
  float* ac_block_kv = nullptr;    // [S][kBlock][latent]
  float* ac_gate_raw = nullptr;    // [S][heads]
  std::int32_t* ac_pos = nullptr;  // [S]
  float* hs = nullptr;      // [S][hidden] each slot's hidden
  float* hk = nullptr;      // [S][hidden] corrected slots
  // DFly2.1 logit correction scratch.
  float* low = nullptr;       // [S][kLcRank]
  float* conf_h = nullptr;    // [S] the confidence logits' hidden part
  float* lc_delta = nullptr;  // [S][n_vocab]
  float* prefix = nullptr;  // [S][head_rows_] head prefix logits
  float* logits = nullptr;  // [S][n_vocab]
  std::uint32_t max_sel = 0;
};

Drafter::Drafter(Model& target) : target_(target), buf_(std::make_unique<Buffers>()) {}

// Host side of each slot's copies: the token before it, the confidence
// logit and the draft.
struct Drafter::HostIo {
  std::int32_t tokens[kMaxSessions * kBlock];
  std::int32_t pos[kMaxSessions * kBlock];
  std::int32_t prev[kMaxSessions];
  std::int32_t ac_pos[kMaxSessions];
  // Slot 0's block-key inputs, apart from prev/ac_pos: their copies are still
  // queued when slot 1 rewrites those.
  std::int32_t prev0[kMaxSessions];
  std::int32_t ac_pos0[kMaxSessions];
  float conf[kMaxSessions];
  std::int32_t best[kMaxSessions];
  std::int32_t* table_new;  // [kMaxSessions * table_capacity_] pinned
};

Drafter::~Drafter() {
  for (void* p : allocations_) (void)hipFree(p);
  if (io_) {
    if (io_->table_new)
      (void)hipHostFree(io_->table_new);
    (void)hipHostFree(io_);
  }
}

std::unique_ptr<Drafter> Drafter::Load(const std::string& path, Model& target, std::string* error) {
  const Config& c = target.config();
  if (c.n_embd != kHidden || c.kv_lora != kKvLora || c.n_rot != kRope || c.head_k != kHeadK) {
    Fail(error, "hy4 dfly: the drafter does not match the target's dimensions");
    return nullptr;
  }
  if (target.weights().tok_embd.type != HY4_TYPE_Q8_0) {
    Fail(error, "hy4 dfly: needs a Q8_0 token embedding");
    return nullptr;
  }
  SafeTensors st;
  if (!st.Open(path, error)) return nullptr;
  std::unique_ptr<Drafter> d(new Drafter(target));
  d->mask_token_ = kMaskToken;
  const bool is_b6 = !st.Has("model.dfly_layers.0.input_layernorm.weight") &&
                     st.Has("model.layers.0.input_layernorm.weight");
  if (is_b6) {
    d->is_moe_ = st.Has("model.layers.0.mlp.experts.gate_up_proj");
    d->has_ac_ = st.Has("model.hidden_correction.attention.q_in.weight");
    d->has_confidence_ = st.Has("model.confidence_head.proj.weight");
    d->block_size_ = 6;
    d->target_layers_ = {33, 37, 41};
    d->moe_num_experts_ = 128;
    d->moe_top_k_ = 3;
    d->moe_inter_ = 1536;
    d->moe_latent_ = 1536;
    d->moe_route_scale_ = 3.998f;
    d->moe_swiglu_limit_ = 10.0f;
  } else {
    d->is_moe_ = false;
    d->has_ac_ = false;
    d->has_confidence_ = true;
    d->from_anchor_ =
        st.Has("model.dfly_layers.logit_correction.out_proj.weight");
    d->block_size_ = kBlock;
    d->target_layers_.assign(std::begin(kTargetLayers),
                             std::end(kTargetLayers));
  }
  const std::uint32_t n_layers =
      static_cast<std::uint32_t>(d->target_layers_.size());
  for (const std::uint32_t l : d->target_layers_) {
    if (l >= c.n_layer || c.is_swa[l] || !c.has_indexer[l]) {
      Fail(error, "hy4 dfly: target layer " + std::to_string(l) + " is not a sparse indexer layer");
      return nullptr;
    }
  }

  // Temporary device staging buffer for load-time GPU quantization of BF16
  // safetensors rows (avoids CPU BF16->F32->Q8/Q4_K conversion loops).
  std::uint16_t* bf16_stage = nullptr;
  std::size_t bf16_stage_elems = 0;
  struct FreeStage {
    std::uint16_t*& p;
    ~FreeStage() {
      if (p)
        (void)hipFree(p);
    }
  } free_stage{bf16_stage};

  hipStream_t load_stream = target.stream();

  auto upload_bf16 = [&](const void* bf16_bytes, std::uint64_t m,
                         std::uint64_t k, int dst_type, Tensor* t) -> bool {
    const std::uint64_t count = m * k;
    if (count > bf16_stage_elems) {
      if (bf16_stage)
        (void)hipFree(bf16_stage);
      bf16_stage = nullptr;
      if (hipMalloc(&bf16_stage, count * sizeof(std::uint16_t)) != hipSuccess)
        return Fail(error, "hy4 dfly: staging allocation failed");
      bf16_stage_elems = count;
    }
    if (hipMemcpyAsync(bf16_stage, bf16_bytes, count * sizeof(std::uint16_t),
                       hipMemcpyHostToDevice, load_stream) != hipSuccess)
      return Fail(error, "hy4 dfly: weight upload failed");
    void* dev = nullptr;
    std::size_t bytes = 0;
    int rc = 1;
    if (dst_type == HY4_TYPE_Q4_K) {
      if (k % 256 != 0)
        return Fail(error, "hy4 dfly: Q4_K row not a multiple of 256");
      const std::uint64_t sbs = count / 256;
      bytes = sbs * kQ4KBlockBytes;
      if (!DeviceAlloc(reinterpret_cast<std::uint8_t**>(&dev), bytes,
                       &d->allocations_))
        return Fail(error, "hy4 dfly: weight allocation failed");
      rc = hy4_quantize_q4_k_bf16(bf16_stage, sbs, dev, load_stream);
    } else {
      if (k % 32 != 0)
        return Fail(error, "hy4 dfly: row not a multiple of 32");
      const std::uint64_t blocks = count / 32;
      bytes = blocks * kQ8BlockBytes;
      if (!DeviceAlloc(reinterpret_cast<std::uint8_t**>(&dev), bytes,
                       &d->allocations_))
        return Fail(error, "hy4 dfly: weight allocation failed");
      rc = hy4_quantize_q8_0_bf16(bf16_stage, blocks, dev, load_stream);
    }
    if (rc != 0 || hipStreamSynchronize(load_stream) != hipSuccess)
      return Fail(error, "hy4 dfly: weight quantization failed");
    d->resident_bytes_ += bytes;
    t->data = dev;
    t->type = dst_type;
    t->dims = {k, m};
    return true;
  };
  std::vector<float> host;
  auto upload_f32 = [&](std::uint64_t m, std::uint64_t k, Tensor* t) -> bool {
    void* dev = nullptr;
    const std::size_t bytes = host.size() * sizeof(float);
    if (!DeviceAlloc(reinterpret_cast<std::uint8_t**>(&dev), bytes,
                     &d->allocations_))
      return Fail(error, "hy4 dfly: weight allocation failed");
    if (hipMemcpy(dev, host.data(), bytes, hipMemcpyHostToDevice) != hipSuccess)
      return Fail(error, "hy4 dfly: weight upload failed");
    d->resident_bytes_ += bytes;
    t->data = dev;
    t->type = HY4_TYPE_F32;
    t->dims = {k, m};
    return true;
  };
  auto matrix = [&](const std::string& name, std::uint64_t m, std::uint64_t k,
                    Tensor* t, bool q4k = false) {
    const std::uint8_t* raw = nullptr;
    std::uint64_t count = 0;
    if (!st.RawBf16(name, {m, k}, &raw, &count, error))
      return false;
    const bool use_q4k = q4k && k % 256 == 0;
    return upload_bf16(raw, m, k, use_q4k ? HY4_TYPE_Q4_K : HY4_TYPE_Q8_0, t);
  };
  auto vector = [&](const std::string& name, std::uint64_t n, Tensor* t) {
    return st.Read(name, {n}, &host, error) && upload_f32(1, n, t);
  };
  auto load_kv_b = [&](const std::string& name, Tensor* wk_b,
                       Tensor* wv_b) -> bool {
    const std::uint8_t* kv_b_raw = nullptr;
    std::uint64_t kv_b_count = 0;
    if (!st.RawBf16(name, {kHeads * (kNope + kHeadV), kKvLora}, &kv_b_raw,
                    &kv_b_count, error))
      return false;
    const auto* kv_b = reinterpret_cast<const std::uint16_t*>(kv_b_raw);
    std::vector<std::uint16_t> wk_bf16(std::size_t{kHeads} * kKvLora * kNope);
    for (std::uint32_t h = 0; h < kHeads; ++h) {
      for (std::uint32_t r = 0; r < kNope; ++r) {
        const std::uint16_t* row =
            kv_b + (std::size_t{h} * (kNope + kHeadV) + r) * kKvLora;
        for (std::uint32_t m = 0; m < kKvLora; ++m)
          wk_bf16[(std::size_t{h} * kKvLora + m) * kNope + r] = row[m];
      }
    }
    if (!upload_bf16(wk_bf16.data(), std::uint64_t{kHeads} * kKvLora, kNope,
                     HY4_TYPE_Q8_0, wk_b))
      return false;
    std::vector<std::uint16_t> wv_bf16(std::size_t{kHeads} * kHeadV * kKvLora);
    for (std::uint32_t h = 0; h < kHeads; ++h) {
      std::memcpy(wv_bf16.data() + std::size_t{h} * kHeadV * kKvLora,
                  kv_b + (std::size_t{h} * (kNope + kHeadV) + kNope) * kKvLora,
                  std::size_t{kHeadV} * kKvLora * sizeof(std::uint16_t));
    }
    return upload_bf16(wv_bf16.data(), std::uint64_t{kHeads} * kHeadV, kKvLora,
                       HY4_TYPE_Q8_0, wv_b);
  };

  const std::string layer_top = is_b6 ? "model.layers." : "model.dfly_layers.";
  const std::string root = is_b6 ? "model." : "model.dfly_layers.";
  d->layers_.resize(n_layers);
  for (std::uint32_t i = 0; i < n_layers; ++i) {
    LayerWeights& l = d->layers_[i];
    const std::string p = layer_top + std::to_string(i) + ".";
    const std::string a = p + "self_attn.";
    bool ok =
        vector(p + "input_layernorm.weight", kHidden, &l.attn_norm) &&
        matrix(a + "q_a_proj.weight", kQLora, kHidden, &l.q_a) &&
        vector(a + "q_a_layernorm.weight", kQLora, &l.q_a_norm) &&
        matrix(a + "q_b_proj.weight", kHeads * kHeadK, kQLora, &l.q_b) &&
        matrix(a + "kv_a_proj_with_mqa.weight", kLatent, kHidden, &l.kv_a) &&
        vector(a + "kv_a_layernorm.weight", kKvLora, &l.kv_a_norm) &&
        matrix(a + "linear_gate.weight", kHeads * kHeadV, kHidden, &l.gate,
               true) &&
        matrix(a + "o_proj.weight", kHidden, kHeads * kHeadV, &l.o, true) &&
        vector(a + "post_proj_norm.weight", kHidden, &l.post_proj_norm) &&
        vector(a + "learnable_sink_param", kHeads, &l.sinks) &&
        vector(p + "post_attention_layernorm.weight", kHidden, &l.ffn_norm) &&
        load_kv_b(a + "kv_b_proj.weight", &l.wk_b, &l.wv_b);
    if (!ok)
      return nullptr;
    if (d->is_moe_) {
      const std::uint32_t E = d->moe_num_experts_;
      const std::uint32_t F = d->moe_inter_;
      const std::uint32_t L = d->moe_latent_;
      const std::string m = p + "mlp.";
      ok = st.Read(m + "gate.weight", {E, kHidden}, &host, error) &&
           upload_f32(E, kHidden, &l.gate_inp) &&
           vector(m + "expert_bias", E, &l.exp_bias) &&
           matrix(m + "routed_expert_down_proj.weight", L, kHidden,
                  &l.routed_down) &&
           matrix(m + "routed_expert_up_proj.weight", kHidden, L,
                  &l.routed_up) &&
           matrix(m + "shared_experts.gate_proj.weight", F, kHidden,
                  &l.gate_shexp, true) &&
           matrix(m + "shared_experts.up_proj.weight", F, kHidden, &l.up_shexp,
                  true) &&
           matrix(m + "shared_experts.down_proj.weight", kHidden, F,
                  &l.down_shexp, true) &&
           vector(m + "combine_output_norm.weight", kHidden, &l.combine_norm);
      if (!ok)
        return nullptr;
      const std::uint8_t* gu_raw = nullptr;
      std::uint64_t gu_count = 0;
      if (!st.RawBf16(m + "experts.gate_up_proj", {E, 2 * F, L}, &gu_raw,
                      &gu_count, error))
        return nullptr;
      const std::size_t exp_elems = std::size_t{F} * L;
      const auto* gu = reinterpret_cast<const std::uint16_t*>(gu_raw);
      std::vector<std::uint16_t> gate_bf16(std::size_t{E} * exp_elems);
      std::vector<std::uint16_t> up_bf16(std::size_t{E} * exp_elems);
      for (std::uint32_t e = 0; e < E; ++e) {
        std::memcpy(gate_bf16.data() + std::size_t{e} * exp_elems,
                    gu + std::size_t{e} * 2 * exp_elems,
                    exp_elems * sizeof(std::uint16_t));
        std::memcpy(up_bf16.data() + std::size_t{e} * exp_elems,
                    gu + (std::size_t{e} * 2 + 1) * exp_elems,
                    exp_elems * sizeof(std::uint16_t));
      }
      if (!upload_bf16(gate_bf16.data(), std::uint64_t{E} * F, L, HY4_TYPE_Q4_K,
                       &l.gate_exps) ||
          !upload_bf16(up_bf16.data(), std::uint64_t{E} * F, L, HY4_TYPE_Q4_K,
                       &l.up_exps))
        return nullptr;
      const std::uint8_t* dn_raw = nullptr;
      std::uint64_t dn_count = 0;
      if (!st.RawBf16(m + "experts.down_proj", {E, L, F}, &dn_raw, &dn_count,
                      error) ||
          !upload_bf16(dn_raw, std::uint64_t{E} * L, F, HY4_TYPE_Q4_K,
                       &l.down_exps))
        return nullptr;
    } else {
      ok = matrix(p + "mlp.gate_proj.weight", kInter, kHidden, &l.ffn_gate,
                  true) &&
           matrix(p + "mlp.up_proj.weight", kInter, kHidden, &l.ffn_up, true) &&
           matrix(p + "mlp.down_proj.weight", kHidden, kInter, &l.ffn_down,
                  true);
      if (!ok)
        return nullptr;
    }
  }
  const std::string final_norm_name =
      is_b6 ? (root + "norm.weight") : (root + "final_norm.weight");
  const std::string corr =
      root + (d->from_anchor_ ? "logit_correction." : "hidden_correction.");
  bool ok =
      vector(root + "mtp_fusion.enorm.weight", kHidden, &d->fuse_enorm_) &&
      vector(root + "mtp_fusion.hnorm.weight", kHidden, &d->fuse_hnorm_) &&
      matrix(root + "mtp_fusion.eh_proj.weight", kHidden, 2 * kHidden,
             &d->fuse_eh_, true) &&
      vector(root + "mtp_fusion.gate", kHidden, &d->fuse_gate_) &&
      vector(corr + "hidden_norm.weight", kHidden, &d->corr_hnorm_) &&
      vector(corr + "embed_norm.weight", kHidden, &d->corr_enorm_) &&
      matrix(corr + "gate_proj.weight", kHidden, 2 * kHidden, &d->corr_gate_,
             true) &&
      matrix(corr + "up_proj.weight", kHidden, 2 * kHidden, &d->corr_up_,
             true) &&
      vector(final_norm_name, kHidden, &d->final_norm_);
  if (!ok) return nullptr;
  if (d->from_anchor_) {
    ok = vector(root + "mtp_fusion.gate1", kHidden, &d->fuse_gate1_) &&
         vector(root + "mtp_fusion.gate2", kHidden, &d->fuse_gate2_) &&
         matrix(corr + "down_proj.weight", kLcRank, kHidden, &d->lc_down_) &&
         matrix(corr + "out_proj.weight", c.n_vocab, kLcRank, &d->lc_out_) &&
         st.Read(corr + "slot_scale", {kLcSlots}, &host, error);
    if (!ok)
      return nullptr;
    // low += low * (scale - 1), as rows hy4_mul_add repeats over the sessions.
    const std::vector<float> scale = host;
    host.resize(std::size_t{kLcSlots} * kLcRank);
    for (std::uint32_t k = 0; k < kLcSlots; ++k)
      std::fill_n(host.begin() + k * kLcRank, kLcRank, scale[k] - 1.0f);
    if (!upload_f32(kLcSlots, kLcRank, &d->lc_scale_))
      return nullptr;
  } else if (!matrix(corr + "down_proj.weight", kHidden, kHidden,
                     &d->corr_down_, true)) {
    return nullptr;
  }
  if (d->has_ac_) {
    const std::string ac = root + "hidden_correction.attention.";
    ok = matrix(ac + "q_in.weight", kQLora, 2 * kHidden, &d->ac_q_in_, true) &&
         vector(ac + "q_a_layernorm.weight", kQLora, &d->ac_q_a_norm_) &&
         matrix(ac + "q_b_proj.weight", kHeads * kHeadK, kQLora, &d->ac_q_b_,
                true) &&
         matrix(ac + "kv_in.weight", kLatent, 2 * kHidden, &d->ac_kv_in_,
                true) &&
         vector(ac + "kv_a_layernorm.weight", kKvLora, &d->ac_kv_a_norm_) &&
         load_kv_b(ac + "kv_b_proj.weight", &d->ac_wk_b_, &d->ac_wv_b_) &&
         matrix(ac + "o_proj.weight", kHidden, kHeads * kHeadV, &d->ac_o_,
                true) &&
         vector(ac + "learnable_sink_param", kHeads, &d->ac_sinks_) &&
         st.Read(ac + "block_gate.weight", {kHeads, 2 * kHidden}, &host,
                 error) &&
         upload_f32(kHeads, 2 * kHidden, &d->ac_block_gate_) &&
         st.Read(ac + "block_gate_bias", {kHeads, 16}, &host, error) &&
         upload_f32(kHeads, 16, &d->ac_block_gate_bias_) &&
         st.Read(ac + "block_rel_bias", {kHeads, 16}, &host, error) &&
         upload_f32(kHeads, 16, &d->ac_block_rel_bias_) &&
         vector(ac + "block_sink", kHeads, &d->ac_block_sink_);
    if (!ok)
      return nullptr;
  }
  if (d->has_confidence_) {
    const std::uint64_t inputs = kHidden + (d->from_anchor_ ? kLcRank : 0);
    ok = st.Read(root + "confidence_head.proj.weight", {1, inputs}, &host,
                 error);
    if (ok && d->from_anchor_) {
      const std::vector<float> weight = host;
      host.assign(weight.begin() + kHidden, weight.end());
      ok = upload_f32(1, kLcRank, &d->confidence_lc_w_);
      host.assign(weight.begin(), weight.begin() + kHidden);
    }
    ok = ok && upload_f32(1, kHidden, &d->confidence_w_) &&
         st.Read(root + "confidence_head.proj.bias", {1}, &host, error);
    if (!ok)
      return nullptr;
    d->confidence_b_ = host[0];
  }

  Buffers& b = *d->buf_;
  b.max_sel = c.idx_top_k / c.kpool * c.kpool;
  b.attn_work_floats = hy4_dfly_attention_work(kBlock, kHeads);
  std::vector<void*>* own = &d->allocations_;
  constexpr std::size_t R = std::size_t{kMaxSessions} * kBlock;
  constexpr std::size_t S = kMaxSessions;
  ok = DeviceAlloc(&b.tokens, R, own) && DeviceAlloc(&b.pos, R, own) &&
       DeviceAlloc(&b.iota, b.max_sel, own) && DeviceAlloc(&b.prev, S, own) &&
       DeviceAlloc(&b.best, S, own) &&
       DeviceAlloc(&b.best_work, hy4_argmax_work_floats(), own) &&
       DeviceAlloc(&b.conf, S, own) && DeviceAlloc(&b.x, R * kHidden, own) &&
       DeviceAlloc(&b.xn, R * kHidden, own) &&
       DeviceAlloc(&b.y, R * kHidden, own) &&
       DeviceAlloc(&b.cat, S * 2 * kHidden, own) &&
       DeviceAlloc(&b.f, S * kHidden, own) &&
       DeviceAlloc(&b.qr, R * kQLora, own) &&
       DeviceAlloc(&b.q, R * kHeads * kHeadK, own) &&
       DeviceAlloc(&b.kva, R * kLatent, own) &&
       DeviceAlloc(&b.qfull, R * kHeads * kLatent, own) &&
       DeviceAlloc(&b.attn_work, b.attn_work_floats, own) &&
       DeviceAlloc(&b.att, R * kHeads * kKvLora, own) &&
       DeviceAlloc(&b.attv, R * kHeads * kHeadV, own) &&
       DeviceAlloc(&b.gate, R * kHeads * kHeadV, own) &&
       DeviceAlloc(&b.ffa, R * kInter, own) &&
       DeviceAlloc(&b.ffb, R * kInter, own) &&
       DeviceAlloc(&b.ffc, R * kInter, own) &&
       DeviceAlloc(&b.hs, S * kHidden, own) &&
       DeviceAlloc(&b.hk, S * kHidden, own) &&
       DeviceAlloc(&b.logits, S * c.n_vocab, own);
  if (ok && d->is_moe_) {
    ok = DeviceAlloc(&b.moe_latent, R * d->moe_latent_, own) &&
         DeviceAlloc(&b.moe_shared, R * kHidden, own) &&
         DeviceAlloc(&b.moe_sum, R * d->moe_latent_, own) &&
         DeviceAlloc(&b.moe_logits, R * d->moe_num_experts_, own) &&
         DeviceAlloc(&b.moe_ids, R * d->moe_top_k_, own) &&
         DeviceAlloc(&b.moe_w, R * d->moe_top_k_, own) &&
         DeviceAlloc(&b.moe_plan, hy4_expert_plan_ints(), own);
  }
  if (ok && d->has_ac_) {
    ok = DeviceAlloc(&b.ac_block_kv, S * kBlock * kLatent, own) &&
         DeviceAlloc(&b.ac_gate_raw, S * kHeads, own) &&
         DeviceAlloc(&b.ac_pos, S, own);
  }
  if (ok && d->from_anchor_) {
    ok = DeviceAlloc(&b.low, S * kLcRank, own) &&
         DeviceAlloc(&b.conf_h, S, own) &&
         DeviceAlloc(&b.lc_delta, S * c.n_vocab, own);
  }
  if (!ok) {
    Fail(error, "hy4 dfly: scratch allocation failed");
    return nullptr;
  }
  if (hipHostMalloc(reinterpret_cast<void**>(&d->io_), sizeof(HostIo)) !=
      hipSuccess) {
    d->io_ = nullptr;
    Fail(error, "hy4 dfly: pinned allocation failed");
    return nullptr;
  }
  d->io_->table_new = nullptr;
  const Tensor& out = target.weights().output;
  d->head_ = out;
  // Drafts read a Q4_K copy of the trunk's LM head (nearly half the bytes of
  // Q8_0 and a quarter of binary16/BF16); proposals are verified by the exact
  // trunk head.
  if ((out.type == HY4_TYPE_F16 || out.type == HY4_TYPE_BF16 ||
       out.type == HY4_TYPE_Q8_0 || out.type == kTypeExl3) &&
      out.dims.size() >= 2 && out.dims[0] % 256 == 0) {
    const std::uint64_t superblocks = out.dims[0] * out.dims[1] / 256;
    void* q4k = nullptr;
    if (!DeviceAlloc(reinterpret_cast<std::uint8_t**>(&q4k),
                     superblocks * kQ4KBlockBytes, own)) {
      Fail(error, "hy4 dfly: head allocation failed");
      return nullptr;
    }
    void* tmp_q8 = nullptr;
    const void* q8_src = out.data;
    if (out.type == kTypeExl3) {
      const std::size_t q8_bytes = exl3::rocm::Exl3Q8Bytes(out.exl3);
      if (mbufo::hip::AllocateDevice(&tmp_q8, q8_bytes) != hipSuccess ||
          !exl3::rocm::Exl3DequantizeQ8(out.exl3, 0, tmp_q8, load_stream)) {
        if (tmp_q8)
          (void)hipFree(tmp_q8);
        Fail(error, "hy4 dfly: EXL3 head expansion failed");
        return nullptr;
      }
      q8_src = tmp_q8;
    }
    const int quantized =
        out.type == HY4_TYPE_F16
            ? hy4_quantize_q4_k_half(
                  static_cast<const std::uint16_t*>(out.data), superblocks, q4k,
                  load_stream)
        : out.type == HY4_TYPE_BF16
            ? hy4_quantize_q4_k_bf16(
                  static_cast<const std::uint16_t*>(out.data), superblocks, q4k,
                  load_stream)
            : hy4_quantize_q4_k_q8_0(q8_src, superblocks, q4k, load_stream);
    const hipError_t sync_rc = hipStreamSynchronize(load_stream);
    if (tmp_q8)
      (void)hipFree(tmp_q8);
    if (quantized != 0 || sync_rc != hipSuccess) {
      Fail(error, "hy4 dfly: head quantization failed");
      return nullptr;
    }
    d->head_.data = q4k;
    d->head_.type = HY4_TYPE_Q4_K;
    d->resident_bytes_ += superblocks * kQ4KBlockBytes;
  }
  d->head_rows_ = c.n_vocab;
  if ((d->head_.type == HY4_TYPE_Q4_K || d->head_.type == HY4_TYPE_Q8_0) &&
      kHeadPrefix < c.n_vocab) {
    d->head_rows_ = kHeadPrefix;
    d->row_bytes_ = d->head_.type == HY4_TYPE_Q4_K
                        ? std::uint64_t{kHidden} / 256 * kQ4KBlockBytes
                        : std::uint64_t{kHidden} / 32 * kQ8BlockBytes;
    d->table_capacity_ =
        std::min<std::uint32_t>(kTableRows, c.n_vocab - kHeadPrefix);
    d->tables_.reserve(kMaxSessions);
    if (!d->AddTable() ||
        !DeviceAlloc(&b.table_new,
                     std::size_t{kMaxSessions} * d->table_capacity_, own) ||
        hipHostMalloc(reinterpret_cast<void**>(&d->io_->table_new),
                      std::size_t{kMaxSessions} * d->table_capacity_ *
                          sizeof(std::int32_t)) != hipSuccess) {
      Fail(error, "hy4 dfly: head table allocation failed");
      return nullptr;
    }
  }
  std::vector<std::int32_t> iota(b.max_sel);
  std::iota(iota.begin(), iota.end(), 0);
  if (hipMemcpy(b.iota, iota.data(), iota.size() * sizeof(std::int32_t), hipMemcpyHostToDevice) != hipSuccess) {
    Fail(error, "hy4 dfly: upload failed");
    return nullptr;
  }
  return d;
}

bool Drafter::AddTable() {
  Table table;
  if (!DeviceAlloc(reinterpret_cast<std::uint8_t**>(&table.rows),
                   table_capacity_ * row_bytes_, &allocations_))
    return false;
  if (from_anchor_) {
    if (!DeviceAlloc(reinterpret_cast<std::uint8_t**>(&table.lc_rows),
                     table_capacity_ * kLcRowBytes, &allocations_))
      return false;
    resident_bytes_ += table_capacity_ * kLcRowBytes;
  }
  table.in.assign(target_.config().n_vocab, 0);
  tables_.push_back(std::move(table));
  resident_bytes_ += table_capacity_ * row_bytes_;
  return true;
}

Drafter::Table* Drafter::TableFor(const Session& session) {
  for (Table& t : tables_) {
    if (t.session == &session)
      return &t;
  }
  // A session's first draft: a new table while there is room for one, else
  // the one used longest ago, never one this batch uses. Load reserves
  // kMaxSessions tables, so pointers into tables_ stay valid.
  if (tables_.size() < kMaxSessions && tables_.back().session != nullptr)
    (void)AddTable();
  Table* pick = nullptr;
  for (Table& t : tables_) {
    if (t.used == batches_ && t.session != nullptr)
      continue;
    if (t.session == nullptr) {
      pick = &t;
      break;
    }
    if (pick == nullptr || t.used < pick->used)
      pick = &t;
  }
  if (pick == nullptr)
    return nullptr;
  for (const std::int32_t t : pick->ids)
    pick->in[t] = 0;
  pick->ids.clear();
  pick->synced = 0;
  pick->session = &session;
  return pick;
}

bool Drafter::SyncTable(Table& table, const Session& session,
                        std::uint32_t slot, std::string* error) {
  const std::vector<std::int32_t>& history = session.History();
  if (history.size() < table.synced) {
    for (const std::int32_t t : table.ids)
      table.in[t] = 0;
    table.ids.clear();
    table.synced = 0;
  }
  std::int32_t* host_new = io_->table_new + std::size_t{slot} * table_capacity_;
  std::int32_t* dev_new = buf_->table_new + std::size_t{slot} * table_capacity_;
  std::uint32_t added = 0;
  const auto vocab = static_cast<std::int32_t>(table.in.size());
  for (std::size_t i = table.synced; i < history.size(); ++i) {
    const std::int32_t t = history[i];
    if (t < static_cast<std::int32_t>(head_rows_) || t >= vocab || table.in[t])
      continue;
    if (table.ids.size() + added == table_capacity_)
      break;
    table.in[t] = 1;
    host_new[added++] = t;
  }
  table.synced = history.size();
  if (added == 0)
    return true;
  hipStream_t st = target_.stream();
  HY4_CHECK(hipMemcpyAsync(dev_new, host_new, added * sizeof(std::int32_t),
                           hipMemcpyHostToDevice, st));
  HY4_CHECK(hy4_gather_rows(
      head_.data, row_bytes_, dev_new, added,
      static_cast<std::uint8_t*>(table.rows) + table.ids.size() * row_bytes_,
      st));
  if (from_anchor_)
    HY4_CHECK(hy4_gather_rows(lc_out_.data, kLcRowBytes, dev_new, added,
                              static_cast<std::uint8_t*>(table.lc_rows) +
                                  table.ids.size() * kLcRowBytes,
                              st));
  table.ids.insert(table.ids.end(), host_new, host_new + added);
  return true;
}

bool Drafter::Draft(const Session& session, std::int32_t anchor, std::uint32_t count, float min_accept,
                    std::vector<std::int32_t>* drafts, std::string* error) {
  const Session* sessions[] = {&session};
  std::vector<std::int32_t>* out[] = {drafts};
  return DraftBatch(sessions, std::span(&anchor, 1), std::span(&count, 1),
                    min_accept, out, error);
}

bool Drafter::DraftBatch(std::span<const Session* const> sessions,
                         std::span<const std::int32_t> anchors,
                         std::span<const std::uint32_t> counts,
                         float min_accept,
                         std::span<std::vector<std::int32_t>* const> drafts,
                         std::string* error, std::uint32_t total_budget,
                         float min_accept_first,
                         std::span<const std::vector<std::int32_t>> forced) {
  const auto ns = static_cast<std::uint32_t>(sessions.size());
  if (ns == 0)
    return true;
  if (ns > kMaxSessions || anchors.size() != ns || counts.size() != ns ||
      drafts.size() != ns || (!forced.empty() && forced.size() != ns))
    return Fail(error, "hy4 dfly: bad draft batch");
  std::uint32_t max_count = 0;
  for (std::uint32_t s = 0; s < ns; ++s) {
    drafts[s]->clear();
    if (counts[s] >= block_size_)
      return Fail(error, "hy4 dfly: draft count exceeds block size");
    if (!sessions[s]->TapsReady())
      return Fail(error, "hy4 dfly: the session has no taps at its frontier");
    if (sessions[s]->Position() == 0)
      return Fail(error, "hy4 dfly: no frontier to draft from");
    for (std::uint32_t r = 0; r < s; ++r)
      if (sessions[r] == sessions[s])
        return Fail(error, "hy4 dfly: a session twice in one draft batch");
    max_count = std::max(max_count, counts[s]);
  }
  if (max_count == 0)
    return true;
  // The slot that predicts the token at a + k is k - shift. The block is
  // causal, so it needs no slot past the last draft's.
  const std::uint32_t shift = from_anchor_ ? 1 : 0;
  const std::uint32_t B = max_count + 1 - shift;
  const Config& c = target_.config();
  const Weights& tw = target_.weights();
  Buffers& b = *buf_;
  hipStream_t st = target_.stream();
  const Exec ex{st, target_.blas_, false, target_.gemv_scratch_,
                target_.exl3_scratch_.xh ? &target_.exl3_scratch_ : nullptr};
  // Session s's block is rows s * B .. s * B + B - 1.
  const std::uint32_t n = ns * B;
  ++batches_;
  Table* tables[kMaxSessions] = {};
  if (table_capacity_ != 0) {
    for (std::uint32_t s = 0; s < ns; ++s) {
      // Without a table to spare, the session scores the head's prefix only.
      tables[s] = TableFor(*sessions[s]);
      if (tables[s] == nullptr)
        continue;
      if (!SyncTable(*tables[s], *sessions[s], s, error))
        return false;
      tables[s]->used = batches_;
    }
  }

  HostIo& io = *io_;
  for (std::uint32_t s = 0; s < ns; ++s) {
    const std::uint32_t a = sessions[s]->Position();  // the anchor's position
    for (std::uint32_t i = 0; i < B; ++i) {
      io.tokens[s * B + i] = i == 0 ? anchors[s] : mask_token_;
      io.pos[s * B + i] = static_cast<std::int32_t>(a + i) +
                          sessions[s]->RopeDelta();  // text after any image
    }
  }
  HY4_CHECK(hipMemcpyAsync(b.tokens, io.tokens, n * sizeof(std::int32_t),
                           hipMemcpyHostToDevice, st));
  HY4_CHECK(hipMemcpyAsync(b.pos, io.pos, n * sizeof(std::int32_t),
                           hipMemcpyHostToDevice, st));
  HY4_CHECK(hy4_embed_q8_0(tw.tok_embd.data, b.tokens, n, kHidden, b.x, st));

  // MTP fusion into each anchor slot: x[0] += gate * eh(enorm(E(anchor)) ::
  // hnorm(h)). DFly2.1 adds the same vector to slots 1 and 2, each through its
  // own gate.
  for (std::uint32_t s = 0; s < ns; ++s) {
    float* cat = b.cat + std::size_t{s} * 2 * kHidden;
    HY4_CHECK(hy4_rms_norm(b.x + std::size_t{s} * B * kHidden,
                           fuse_enorm_.f32(), cat, 1, kHidden, kHidden, kEps,
                           st));
    HY4_CHECK(hy4_rms_norm(sessions[s]->TapHidden(), fuse_hnorm_.f32(),
                           cat + kHidden, 1, kHidden, kHidden, kEps, st));
  }
  if (!MatVec(fuse_eh_, b.cat, b.f, kHidden, 2 * kHidden, ns, ex, error))
    return false;
  const Tensor* gates[] = {&fuse_gate_, &fuse_gate1_, &fuse_gate2_};
  const std::uint32_t fused = from_anchor_ ? std::min(B, 3u) : 1u;
  for (std::uint32_t s = 0; s < ns; ++s)
    for (std::uint32_t i = 0; i < fused; ++i)
      HY4_CHECK(hy4_mul_add(b.x + (std::size_t{s} * B + i) * kHidden,
                            b.f + std::size_t{s} * kHidden, gates[i]->f32(),
                            kHidden, kHidden, st));

  const float base = c.rope_base;
  const float scale = 1.0f / std::sqrt(static_cast<float>(kHeadK));
  float* x_buf = b.x;
  float* y_buf = b.y;
  const auto n_layers = static_cast<std::uint32_t>(layers_.size());
  for (std::uint32_t i = 0; i < n_layers; ++i) {
    const LayerWeights& l = layers_[i];
    const std::uint32_t tl = target_layers_[i];
    HY4_CHECK(hy4_rms_norm(x_buf, l.attn_norm.f32(), b.xn, n, kHidden, kHidden,
                           kEps, st));
    if (!MatVecPair(l.q_a, b.qr, kQLora, l.kv_a, b.kva, kLatent, b.xn, kHidden,
                    n, ex, error))
      return false;
    HY4_CHECK(hy4_mla_prep(b.qr, l.q_a_norm.f32(), kQLora, b.kva,
                           l.kv_a_norm.f32(), kKvLora, kLatent, b.pos, nullptr,
                           kRope, base, kEps, n, st));
    if (!MatVec(l.q_b, b.qr, b.q, kHeads * kHeadK, kQLora, n, ex, error))
      return false;
    HY4_CHECK(hy4_rope_3d_copy(b.q, b.pos, nullptr, n, kHeads,
                               std::uint64_t{kHeads} * kHeadK, kHeadK, kNope,
                               kRope, base, b.qfull + kKvLora,
                               std::uint64_t{kHeads} * kLatent, kLatent, st));
    HY4_CHECK(hy4_gemv_q8_0_grouped(l.wk_b.data, b.q, b.qfull, kKvLora, kNope,
                                    kHeads, n, std::uint64_t{kHeads} * kHeadK,
                                    kHeadK, std::uint64_t{kHeads} * kLatent,
                                    kLatent, st));

    for (std::uint32_t s = 0; s < ns; ++s) {
      const Session& session = *sessions[s];
      const std::uint32_t a = session.Position();
      const std::int32_t frontier = static_cast<std::int32_t>(a) - 1;
      // Keys: the target's latent rows at its selection for the frontier
      // (or every earlier position), then the block's own rows up to the
      // query's.
      std::uint32_t sel_count = 0;
      const std::int32_t* sel = session.TapSelection(i, &sel_count);
      if (!sel) {
        sel = b.iota;
        sel_count = std::min(a, b.max_sel);
      }
      const float* qfull = b.qfull + std::size_t{s} * B * kHeads * kLatent;
      const float* kva = b.kva + std::size_t{s} * B * kLatent;
      float* att = b.att + std::size_t{s} * B * kHeads * kKvLora;
      HY4_CHECK(hy4_dfly_attention_kv(
          qfull, session.KvRows(tl), session.KvRing(tl), session.KvMode(), sel,
          sel_count, frontier, kva, l.sinks.f32(), scale, att, B, kHeads,
          kLatent, kKvLora, b.attn_work, b.attn_work_floats, st));
    }
    HY4_CHECK(hy4_gemv_q8_0_grouped(l.wv_b.data, b.att, b.attv, kHeadV, kKvLora, kHeads, n,
                                    std::uint64_t{kHeads} * kKvLora, kKvLora, std::uint64_t{kHeads} * kHeadV, kHeadV,
                                    st));
    if (!MatVecGate(l.gate, b.xn, b.gate, b.attv, kHeads * kHeadV, kHidden, n,
                    ex, error))
      return false;
    if (!MatVec(l.o, b.attv, y_buf, kHidden, kHeads * kHeadV, n, ex, error))
      return false;
    HY4_CHECK(hy4_rms_norm_add(y_buf, l.post_proj_norm.f32(), x_buf, n, kHidden,
                               kEps, st));

    HY4_CHECK(hy4_rms_norm(x_buf, l.ffn_norm.f32(), b.xn, n, kHidden, kHidden,
                           kEps, st));
    if (is_moe_) {
      const std::uint32_t F = moe_inter_;
      const std::uint32_t L = moe_latent_;
      const std::uint32_t K = moe_top_k_;
      if (!SwigluVec(l.gate_shexp, l.up_shexp, b.ffa, b.ffb, b.ffc, F, b.xn,
                     kHidden, n, ex, error))
        return false;
      if (!MatVec(l.down_shexp, b.ffc, b.moe_shared, kHidden, F, n, ex, error))
        return false;
      if (!MatVec(l.gate_inp, b.xn, b.moe_logits, moe_num_experts_, kHidden, n,
                  ex, error))
        return false;
      HY4_CHECK(hy4_route(b.moe_logits, l.exp_bias.f32(), b.moe_ids, b.moe_w, n,
                          moe_num_experts_, K, 1, moe_route_scale_, st));
      if (!MatVec(l.routed_down, b.xn, b.moe_latent, L, kHidden, n, ex, error))
        return false;
      const std::uint64_t exp_bytes =
          std::uint64_t{F} * L / 256 * kQ4KBlockBytes;
      constexpr std::uint32_t kMoeChunk = 12;
      for (std::uint32_t r0 = 0; r0 < n; r0 += kMoeChunk) {
        const std::uint32_t nc = std::min(kMoeChunk, n - r0);
        const std::uint32_t slots = nc * K;
        const std::int32_t* ids_c = b.moe_ids + std::size_t{r0} * K;
        const float* w_c = b.moe_w + std::size_t{r0} * K;
        const float* lat_c = b.moe_latent + std::size_t{r0} * L;
        float* sum_c = b.moe_sum + std::size_t{r0} * L;
        const std::int32_t* plan = nullptr;
        if (nc > 1) {
          HY4_CHECK(hy4_expert_plan(ids_c, slots, b.moe_plan, st));
          plan = b.moe_plan;
        }
        HY4_CHECK(hy4_gemv_experts(HY4_TYPE_Q4_K, l.gate_exps.data,
                                   l.up_exps.data, exp_bytes, lat_c, K, ids_c,
                                   plan, w_c, moe_swiglu_limit_, b.ffc, F, L,
                                   slots, nc, st));
        HY4_CHECK(hy4_gemv_experts(HY4_TYPE_Q4_K, l.down_exps.data, nullptr,
                                   exp_bytes, b.ffc, 1, ids_c, plan, nullptr,
                                   0.0f, b.ffa, L, F, slots, nc, st));
        HY4_CHECK(hy4_sum_slots(b.ffa, sum_c, nc, K, L, st));
      }
      if (!MatVecAdd(l.routed_up, b.moe_sum, b.moe_shared, y_buf, kHidden, L, n,
                     ex, error))
        return false;
      HY4_CHECK(hy4_rms_norm_add(y_buf, l.combine_norm.f32(), x_buf, n, kHidden,
                                 kEps, st));
    } else {
      if (!SwigluVec(l.ffn_gate, l.ffn_up, b.ffa, b.ffb, b.ffc, kInter, b.xn,
                     kHidden, n, ex, error))
        return false;
      if (!MatVecAdd(l.ffn_down, b.ffc, x_buf, y_buf, kHidden, kInter, n, ex,
                     error))
        return false;
      std::swap(x_buf, y_buf);
    }
  }
  HY4_CHECK(hy4_rms_norm(x_buf, final_norm_.f32(), b.xn, n, kHidden, kHidden,
                         kEps, st));

  // If AttentiveCorrection is present, populate slot 0's block key from
  // [norm(b.xn[0]); norm(E(anchor))] so slots k >= 1 can attend to slot 0.
  if (has_ac_) {
    for (std::uint32_t s = 0; s < ns; ++s) {
      io.prev0[s] = anchors[s];
      io.ac_pos0[s] = io.pos[s * B + 0];
      HY4_CHECK(hipMemcpyAsync(
          b.hs + std::size_t{s} * kHidden, b.xn + std::size_t{s} * B * kHidden,
          kHidden * sizeof(float), hipMemcpyDeviceToDevice, st));
    }
    HY4_CHECK(hipMemcpyAsync(b.prev, io.prev0, ns * sizeof(std::int32_t),
                             hipMemcpyHostToDevice, st));
    HY4_CHECK(hipMemcpyAsync(b.ac_pos, io.ac_pos0, ns * sizeof(std::int32_t),
                             hipMemcpyHostToDevice, st));
    HY4_CHECK(hy4_embed_q8_0(tw.tok_embd.data, b.prev, ns, kHidden, b.y, st));
    HY4_CHECK(hy4_rms_norm_pair_cat(b.hs, corr_hnorm_.f32(), b.y,
                                    corr_enorm_.f32(), b.cat, ns, kHidden, kEps,
                                    st));
    if (!MatVec(ac_kv_in_, b.cat, b.kva, kLatent, 2 * kHidden, ns, ex, error))
      return false;
    HY4_CHECK(hy4_rms_norm(b.kva, ac_kv_a_norm_.f32(), b.kva, ns, kKvLora,
                           kLatent, kEps, st));
    HY4_CHECK(hy4_rope_3d(b.kva, b.ac_pos, nullptr, ns, 1, kLatent, kLatent,
                          kKvLora, kRope, base, st));
    for (std::uint32_t s = 0; s < ns; ++s) {
      HY4_CHECK(hipMemcpyAsync(b.ac_block_kv + std::size_t{s} * B * kLatent,
                               b.kva + std::size_t{s} * kLatent,
                               kLatent * sizeof(float), hipMemcpyDeviceToDevice,
                               st));
    }
  }

  // Draft k is the token at a + k, from its slot's hidden, corrected by the
  // token before it, through the target's LM head. The confidence head reads
  // the corrected hidden, so a slot it stops at skips the LM head. The
  // sessions still drafting share each slot's correction and head.
  std::int32_t prev[kMaxSessions];
  float accept[kMaxSessions];
  bool going[kMaxSessions];
  for (std::uint32_t s = 0; s < ns; ++s) {
    prev[s] = anchors[s];
    accept[s] = 1.0f;
    going[s] = counts[s] > 0;
  }
  // In DFly2.1 (from_anchor_ && !has_ac_), the LM head reads each slot's own
  // hidden b.xn[k - 1] (independent of previous drafted tokens) while only the
  // rank-128 logit correction depends on prev. When drafting one session,
  // compute the 113 MiB Q4_K prefix once across all remaining slots on the
  // first slot that passes confidence instead of re-reading it per drafted
  // token.
  const bool batch_prefix = from_anchor_ && !has_ac_ && ns == 1;
  bool precomputed_prefix = false;
  std::uint32_t prefix_base_slot = 0;
  const std::size_t vstride = c.n_vocab;
  std::uint32_t total_drafted = 0;
  for (std::uint32_t k = 1; k <= max_count; ++k) {
    if (total_budget > 0 && total_drafted >= total_budget)
      break;
    // A forced token is the slot's draft whatever the heads say.
    const auto take_forced = [&](std::uint32_t s) {
      if (forced.empty() || k > forced[s].size())
        return false;
      prev[s] = forced[s][k - 1];
      drafts[s]->push_back(prev[s]);
      ++total_drafted;
      return true;
    };
    std::uint32_t active[kMaxSessions];
    std::uint32_t na = 0;
    bool any_forced = false;
    for (std::uint32_t s = 0; s < ns; ++s) {
      if (!going[s] || k > counts[s])
        continue;
      // Without AttentiveCorrection, a forced slot leaves no state for later
      // slots, so skip its correction and confidence head.
      if (!has_ac_ && take_forced(s)) {
        any_forced = true;
        continue;
      }
      active[na++] = s;
    }
    if (na == 0) {
      if (any_forced)
        continue;
      break;
    }
    for (std::uint32_t j = 0; j < na; ++j) {
      io.prev[j] =
          prev[active[j]];  // read by the copy before the synchronization below
      io.ac_pos[j] = io.pos[active[j] * B + k - shift];
      HY4_CHECK(hipMemcpyAsync(
          b.hs + std::size_t{j} * kHidden,
          b.xn + (std::size_t{active[j]} * B + k - shift) * kHidden,
          kHidden * sizeof(float), hipMemcpyDeviceToDevice, st));
    }
    HY4_CHECK(hipMemcpyAsync(b.prev, io.prev, na * sizeof(std::int32_t),
                             hipMemcpyHostToDevice, st));
    HY4_CHECK(hy4_embed_q8_0(tw.tok_embd.data, b.prev, na, kHidden, b.y, st));
    HY4_CHECK(hy4_rms_norm_pair_cat(b.hs, corr_hnorm_.f32(), b.y,
                                    corr_enorm_.f32(), b.cat, na, kHidden, kEps,
                                    st));
    if (!SwigluVec(corr_gate_, corr_up_, b.ffa, b.ffb, b.ffc, kHidden, b.cat,
                   2 * kHidden, na, ex, error))
      return false;
    // What the LM head reads: the corrected hidden, or in DFly2.1 the slot's
    // own, with the correction added to the logits below.
    float* hk = from_anchor_ ? b.hs : b.hk;
    if (from_anchor_) {
      if (!MatVec(lc_down_, b.ffc, b.low, kLcRank, kHidden, na, ex, error))
        return false;
      HY4_CHECK(hy4_mul_add(b.low, b.low,
                            lc_scale_.f32() + std::size_t{k - 1} * kLcRank,
                            std::uint64_t{na} * kLcRank, kLcRank, st));
    } else if (!MatVecAdd(corr_down_, b.ffc, b.hs, b.hk, kHidden, kHidden, na,
                          ex, error)) {
      return false;
    }
    if (has_ac_) {
      HY4_CHECK(hipMemcpyAsync(b.ac_pos, io.ac_pos, na * sizeof(std::int32_t),
                               hipMemcpyHostToDevice, st));
      if (!MatVecPair(ac_q_in_, b.qr, kQLora, ac_kv_in_, b.kva, kLatent, b.cat,
                      2 * kHidden, na, ex, error))
        return false;
      HY4_CHECK(hy4_mla_prep(b.qr, ac_q_a_norm_.f32(), kQLora, b.kva,
                             ac_kv_a_norm_.f32(), kKvLora, kLatent, b.ac_pos,
                             nullptr, kRope, base, kEps, na, st));
      for (std::uint32_t j = 0; j < na; ++j) {
        const std::uint32_t s = active[j];
        HY4_CHECK(hipMemcpyAsync(
            b.ac_block_kv + (std::size_t{s} * B + k) * kLatent,
            b.kva + std::size_t{j} * kLatent, kLatent * sizeof(float),
            hipMemcpyDeviceToDevice, st));
      }
      if (!MatVec(ac_q_b_, b.qr, b.q, kHeads * kHeadK, kQLora, na, ex, error))
        return false;
      HY4_CHECK(hy4_rope_3d_copy(b.q, b.ac_pos, nullptr, na, kHeads,
                                 std::uint64_t{kHeads} * kHeadK, kHeadK, kNope,
                                 kRope, base, b.qfull + kKvLora,
                                 std::uint64_t{kHeads} * kLatent, kLatent, st));
      HY4_CHECK(hy4_gemv_q8_0_grouped(
          ac_wk_b_.data, b.q, b.qfull, kKvLora, kNope, kHeads, na,
          std::uint64_t{kHeads} * kHeadK, kHeadK,
          std::uint64_t{kHeads} * kLatent, kLatent, st));
      if (!MatVec(ac_block_gate_, b.cat, b.ac_gate_raw, kHeads, 2 * kHidden, na,
                  ex, error))
        return false;
      const std::uint32_t ac_tap = n_layers - 1;
      const std::uint32_t ac_tl = target_layers_[ac_tap];
      for (std::uint32_t j = 0; j < na; ++j) {
        const std::uint32_t s = active[j];
        const Session& session = *sessions[s];
        const std::uint32_t a = session.Position();
        const std::int32_t frontier = static_cast<std::int32_t>(a) - 1;
        std::uint32_t sel_count = 0;
        const std::int32_t* sel = session.TapSelection(ac_tap, &sel_count);
        if (!sel) {
          sel = b.iota;
          sel_count = std::min(a, b.max_sel);
        }
        const float* qfull_j = b.qfull + std::size_t{j} * kHeads * kLatent;
        float* att_j = b.att + std::size_t{j} * kHeads * kKvLora;
        HY4_CHECK(hy4_dfly_attention_kv(
            qfull_j, session.KvRows(ac_tl), session.KvRing(ac_tl),
            session.KvMode(), sel, sel_count, frontier, nullptr,
            ac_sinks_.f32(), scale, att_j, 1, kHeads, kLatent, kKvLora,
            b.attn_work, b.attn_work_floats, st));
        HY4_CHECK(hy4_dfly_block_gated_attn(
            qfull_j, b.ac_block_kv + std::size_t{s} * B * kLatent,
            ac_block_rel_bias_.f32(), ac_block_sink_.f32(),
            b.ac_gate_raw + std::size_t{j} * kHeads, ac_block_gate_bias_.f32(),
            scale, k, kHeads, kLatent, kKvLora, att_j, st));
      }
      HY4_CHECK(hy4_gemv_q8_0_grouped(
          ac_wv_b_.data, b.att, b.attv, kHeadV, kKvLora, kHeads, na,
          std::uint64_t{kHeads} * kKvLora, kKvLora,
          std::uint64_t{kHeads} * kHeadV, kHeadV, st));
      if (!MatVec(ac_o_, b.attv, b.y, kHidden, kHeads * kHeadV, na, ex, error))
        return false;
      HY4_CHECK(hy4_add(b.hk, b.y, b.hk, std::uint64_t{na} * kHidden, st));
    }
    std::uint32_t kept_j[kMaxSessions];
    std::uint32_t kept = 0;
    if (has_confidence_) {
      // The confidence head: the chance the target accepts this slot's draft.
      float* conf = from_anchor_ ? b.conf_h : b.conf;
      if (!MatVec(confidence_w_, hk, conf, 1, kHidden, na, ex, error))
        return false;
      if (from_anchor_ && !MatVecAdd(confidence_lc_w_, b.low, b.conf_h, b.conf,
                                     1, kLcRank, na, ex, error))
        return false;
      HY4_CHECK(hipMemcpyAsync(io.conf, b.conf, na * sizeof(float),
                               hipMemcpyDeviceToHost, st));
      HY4_CHECK(hipStreamSynchronize(st));
      const float slot_thr =
          (k == 1 && min_accept_first >= 0.0f) ? min_accept_first : min_accept;
      for (std::uint32_t j = 0; j < na; ++j) {
        const std::uint32_t s = active[j];
        if (take_forced(s))
          continue;
        accept[s] *= 1.0f / (1.0f + std::exp(-(io.conf[j] + confidence_b_)));
        if (accept[s] < slot_thr)
          going[s] = false;
        else
          kept_j[kept++] = j;
      }
    } else {
      for (std::uint32_t j = 0; j < na; ++j)
        if (!take_forced(active[j]))
          kept_j[kept++] = j;
    }
    if (kept == 0)
      continue;  // every session took a forced token or stopped
    // If a shared verify-row budget caps this slot, keep the highest-confidence
    // sessions and stop the rest (kept <= kMaxSessions = 8).
    if (total_budget > 0 && total_drafted + kept > total_budget) {
      const std::uint32_t allow =
          total_budget > total_drafted ? total_budget - total_drafted : 0;
      for (std::uint32_t a = 1; a < kept; ++a) {
        const std::uint32_t key = kept_j[a];
        const float key_acc = accept[active[key]];
        std::uint32_t b = a;
        while (b > 0 && accept[active[kept_j[b - 1]]] < key_acc) {
          kept_j[b] = kept_j[b - 1];
          --b;
        }
        kept_j[b] = key;
      }
      for (std::uint32_t r = allow; r < kept; ++r)
        going[active[kept_j[r]]] = false;
      kept = allow;
      for (std::uint32_t a = 1; a < kept; ++a) {
        const std::uint32_t key = kept_j[a];
        std::uint32_t b = a;
        while (b > 0 && kept_j[b - 1] > key) {
          kept_j[b] = kept_j[b - 1];
          --b;
        }
        kept_j[b] = key;
      }
    }
    if (kept == 0)
      continue;
    // Compact hk into b.hs (rows only move down) when some sessions dropped out
    // so the Q4_K head GEMV runs over only the `kept` active rows.
    const float* hk_in = hk;
    if (kept < na) {
      for (std::uint32_t r = 0; r < kept; ++r) {
        if (hk != b.hs || kept_j[r] != r)
          HY4_CHECK(hipMemcpyAsync(b.hs + std::size_t{r} * kHidden,
                                   hk + std::size_t{kept_j[r]} * kHidden,
                                   kHidden * sizeof(float),
                                   hipMemcpyDeviceToDevice, st));
        if (from_anchor_ && kept_j[r] != r)
          HY4_CHECK(hipMemcpyAsync(b.low + std::size_t{r} * kLcRank,
                                   b.low + std::size_t{kept_j[r]} * kLcRank,
                                   kLcRank * sizeof(float),
                                   hipMemcpyDeviceToDevice, st));
      }
      hk_in = b.hs;
    }
    // The head's prefix for every kept row at once, then each session's own
    // table and argmax.
    Tensor prefix = head_;
    prefix.dims = {kHidden, head_rows_};
    if (batch_prefix) {
      std::uint32_t rem = counts[0] - (k - 1);
      if (total_budget > 0 && total_budget > total_drafted)
        rem = std::min(rem, total_budget - total_drafted);
      const float* slot_prefix = nullptr;
      if (!precomputed_prefix && rem > 1) {
        if (b.prefix == nullptr &&
            !DeviceAlloc(&b.prefix, std::size_t{kMaxSessions} * head_rows_,
                         &allocations_))
          return Fail(error, "hy4 dfly: head prefix allocation failed");
        if (!MatVec(prefix, b.xn + std::size_t{k - 1} * kHidden, b.prefix,
                    head_rows_, kHidden, rem, ex, error))
          return false;
        precomputed_prefix = true;
        prefix_base_slot = k - 1;
      }
      if (precomputed_prefix) {
        slot_prefix =
            b.prefix + std::size_t{(k - 1) - prefix_base_slot} * head_rows_;
      } else {
        if (!MatVec(prefix, hk_in, b.logits, head_rows_, kHidden, 1, ex, error))
          return false;
        slot_prefix = b.logits;
      }
      Tensor lc = lc_out_;
      lc.dims = {kLcRank, head_rows_};
      if (!MatVec(lc, b.low, b.lc_delta, head_rows_, kLcRank, 1, ex, error))
        return false;
      HY4_CHECK(hy4_add(slot_prefix, b.lc_delta, b.logits, head_rows_, st));
    } else {
      float* first = kept == 1 ? b.logits : b.prefix;
      if (kept > 1 && b.prefix == nullptr) {
        if (!DeviceAlloc(&b.prefix, std::size_t{kMaxSessions} * head_rows_,
                         &allocations_))
          return Fail(error, "hy4 dfly: head prefix allocation failed");
        first = b.prefix;
      }
      if (!MatVec(prefix, hk_in, first, head_rows_, kHidden, kept, ex, error))
        return false;
      if (from_anchor_) {
        Tensor lc = lc_out_;
        lc.dims = {kLcRank, head_rows_};
        if (!MatVec(lc, b.low, b.lc_delta, head_rows_, kLcRank, kept, ex,
                    error))
          return false;
        HY4_CHECK(hy4_add(first, b.lc_delta, first,
                          std::uint64_t{kept} * head_rows_, st));
      }
    }
    for (std::uint32_t r = 0; r < kept; ++r) {
      const std::uint32_t s = active[kept_j[r]];
      float* logits = b.logits + r * vstride;
      if (kept > 1)
        HY4_CHECK(hipMemcpyAsync(logits, b.prefix + std::size_t{r} * head_rows_,
                                 head_rows_ * sizeof(float),
                                 hipMemcpyDeviceToDevice, st));
      const auto table_rows =
          tables[s] ? static_cast<std::uint32_t>(tables[s]->ids.size()) : 0u;
      if (table_rows) {
        const Tensor table{tables[s]->rows, head_.type, {kHidden, table_rows}};
        if (!MatVec(table, hk_in + std::size_t{r} * kHidden,
                    logits + head_rows_, table_rows, kHidden, 1, ex, error))
          return false;
        if (from_anchor_) {
          const Tensor lc{
              tables[s]->lc_rows, lc_out_.type, {kLcRank, table_rows}};
          if (!MatVec(lc, b.low + std::size_t{r} * kLcRank, b.lc_delta,
                      table_rows, kLcRank, 1, ex, error))
            return false;
          HY4_CHECK(hy4_add(logits + head_rows_, b.lc_delta,
                            logits + head_rows_, table_rows, st));
        }
      }
      HY4_CHECK(hy4_argmax(logits, head_rows_ + table_rows, b.best_work,
                           b.best + r, st));
    }
    HY4_CHECK(hipMemcpyAsync(io.best, b.best, kept * sizeof(std::int32_t),
                             hipMemcpyDeviceToHost, st));
    HY4_CHECK(hipStreamSynchronize(st));
    for (std::uint32_t r = 0; r < kept; ++r) {
      const std::uint32_t s = active[kept_j[r]];
      prev[s] = static_cast<std::uint32_t>(io.best[r]) < head_rows_
                    ? io.best[r]
                    : tables[s]->ids[io.best[r] - head_rows_];
      drafts[s]->push_back(prev[s]);
      ++total_drafted;
    }
  }
  return true;
}

}  // namespace mbufo::models::hy4_flash
