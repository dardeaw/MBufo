void RegisterBuiltinOps(NpuOpLibrary* lib) {
  lib->Register(OpKind::kLinear, Device::kNpu,
                [](const OpSpec&) { return std::make_unique<NpuLinearOp>(); });
  lib->Register(OpKind::kEmbed, Device::kNpu, [](const OpSpec&) {
    return std::make_unique<NpuEmbedBoundary>();
  });
  lib->Register(OpKind::kEmbed, Device::kHost,
                [](const OpSpec&) { return std::make_unique<HostEmbed>(); });
  using Act = NpuDeviceGemm::Act;
  lib->Register(OpKind::kGelu, Device::kNpu, [](const OpSpec&) {
    return std::make_unique<NpuGeluOp>(OpKind::kGelu, Act::kGelu);
  });
  lib->Register(OpKind::kTanh, Device::kNpu, [](const OpSpec&) {
    return std::make_unique<NpuGeluOp>(OpKind::kTanh, Act::kTanh);
  });
  lib->Register(OpKind::kSigmoid, Device::kNpu, [](const OpSpec&) {
    return std::make_unique<NpuGeluOp>(OpKind::kSigmoid, Act::kSigmoid);
  });
  lib->Register(OpKind::kSilu, Device::kNpu, [](const OpSpec&) {
    return std::make_unique<NpuGeluOp>(OpKind::kSilu, Act::kSilu);
  });
  lib->Register(OpKind::kRmsNorm, Device::kNpu,
                [](const OpSpec&) { return std::make_unique<NpuRmsNormOp>(); });
  lib->Register(OpKind::kQkNorm, Device::kNpu,
                [](const OpSpec&) { return std::make_unique<NpuQkNormOp>(); });
  lib->Register(OpKind::kArgmax, Device::kNpu,
                [](const OpSpec&) { return std::make_unique<NpuArgMaxOp>(); });
  lib->Register(OpKind::kRope, Device::kNpu,
                [](const OpSpec&) { return std::make_unique<NpuRopeOp>(); });
  lib->Register(OpKind::kSwiGlu, Device::kNpu,
                [](const OpSpec&) { return std::make_unique<NpuSwiGluOp>(); });
  lib->Register(OpKind::kLayerNorm, Device::kNpu, [](const OpSpec&) {
    return std::make_unique<NpuLayerNormOp>();
  });
  lib->Register(OpKind::kLayerNorm, Device::kHost, [](const OpSpec&) {
    return std::make_unique<HostLayerNorm>();
  });
  lib->Register(OpKind::kGelu, Device::kHost,
                [](const OpSpec&) { return std::make_unique<HostGelu>(); });
  lib->Register(OpKind::kL2Norm, Device::kHost,
                [](const OpSpec&) { return std::make_unique<HostL2Norm>(); });
  lib->Register(OpKind::kGroupNorm, Device::kHost,
                [](const OpSpec&) { return std::make_unique<HostGroupNorm>(); });
  lib->Register(OpKind::kDepthwiseConv1d, Device::kHost, [](const OpSpec&) {
    return std::make_unique<HostDepthwiseConv1d>();
  });
  lib->Register(OpKind::kGatedRmsNorm, Device::kHost,
                [](const OpSpec&) { return std::make_unique<HostGatedRmsNorm>(); });
  lib->Register(OpKind::kAdaLnModulate, Device::kHost,
                [](const OpSpec&) { return std::make_unique<HostAdaLnModulate>(); });
  lib->Register(OpKind::kGeGlu, Device::kHost,
                [](const OpSpec&) { return std::make_unique<HostGeGlu>(); });
  lib->Register(OpKind::kSnake, Device::kHost,
                [](const OpSpec&) { return std::make_unique<HostSnake>(); });
  lib->Register(OpKind::kConv, Device::kHost, [](const OpSpec&) { return std::make_unique<HostConv2d>(); });
  lib->Register(OpKind::kConv, Device::kNpu, [](const OpSpec& sp) -> std::unique_ptr<INpuOp> {
    if (sp.Attr("groups", 1) != 1) return nullptr;  // depthwise stays on the host
    return std::make_unique<NpuConv2dOp>();
  });
  lib->Register(OpKind::kConvTranspose, Device::kHost, [](const OpSpec&) { return std::make_unique<HostConvTranspose2d>(); });
  for (const OpKind k : {OpKind::kRelu, OpKind::kSilu, OpKind::kSigmoid})
    lib->Register(k, Device::kHost, [k](const OpSpec&) { return std::make_unique<HostActivation>(k); });
  lib->Register(OpKind::kScale, Device::kHost, [](const OpSpec&) { return std::make_unique<HostScale>(); });
  lib->Register(OpKind::kAffine, Device::kHost, [](const OpSpec&) { return std::make_unique<HostAffine>(); });
  lib->Register(OpKind::kMaxPool2d, Device::kHost, [](const OpSpec&) { return std::make_unique<HostMaxPool2d>(); });
  lib->Register(OpKind::kUpsample, Device::kHost, [](const OpSpec&) { return std::make_unique<HostUpsample>(); });
  lib->Register(OpKind::kConcat, Device::kHost, [](const OpSpec&) { return std::make_unique<HostConcat>(); });
  lib->Register(OpKind::kResidual, Device::kHost,
                [](const OpSpec&) { return std::make_unique<HostResidual>(); });
  lib->Register(OpKind::kAttention, Device::kNpu,
                [](const OpSpec& sp) -> std::unique_ptr<INpuOp> {
                  const double heads = sp.Attr("heads");
                  const double hd = sp.Attr("head_dim");
                  const bool gqa = sp.Attr("kv_heads", heads) != heads;
                  // d=64: bidirectional multi-head; d=128: causal
                  // (grouped-query allowed) or bidirectional multi-head, when
                  // bundles exist
                  if (hd != 64.0 && hd != 128.0)
                    return nullptr;
                  if (hd == 64.0 && (sp.Attr("causal") != 0.0 || gqa))
                    return nullptr;
                  if (hd == 128.0 && sp.Attr("causal") == 0.0 && gqa)
                    return nullptr;
                  if (sp.Attr("max_context") != 0.0)
                    return std::make_unique<NpuCachedAttentionOp>();
                  return std::make_unique<NpuAttentionOp>();
                });
  lib->Register(OpKind::kAttention, Device::kHost, [](const OpSpec&) {
    return std::make_unique<HostAttention>();
  });
  lib->Register(OpKind::kPool, Device::kNpu,
                [](const OpSpec& sp) -> std::unique_ptr<INpuOp> {
                  const int mode = static_cast<int>(sp.Attr("mode"));
                  if (mode == 1)
                    return std::make_unique<NpuMeanPoolBoundary>();
                  if (mode == 3)
                    return std::make_unique<NpuLastRowOp>();
                  if (mode == 4)
                    return std::make_unique<NpuRowPoolBoundary>(false, true);
                  return std::make_unique<NpuRowPoolBoundary>(mode == 2);
                });
  lib->Register(OpKind::kPool, Device::kHost,
                [](const OpSpec&) { return std::make_unique<HostPool>(); });
}
