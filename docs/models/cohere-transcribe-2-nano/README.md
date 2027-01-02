# Cohere Transcribe 2 Nano

Speech recognition in 14 languages: Arabic, Chinese, Dutch, English, French, German, Greek, Italian, Japanese, Korean,
Polish, Portuguese, Spanish and Vietnamese. The encoder runs on the NPU with Q8 weights, the audio front end and the
text decoder on the CPU. The GPU is not used.

[Benchmarks](BENCHMARKS.md) · [Quality](QUALITY.md)

```sh
hf download CohereLabs/cohere-transcribe-2.0-nano \
  --revision d99838e261282b5198596c33d7a106ca66230ff0 \
  --local-dir models/cohere-transcribe-2.0-nano
mbufo serve cohere-asr --model models/cohere-transcribe-2.0-nano
curl -sS http://127.0.0.1:8080/v1/audio/transcriptions \
  -F file=@speech.wav -F model=cohere-transcribe-2.0-nano -F language=en
```

In `/admin` it is `cohere-transcribe-2-nano-npu` and loads `cohere-transcribe-2.0-nano/` from the models directory
(`MBUFO_MODELS_DIR`). Audio formats, streaming and the HTTP API are those of [Qwen3-ASR](../qwen3-asr/README.md).
Without `language` the model detects it. `--backend cpu` runs the same graph in FP32 on the CPU for quality checks; it
is slow.

Recordings longer than 35 s are cut at a quiet point and their parts are transcribed together.

## NPU kernel

`src/core/compute/npu/assets/e41_gemm_wide_export.py` compiles the kernel. Its output belongs in `wide768/` beside the
`quant_gemm` kernel directory, with the xclbin named `q8_wide768.xclbin`. Without it the shared 1024-block kernels run:
also 27 of 28 clips identical to the reference, but slower (85 s of speech: 670 ms instead of 342 ms).

## Foundation features

| Feature | State |
| --- | --- |
| Encoder matrix products | Native on the NPU, `NpuWideGemm` through `GraphExecutor` |
| Attention, norms, convolution front end | Native on the CPU, shared helpers |
| Decoder | Native on the CPU, Q8; parts of one recording are decoded as a batch |
| Streaming | Native: text arrives while later parts are still encoded |
| Lifecycle, admission | Native, NPU sidecar |
| Q4 weights | Not supported: fixed Q8 |
| Word timestamps | Not supported: the timestamp heads are not loaded |
| `clean` transcript mode | Not supported: `verbatim` only |
| Prefix cache, speculative decoding | Not supported: every recording has its own encoder output |
