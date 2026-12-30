# Model quality method

A model's quality claim is a comparison with an independent reference
implementation on fixed samples, against thresholds set before measuring. Each
run appends its verdict to the model's `QUALITY.md` and `quality.jsonl`.

## References

| Model class | Reference | Tool |
|---|---|---|
| Embedding, reranking | llama.cpp with the same GGUF, or the source model in `transformers` / `sentence-transformers` | `tools/ci/verify_parity.py embedding`, `rerank` |
| Chat, vision chat | llama.cpp with the same GGUF, or the source model in `transformers` | `tools/ci/verify_live_gate.py` and `tools/bench/verify_suite.py`, run unchanged on both |
| Speech recognition | the source model in `transformers`, or whisper.cpp | `verify_parity.py asr` |
| OCR | the vendor implementation (`paddleocr`, `transformers`) | `verify_parity.py ocr` |
| Image generation | the official `diffusers` pipeline with the same initial noise | `verify_parity.py image` |
| Speech synthesis | the source implementation; both outputs are transcribed by one recognizer | `verify_parity.py asr` on the two sets of audio |

Another runtime for the same hardware may be used as a second opinion, never as
the only reference. A model with no runnable reference is recorded as not
measured.

## Basis and thresholds

`--basis same` compares the same weights in two engines. `--basis original`
compares quantized weights with their full-precision source.

| Metric | same | original |
|---|---|---|
| Embedding cosine, every sample | ≥ 0.999 | ≥ 0.99 |
| Rerank Spearman correlation, every query, with the same top document | ≥ 0.99 | ≥ 0.95 |
| ASR or OCR mean character error rate above the reference's | ≤ 0.01 | ≤ 0.02 |
| Image PSNR, every sample | ≥ 30 dB | ≥ 30 dB |
| Chat checks | every gate and suite check passes | every gate and suite check passes |

A threshold is changed in this file and in `tools/mbufo/quality/parity.py`
together, with the reason, and never to make a particular run pass.

## Samples

- Embedding and rerank samples are fixed in `parity.py`: English, Traditional
  Chinese, code, numbers, very short and long inputs.
- ASR, OCR and image samples are a manifest of files with their ground truth.
  Use at least 20 samples in the languages the model card claims. The report
  records the SHA-256 of the manifest and its files.

## Chat differences

Run the same checks on the reference before judging a failure.

- The reference passes and MBufo fails: an MBufo defect. Fix it; compare the
  rendered prompts token for token first.
- Both fail the same way: a model or quantization limitation. Record it with its
  evidence (see [TESTING.md](TESTING.md#model-and-quantization-limitations)).
- A `BUDGET` result is inconclusive. Rerun with a larger `--max-tokens`.

## Running

Serve both sides on isolated loopback ports, never on a production port, one
model at a time when memory is shared.

```sh
python3 tools/ci/verify_parity.py embedding --model bge-m3 --basis same \
  --reference "llama.cpp <commit>" --url http://127.0.0.1:8749 \
  --reference-url http://127.0.0.1:8750 --build <sha256> \
  --out docs/models/bge-m3/parity.json \
  --quality docs/models/bge-m3/QUALITY.md --ledger docs/models/bge-m3/quality.jsonl
```
