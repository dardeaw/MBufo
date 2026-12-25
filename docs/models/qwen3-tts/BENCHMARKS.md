# Qwen3-TTS 12Hz 1.7B benchmarks

`/v1/audio/speech` with a cloned voice that is already cached. RTF is request time over audio length; lower is
better. FLM does not support this model.

## Strix Halo

| Audio | Request | RTF |
| ---: | ---: | ---: |
| 5.9 s | **2.7 s** | **0.45** |

## Windows (Krackan)

| Sentence | Audio | Request | RTF |
| --- | ---: | ---: | ---: |
| English, two sentences | 10.24 s | 8.5 s | **0.83** |
| English, one sentence | 3.5–4.7 s | 3.2–4.2 s | **0.85–0.93** |
| Chinese, six characters | 1.92 s | 2.0–2.1 s | 1.02–1.09 |

A new reference voice adds about 1.6 s once.

## Correctness

Synthesized speech is transcribed back as the input text. See [QUALITY.md](QUALITY.md).
