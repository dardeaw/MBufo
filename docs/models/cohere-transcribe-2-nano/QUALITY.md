# Cohere Transcribe 2 Nano quality

Reference: the transcripts that the publisher made with `transformers` in full precision (FP32) and ships with the
checkpoint. They were read from the file, not produced again here.

Samples: 28 FLEURS clips, two in each of 14 languages, with human ground truth.

| Check | MBufo (Q8) | Reference (FP32) |
| --- | ---: | ---: |
| Mean character error rate | 7.80% | 8.06% |
| Transcripts identical to the reference | 27 of 28 | |
| Identical with the language detected, not given | 25 of 28 | |
| Same request twice | Identical | |

The clip that differs is Greek: one article has another ending ("τον δρόμο" for "το δρόμο").

This meets the project's threshold for quantized weights (at most 2 points above the reference).

## Not measured

Windows, noisy or overlapping speech, and the error rate of recordings longer than 35 s, which are cut into parts.

## MBufo verification · cohere-transcribe-2.0-nano · passed

- Entry: `cd2fae83c7ba8b971975220e83d87e6eb95e301e063dc8d11dbd11b3a576bf24`  
- Recorded: 2027-01-02T18:42:19.754678+00:00  
- Build: 4fb951649f74b4f71aff258a9a259a425786539b65ccc9a048a16c2015e7430e  
- Environment: `{"basis":"original","reference":"transformers fp32 transcripts shipped with checkpoint d99838e2","samples_sha256":"910cfa5e4405112436ebda40e969e8bf32088eefa455b372f9ff96be88e08531"}`  
- Evidence: docs/models/cohere-transcribe-2-nano/parity.json (sha256 `f9d52fa3bb66e2d9c899c2af5285aae81453633aa05cec02f2c4cab51692c361`)  
- Conclusion: **passed**; this entry is append-only and does not replace earlier observations.
