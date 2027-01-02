"""Compare a served model with a reference implementation and record the verdict.

The method, the fixed samples' rules and the pass thresholds are defined in
docs/QUALITY_METHOD.md; change them there and here together.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import math
import mimetypes
import sys
import unicodedata
import urllib.request
import uuid
from pathlib import Path
from typing import Any, Callable

from mbufo.quality.ledger import append_report
from mbufo.quality.verdict import PASSED, exit_code, report_verdict
from mbufo.verify.cli import _validate_isolated_url

# "same" compares the same weights in two engines; "original" compares a
# quantized model with its full-precision source implementation.
PARITY_SUITES = ("embedding", "rerank", "asr", "ocr", "image")
MIN_COSINE = {"same": 0.999, "original": 0.99}
MIN_RANK_CORRELATION = {"same": 0.99, "original": 0.95}
MAX_CER_DELTA = {"same": 0.01, "original": 0.02}
MIN_PSNR_DB = 30.0

EMBED_SAMPLES = (
    "The capital of Japan is Tokyo.",
    "東京是日本的首都。",
    "A TCP connection starts with a three-way handshake.",
    "TCP 連線以三向交握建立。",
    "def fib(n):\n    return n if n < 2 else fib(n - 1) + fib(n - 2)",
    "The disk on db-7 is full; rotate the logs before restarting.",
    "磁碟空間不足，請先清理日誌再重啟服務。",
    "Quantization trades precision for memory and speed.",
    "1798618925",
    "ok",
    "A long paragraph. " * 60,
    "今天天氣很好，適合出門散步，順便買些水果回家。",
)

RERANK_SAMPLES = (
    ("How does a TCP connection start?", (
        "TCP uses a three-way handshake: SYN, SYN-ACK, ACK.",
        "UDP sends datagrams without setting up a connection.",
        "A TCP connection is closed with FIN and ACK segments.",
        "Tokyo is the capital of Japan.",
        "HTTP is commonly carried over TCP.",
    )),
    ("磁碟滿了要怎麼處理？", (
        "清理舊日誌並設定輪替，可以釋放磁碟空間。",
        "記憶體不足時可以增加交換空間。",
        "用 df -h 找出哪個分割區已滿。",
        "今天天氣很好，適合出門。",
        "擴充磁碟或搬移資料到其他磁碟區。",
    )),
    ("What reduces GPU memory use during inference?", (
        "Quantizing weights to 4 bits shrinks the model footprint.",
        "Storing the KV cache in 8 bits saves memory.",
        "A faster network card lowers request latency.",
        "Cooking rice needs water and heat.",
        "Smaller batch sizes use less activation memory.",
    )),
)

Post = Callable[[str, dict[str, Any]], dict[str, Any]]


def _request(url: str, data: bytes, content_type: str, timeout: int) -> bytes:
    request = urllib.request.Request(url, data=data, headers={"Content-Type": content_type})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return response.read()


def http_post(base: str, timeout: int = 900) -> Post:
    def post(path: str, payload: dict[str, Any]) -> dict[str, Any]:
        url = base.rstrip("/") + path
        return json.loads(_request(url, json.dumps(payload).encode(), "application/json", timeout))

    return post


def transcribe(base: str, audio: Path, model: str, timeout: int = 900) -> str:
    boundary = uuid.uuid4().hex
    kind = mimetypes.guess_type(audio.name)[0] or "application/octet-stream"
    body = (
        f'--{boundary}\r\nContent-Disposition: form-data; name="model"\r\n\r\n{model}\r\n'
        f'--{boundary}\r\nContent-Disposition: form-data; name="file"; '
        f'filename="{audio.name}"\r\nContent-Type: {kind}\r\n\r\n'
    ).encode() + audio.read_bytes() + f"\r\n--{boundary}--\r\n".encode()
    reply = _request(base.rstrip("/") + "/v1/audio/transcriptions", body,
                     f"multipart/form-data; boundary={boundary}", timeout)
    return json.loads(reply)["text"]


def cosine(a: list[float], b: list[float]) -> float:
    if len(a) != len(b):
        raise ValueError(f"vector sizes differ: {len(a)} and {len(b)}")
    norm = math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b))
    if norm == 0.0 or not math.isfinite(norm):
        raise ValueError("zero or non-finite vector")
    return sum(x * y for x, y in zip(a, b)) / norm


def rank_correlation(a: list[float], b: list[float]) -> float:
    """Spearman correlation of two score lists without ties."""
    if len(a) != len(b) or len(a) < 2:
        raise ValueError("score lists must have the same size, at least 2")

    def ranks(values: list[float]) -> list[int]:
        order = sorted(range(len(values)), key=lambda i: values[i])
        out = [0] * len(values)
        for rank, index in enumerate(order):
            out[index] = rank
        return out

    n = len(a)
    squared = sum((x - y) ** 2 for x, y in zip(ranks(a), ranks(b)))
    return 1.0 - 6.0 * squared / (n * (n * n - 1))


def normalize_text(text: str) -> str:
    """NFKC, lower case, without spaces or punctuation."""
    return "".join(
        c for c in unicodedata.normalize("NFKC", text).lower()
        if unicodedata.category(c)[0] in "LN"
    )


def cer(hypothesis: str, truth: str) -> float:
    """Character error rate of the normalized texts."""
    hyp, ref = normalize_text(hypothesis), normalize_text(truth)
    if not ref:
        raise ValueError("empty ground truth")
    row = list(range(len(hyp) + 1))
    for i, r in enumerate(ref, 1):
        previous, row[0] = row[0], i
        for j, h in enumerate(hyp, 1):
            previous, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, previous + (r != h))
    return row[-1] / len(ref)


def psnr(a: Path, b: Path) -> float:
    from PIL import Image

    first, second = Image.open(a).convert("RGB"), Image.open(b).convert("RGB")
    if first.size != second.size:
        raise ValueError(f"image sizes differ: {first.size} and {second.size}")
    x, y = first.tobytes(), second.tobytes()
    mse = sum((p - q) ** 2 for p, q in zip(x, y)) / len(x)
    return math.inf if mse == 0 else 10.0 * math.log10(255.0 ** 2 / mse)


def _row(suite: str, name: str, passed: bool, detail: str, **metrics: Any) -> dict[str, Any]:
    return {"suite": suite, "name": name, "status": "PASS" if passed else "FAIL",
            "detail": detail, "metrics": metrics}


def _guard(suite: str, name: str, check: Callable[[], dict[str, Any]]) -> dict[str, Any]:
    try:
        return check()
    except Exception as error:  # noqa: BLE001 - every failure is a recorded row
        return _row(suite, name, False, str(error))


def check_embeddings(test: Post, reference: Post, model: str, ref_model: str,
                     basis: str) -> list[dict[str, Any]]:
    def one(index: int, text: str) -> Callable[[], dict[str, Any]]:
        def run() -> dict[str, Any]:
            a = test("/v1/embeddings", {"model": model, "input": text})["data"][0]["embedding"]
            b = reference("/v1/embeddings", {"model": ref_model, "input": text})["data"][0]["embedding"]
            value = cosine(a, b)
            return _row("embedding", f"sample_{index:02d}", value >= MIN_COSINE[basis],
                        f"cosine={value:.6f} min={MIN_COSINE[basis]}", cosine=value)

        return run

    return [_guard("embedding", f"sample_{i:02d}", one(i, t))
            for i, t in enumerate(EMBED_SAMPLES)]


def check_rerank(test: Post, reference: Post, model: str, ref_model: str,
                 basis: str) -> list[dict[str, Any]]:
    def scores(post: Post, name: str, query: str, documents: tuple[str, ...]) -> list[float]:
        reply = post("/v1/reranking", {"model": name, "query": query, "documents": list(documents)})
        out: list[float | None] = [None] * len(documents)
        for item in reply["results"]:
            out[item["index"]] = float(item["relevance_score"])
        if any(score is None for score in out):
            raise ValueError("reranker did not score every document")
        return out  # type: ignore[return-value]

    def one(index: int, query: str, documents: tuple[str, ...]) -> Callable[[], dict[str, Any]]:
        def run() -> dict[str, Any]:
            a = scores(test, model, query, documents)
            b = scores(reference, ref_model, query, documents)
            value = rank_correlation(a, b)
            top = max(range(len(a)), key=a.__getitem__) == max(range(len(b)), key=b.__getitem__)
            return _row("rerank", f"query_{index:02d}",
                        top and value >= MIN_RANK_CORRELATION[basis],
                        f"spearman={value:.4f} min={MIN_RANK_CORRELATION[basis]} same_top={top}",
                        spearman=value, same_top=top)

        return run

    return [_guard("rerank", f"query_{i:02d}", one(i, q, d))
            for i, (q, d) in enumerate(RERANK_SAMPLES)]


def check_text(suite: str, manifest: list[dict[str, str]],
               test: Callable[[dict[str, str]], str],
               reference: Callable[[dict[str, str]], str],
               basis: str) -> list[dict[str, Any]]:
    """ASR and OCR: the served CER may exceed the reference CER only slightly."""
    def run() -> dict[str, Any]:
        errors = [(cer(test(item), item["text"]), cer(reference(item), item["text"]))
                  for item in manifest]
        ours = sum(a for a, _ in errors) / len(errors)
        theirs = sum(b for _, b in errors) / len(errors)
        return _row(suite, "character_error_rate", ours - theirs <= MAX_CER_DELTA[basis],
                    f"cer={ours:.4f} reference={theirs:.4f} samples={len(errors)} "
                    f"max_excess={MAX_CER_DELTA[basis]}", cer=ours, reference_cer=theirs)

    return [_guard(suite, "character_error_rate", run)]


def ocr_reader(post: Post, model: str, root: Path) -> Callable[[dict[str, str]], str]:
    def read(item: dict[str, str]) -> str:
        image = root / item["file"]
        kind = mimetypes.guess_type(image.name)[0] or "image/png"
        data = base64.b64encode(image.read_bytes()).decode()
        reply = post("/v1/chat/completions", {
            "model": model, "temperature": 0,
            "messages": [{"role": "user", "content": [
                {"type": "text", "text": "Transcribe all text in the image."},
                {"type": "image_url", "image_url": {"url": f"data:{kind};base64,{data}"}},
            ]}],
        })
        return reply["choices"][0]["message"]["content"]

    return read


def check_images(pairs: list[dict[str, str]], root: Path) -> list[dict[str, Any]]:
    def one(index: int, pair: dict[str, str]) -> Callable[[], dict[str, Any]]:
        def run() -> dict[str, Any]:
            value = psnr(root / pair["test"], root / pair["reference"])
            return _row("image", f"sample_{index:02d}", value >= MIN_PSNR_DB,
                        f"psnr={value:.2f}dB min={MIN_PSNR_DB}",
                        psnr_db=None if math.isinf(value) else value)

        return run

    return [_guard("image", f"sample_{i:02d}", one(i, p)) for i, p in enumerate(pairs)]


def sample_digest(kind: str, manifest: Path | None) -> str:
    digest = hashlib.sha256()
    if manifest is None:
        fixed = EMBED_SAMPLES if kind == "embedding" else RERANK_SAMPLES
        digest.update(json.dumps(fixed, ensure_ascii=False).encode())
    else:
        digest.update(manifest.read_bytes())
        for item in json.loads(manifest.read_text(encoding="utf-8")):
            for key in ("file", "test", "reference"):
                if key in item:
                    digest.update((manifest.parent / item[key]).read_bytes())
    return digest.hexdigest()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kind", choices=PARITY_SUITES)
    parser.add_argument("--model", required=True, help="model name recorded in the report")
    parser.add_argument("--reference", required=True,
                        help="reference implementation and version, e.g. 'llama.cpp 4066b9d40'")
    parser.add_argument("--basis", choices=("same", "original"), required=True,
                        help="same weights in the reference, or its full-precision source")
    parser.add_argument("--url", help="isolated loopback server under test")
    parser.add_argument("--reference-url", help="isolated loopback reference server")
    parser.add_argument("--reference-model", help="model id at the reference (default: --model)")
    parser.add_argument("--manifest", type=Path,
                        help="asr/ocr: [{file,text}]; image: [{test,reference}]")
    parser.add_argument("--build", required=True, help="revision or sha256 of the build under test")
    parser.add_argument("--out", type=Path, required=True, help="JSON evidence, relative to the repo")
    parser.add_argument("--quality", type=Path, help="QUALITY.md to append to")
    parser.add_argument("--ledger", type=Path, help="quality.jsonl to append to")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.kind != "image":
        if not args.url or not args.reference_url:
            parser.error(f"{args.kind} needs --url and --reference-url")
        _validate_isolated_url(args.url)
        _validate_isolated_url(args.reference_url)
    if args.kind in ("asr", "ocr", "image") and args.manifest is None:
        parser.error(f"{args.kind} needs --manifest")
    if args.out.is_absolute():
        parser.error("--out must be relative: the ledger stores the path")

    reference_model = args.reference_model or args.model
    manifest = [] if args.manifest is None else json.loads(args.manifest.read_text(encoding="utf-8"))
    root = Path() if args.manifest is None else args.manifest.parent
    if args.manifest is not None and not manifest:
        parser.error("the manifest lists no samples")

    if args.kind == "image":
        rows = check_images(manifest, root)
    else:
        test, reference = http_post(args.url), http_post(args.reference_url)
        if args.kind == "embedding":
            rows = check_embeddings(test, reference, args.model, reference_model, args.basis)
        elif args.kind == "rerank":
            rows = check_rerank(test, reference, args.model, reference_model, args.basis)
        elif args.kind == "asr":
            rows = check_text(
                "asr", manifest,
                lambda item: transcribe(args.url, root / item["file"], args.model),
                lambda item: transcribe(args.reference_url, root / item["file"], reference_model),
                args.basis)
        else:
            rows = check_text("ocr", manifest, ocr_reader(test, args.model, root),
                              ocr_reader(reference, reference_model, root), args.basis)

    report: dict[str, Any] = {
        "model": args.model,
        "build": args.build,
        "command": f"verify_parity.py {args.kind} --basis {args.basis}",
        "environment": {"reference": args.reference, "basis": args.basis,
                        "samples_sha256": sample_digest(args.kind, args.manifest)},
        "results": rows,
    }
    report["verdict"] = report_verdict({"results": rows})
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    if args.quality is not None or args.ledger is not None:
        append_report(report, quality=args.quality, ledger=args.ledger, evidence=args.out)
    for row in rows:
        print(f"  [{row['status']}] {row['suite']}/{row['name']} {row['detail']}")
    print(f"--- {args.model} vs {args.reference}: {report['verdict'].upper()} ---")
    return 0 if report["verdict"] == PASSED else exit_code(report["verdict"])


if __name__ == "__main__":
    sys.exit(main())
