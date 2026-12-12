"""FP32 reference CER of PP-OCRv5 server rec (Paddle CPU) on the frozen rec_lines set.

  ~/venv-f04/bin/python rec_baseline.py <testset_dir> <rec_model_dir> [out.json]
Writes per-line predictions so later NPU/CPU engines are compared on the same lines (exact match + CER)."""
import json, sys, time
from pathlib import Path
import numpy as np, yaml
from PIL import Image
import paddle.inference as pi


def lev(a, b):
    d = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        p, d[0] = d[0], i
        for j, cb in enumerate(b, 1):
            p, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, p + (ca != cb))
    return d[-1]


def main():
    ts, md = Path(sys.argv[1]), Path(sys.argv[2])
    cfg = yaml.safe_load(open(md / "inference.yml"))
    chars = ["blank"] + list(cfg["PostProcess"]["character_dict"]) + [" "]
    c = pi.Config(str(md / "inference.json"), str(md / "inference.pdiparams"))
    c.disable_gpu(); c.set_cpu_math_library_num_threads(8); c.disable_mkldnn(); c.disable_glog_info()
    pred = pi.create_predictor(c)
    ih, oh = pred.get_input_handle(pred.get_input_names()[0]), pred.get_output_handle(pred.get_output_names()[0])
    labels = json.load(open(ts / "rec_lines/labels.json"))
    res, errs, tot, exact, t0 = [], 0, 0, 0, time.time()
    for it in labels:
        im = Image.open(ts / it["file"]).convert("RGB")
        w = max(16, min(3200, int(np.ceil(48 * im.width / im.height))))
        x = np.asarray(im.resize((w, 48), Image.BICUBIC)).astype(np.float32)[:, :, ::-1] / 255.0   # BGR as PaddleOCR
        x = ((x - 0.5) / 0.5).transpose(2, 0, 1)[None].astype(np.float32)
        ih.reshape(x.shape); ih.copy_from_cpu(x); pred.run()
        idx = oh.copy_to_cpu()[0].argmax(-1)
        txt, last = [], 0
        for i in idx:
            if i != 0 and i != last: txt.append(chars[i])
            last = i
        txt = "".join(txt)
        e = lev(txt, it["text"]); errs += e; tot += len(it["text"]); exact += txt == it["text"]
        res.append({"file": it["file"], "pred": txt, "gt": it["text"], "errors": e})
    print(f"rec_lines {len(labels)}: CER {errs / tot * 100:.2f}% ({errs}/{tot}), exact {exact}/{len(labels)}, {time.time() - t0:.0f}s")
    if len(sys.argv) > 3: json.dump(res, open(sys.argv[3], "w"), ensure_ascii=False, indent=1)
    for r in [r for r in res if r["errors"]][:6]: print("  ", repr(r["gt"]), "->", repr(r["pred"]))


if __name__ == "__main__":
    main()