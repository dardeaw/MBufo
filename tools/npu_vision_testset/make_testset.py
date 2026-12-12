"""Frozen synthetic test set for the NPU+CPU vision plan (PP-OCRv5, SigLIP, InternVL2.5, GOT-OCR, Qwen3-VL).

  ~/venv-f04/bin/python make_testset.py <out_dir> [--seed 20261212]

Everything is rendered from fixed seeds with the Noto CJK TC fonts installed on the host, so the ground truth is
exact. Layout (out_dir):
  ocr/page_*.png + ocr/labels.json     60 pages: document, invoice/receipt, sign, form  (lines: text + polygon)
  ocr/degraded rotation/blur/noise/jpeg/low-contrast/perspective variants are part of the 60 (labels carry `degrade`)
  rec_lines/*.png + rec_lines/labels.json   300 single-line crops (text recognition alone)
  retrieval/img_*.png + retrieval/pairs.json   100 shape scenes, one English and one Chinese caption each
  vlm_smoke/*.png + vlm_smoke/items.json       50 prompts: 20 read-the-text, 10 count/colour, 10 chart, 10 invoice-field
  manifest.json                          version, seed, generator sha256, sha256 of every file
The directory is made read-only after writing: it is the frozen reference for every accuracy gate.
"""
import hashlib, io, json, math, os, random, stat, sys
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageFilter

FONTS = {
    "sans": "/usr/share/fonts/google-noto-sans-cjk-vf-fonts/NotoSansCJK-VF.ttc",
    "serif": "/usr/share/fonts/google-noto-serif-cjk-vf-fonts/NotoSerifCJK-VF.ttc",
    "mono": "/usr/share/fonts/google-noto-sans-mono-cjk-vf-fonts/NotoSansMonoCJK-VF.ttc",
}
WEIGHTS = {"sans": ["Light", "Regular", "Medium", "Bold", "Black"], "serif": ["Light", "Regular", "Medium", "SemiBold", "Bold"], "mono": ["Regular", "Medium", "Bold"]}
_font_cache = {}


def font(family, size, weight="Regular"):
    key = (family, size, weight)
    if key not in _font_cache:
        f = ImageFont.truetype(FONTS[family], size, index=3)  # index 3 = TC
        f.set_variation_by_name(weight)
        _font_cache[key] = f
    return _font_cache[key]


# ---------------------------------------------------------------- text corpus (original Traditional Chinese)
PLACES = ["台北市", "新北市", "桃園市", "台中市", "台南市", "高雄市", "新竹縣", "宜蘭縣", "花蓮縣", "屏東縣", "基隆市", "嘉義市"]
ORGS = ["市政府", "戶政事務所", "環保局", "衛生局", "教育局", "交通局", "稅務局", "圖書館", "社區發展協會", "文化中心"]
TOPICS = ["資源回收", "道路修繕", "公園整建", "防疫宣導", "節能減碳", "長照服務", "校園安全", "停車管理", "水質檢測", "夜市管理", "河川整治", "公車路網"]
VERBS = ["將於", "預計於", "已於", "即日起", "自本月起"]
ACTIONS = ["辦理說明會", "開放線上申請", "進行設備檢修", "公告施工期間", "調整服務時間", "受理民眾意見", "舉辦體驗活動", "發放補助款項"]
EXTRA = ["請民眾攜帶身分證件", "如遇天候不佳則順延", "詳情請洽服務櫃檯", "歡迎踴躍參加", "名額有限額滿為止", "活動全程免費", "敬請提前預約", "造成不便敬請見諒"]
ITEMS = ["珍珠奶茶", "滷肉飯", "牛肉麵", "蚵仔煎", "臭豆腐", "鳳梨酥", "綠豆湯", "豆漿", "蘿蔔糕", "水煎包", "雞排", "筆記本", "原子筆", "行動電源", "充電線", "洗衣精", "衛生紙", "礦泉水", "咖啡豆", "茶葉禮盒"]
SHOPS = ["阿財", "老李", "小林", "金生", "福隆", "全家人", "大同", "好鄰居", "春天", "月光", "山海", "晨曦"]
SHOP_TYPES = ["牛肉麵", "小吃店", "便當店", "書局", "藥局", "眼鏡行", "早餐店", "洗衣店", "五金行", "麵包坊", "手搖飲", "理髮廳"]
SIGNS = ["請勿停車", "出口", "入口", "禁止吸菸", "小心地滑", "營業中", "暫停營業", "公共廁所", "緊急出口", "當心落石", "前方施工", "請保持安靜", "愛護公物", "電梯維修中", "歡迎光臨", "謝謝光臨"]
FIELDS = ["姓名", "電話", "地址", "電子郵件", "出生日期", "身分證字號", "申請事由", "備註", "聯絡人", "到職日期"]
SURN = ["陳", "林", "黃", "張", "李", "王", "吳", "劉", "蔡", "楊", "許", "鄭", "謝", "郭", "洪"]
GIVEN = ["怡君", "志明", "雅婷", "家豪", "淑芬", "建宏", "佳穎", "俊傑", "宜蓁", "冠宇", "美玲", "承翰"]


def sentence(rng):
    return f"{rng.choice(PLACES)}{rng.choice(ORGS)}{rng.choice(VERBS)}{rng.randint(1, 12)}月{rng.randint(1, 28)}日{rng.choice(ACTIONS)}，針對{rng.choice(TOPICS)}提供相關資訊，{rng.choice(EXTRA)}。"


def paragraph(rng, n):
    return "".join(sentence(rng) for _ in range(n))


def phone(rng):
    return f"0{rng.choice([2, 3, 4, 6, 7, 9])}{rng.randint(10000000, 99999999) if rng.random() < 0.5 else rng.randint(1000, 9999)}-{rng.randint(100, 999)}"


def wrap(draw, text, fnt, width):
    lines, cur = [], ""
    bad_start = "，。、；：！？）」』"
    for ch in text:
        if draw.textlength(cur + ch, font=fnt) > width and cur:
            if ch in bad_start:      # do not start a line with closing punctuation
                cur += ch
                continue
            lines.append(cur)
            cur = ch
        else:
            cur += ch
    if cur:
        lines.append(cur)
    return lines


# ---------------------------------------------------------------- rendering with polygon labels
class Canvas:
    def __init__(self, w, h, bg):
        self.img = Image.new("RGB", (w, h), bg)
        self.draw = ImageDraw.Draw(self.img)
        self.lines = []

    def text(self, xy, s, fnt, fill=(20, 20, 20)):
        x, y = xy
        self.draw.text((x, y), s, font=fnt, fill=fill)
        l, t, r, b = self.draw.textbbox((x, y), s, font=fnt)
        self.lines.append({"text": s, "poly": [[l, t], [r, t], [r, b], [l, b]]})
        return b


def homography(src, dst):
    A, b = [], []
    for (x, y), (u, v) in zip(src, dst):
        A.append([x, y, 1, 0, 0, 0, -u * x, -u * y]); b.append(u)
        A.append([0, 0, 0, x, y, 1, -v * x, -v * y]); b.append(v)
    h = np.linalg.solve(np.array(A, float), np.array(b, float))
    return np.append(h, 1).reshape(3, 3)


def warp(img, lines, H, bg):
    w, h = img.size
    Hi = np.linalg.inv(H)
    coeffs = (Hi / Hi[2, 2]).flatten()[:8]
    out = img.transform((w, h), Image.PERSPECTIVE, tuple(coeffs), Image.BICUBIC, fillcolor=bg)
    for ln in lines:
        pts = []
        for x, y in ln["poly"]:
            p = H @ np.array([x, y, 1.0]); pts.append([round(p[0] / p[2], 1), round(p[1] / p[2], 1)])
        ln["poly"] = pts
    return out


def degrade(img, lines, kind, rng, bg):
    w, h = img.size
    if kind == "rotate":
        a = math.radians(rng.uniform(-3.5, 3.5)); c, s = math.cos(a), math.sin(a)
        cx, cy = w / 2, h / 2
        H = np.array([[c, -s, cx - c * cx + s * cy], [s, c, cy - s * cx - c * cy], [0, 0, 1]])
        img = warp(img, lines, H, bg)
    elif kind == "perspective":
        m = 0.03
        dst = [[rng.uniform(0, m) * w, rng.uniform(0, m) * h], [w - rng.uniform(0, m) * w, rng.uniform(0, m) * h],
               [w - rng.uniform(0, m) * w, h - rng.uniform(0, m) * h], [rng.uniform(0, m) * w, h - rng.uniform(0, m) * h]]
        img = warp(img, lines, homography([[0, 0], [w, 0], [w, h], [0, h]], dst), bg)
    elif kind == "blur":
        img = img.filter(ImageFilter.GaussianBlur(rng.uniform(0.8, 1.6)))
    elif kind == "noise":
        a = np.asarray(img).astype(np.float32); a += np.random.default_rng(rng.randint(0, 1 << 30)).normal(0, 12, a.shape)
        img = Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))
    elif kind == "lowcontrast":
        a = np.asarray(img).astype(np.float32); a = 128 + (a - 128) * 0.45
        img = Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))
    elif kind == "jpeg":
        buf = io.BytesIO(); img.save(buf, "JPEG", quality=rng.randint(18, 32)); img = Image.open(io.BytesIO(buf.getvalue())).convert("RGB")
    return img


def make_document(rng):
    W, H = 1240, 1754
    bg = rng.choice([(255, 255, 255), (250, 247, 238), (244, 244, 244)])
    c = Canvas(W, H, bg)
    fam = rng.choice(["sans", "serif"])
    y = 110
    title = rng.choice(PLACES) + rng.choice(ORGS) + rng.choice(["公告", "通知", "活動簡章", "服務說明", "年度報告"])
    ft = font(fam, 54, "Bold")
    tw = c.draw.textlength(title, font=ft)
    y = c.text(((W - tw) / 2, y), title, ft) + 50
    two_col = rng.random() < 0.4
    size = rng.choice([26, 28, 30, 32])
    fb = font(fam, size, "Regular")
    cols = [(110, W - 110)] if not two_col else [(100, W // 2 - 30), (W // 2 + 30, W - 100)]
    top = y
    for (x0, x1) in cols:
        y = top
        while y < H - 220:
            for ln in wrap(c.draw, paragraph(rng, rng.randint(2, 4)), fb, x1 - x0):
                if y > H - 200:
                    break
                y = c.text((x0, y), ln, fb) + int(size * 0.45)
            y += size
    return c, bg


def make_invoice(rng):
    W, H = (900, 1500) if rng.random() < 0.5 else (1240, 1100)
    c = Canvas(W, H, (252, 252, 250))
    f1, f2 = font("mono", 30, "Regular"), font("sans", 28, "Regular")
    y = 60
    shop = rng.choice(SHOPS) + rng.choice(SHOP_TYPES)
    y = c.text((60, y), shop, font("sans", 46, "Bold")) + 20
    y = c.text((60, y), f"統一編號：{rng.randint(10000000, 99999999)}", f2) + 12
    y = c.text((60, y), f"電話：{phone(rng)}", f2) + 12
    y = c.text((60, y), f"發票號碼：{chr(rng.randint(65, 90))}{chr(rng.randint(65, 90))}-{rng.randint(10000000, 99999999)}", f2) + 12
    y = c.text((60, y), f"日期：{rng.randint(2025, 2026)}-{rng.randint(1, 12):02d}-{rng.randint(1, 28):02d} {rng.randint(8, 21):02d}:{rng.randint(0, 59):02d}", f2) + 30
    total, items = 0, []
    for _ in range(rng.randint(4, 9)):
        name, qty, price = rng.choice(ITEMS), rng.randint(1, 4), rng.choice([15, 25, 35, 45, 60, 85, 120, 199, 250])
        total += qty * price; items.append((name, qty, price))
        y = c.text((60, y), f"{name}  x{qty}  ${price}  ${qty * price}", f1) + 14
    y = c.text((60, y + 18), f"合計：${total}", font("sans", 40, "Bold")) + 14
    y = c.text((60, y), "謝謝惠顧，請妥善保管發票", f2) + 10
    c.invoice = {"total": total, "shop": shop}
    return c, (252, 252, 250)


def make_sign(rng):
    W, H = rng.choice([(1280, 480), (1000, 700), (1600, 420)])
    bg = rng.choice([(200, 30, 30), (20, 80, 160), (255, 255, 255), (20, 20, 20), (250, 200, 30), (30, 120, 60)])
    fg = (255, 255, 255) if sum(bg) < 400 else (20, 20, 20)
    c = Canvas(W, H, bg)
    fam = rng.choice(["sans", "serif"])
    msgs = [rng.choice(SIGNS)] if rng.random() < 0.5 else [rng.choice(SHOPS) + rng.choice(SHOP_TYPES), rng.choice(["創立於", "每日營業", "歡迎洽詢"]) + f"{rng.randint(1960, 2024) if rng.random() < .5 else '08:00-21:00'}"]
    y = 50
    for i, m in enumerate(msgs):
        size = 150 if i == 0 and len(msgs) == 1 else (110 if i == 0 else 56)
        while c.draw.textlength(m, font=font(fam, size, "Bold")) > W - 100:
            size -= 6
        fnt = font(fam, size, "Bold")
        tw = c.draw.textlength(m, font=fnt)
        y = c.text(((W - tw) / 2, y if len(msgs) > 1 else (H - size) / 2 - 10), m, fnt, fg) + 40
    return c, bg


def make_form(rng):
    W, H = 1240, 900
    c = Canvas(W, H, (255, 255, 255))
    fb, fl = font("sans", 30, "Bold"), font("sans", 30, "Regular")
    y = 60
    y = c.text((60, y), rng.choice(["申請表", "報名表", "訪客登記表", "會員資料表"]), font("sans", 52, "Bold")) + 40
    for fld in rng.sample(FIELDS, 7):
        val = {"姓名": rng.choice(SURN) + rng.choice(GIVEN), "電話": phone(rng), "地址": f"{rng.choice(PLACES)}{rng.choice(['中山路', '中正路', '民生路', '和平路'])}{rng.randint(1, 300)}號{rng.randint(1, 15)}樓",
               "電子郵件": f"user{rng.randint(10, 999)}@example.com", "出生日期": f"{rng.randint(1960, 2005)}/{rng.randint(1, 12)}/{rng.randint(1, 28)}",
               "身分證字號": chr(rng.randint(65, 90)) + str(rng.randint(100000000, 299999999)), "到職日期": f"{rng.randint(2015, 2026)}/{rng.randint(1, 12)}/{rng.randint(1, 28)}"}.get(fld, rng.choice(EXTRA))
        c.draw.line([(50, y - 6), (W - 50, y - 6)], fill=(150, 150, 150), width=2)
        c.text((70, y), f"{fld}：", fb)
        y = c.text((330, y), val, fl) + 28
    return c, (255, 255, 255)


MAKERS = [("document", make_document, 15), ("invoice", make_invoice, 15), ("sign", make_sign, 15), ("form", make_form, 15)]
DEGRADES = [None, None, None, "rotate", "blur", "noise", "lowcontrast", "jpeg", "perspective"]


# ---------------------------------------------------------------- scenes for retrieval / VQA
COLORS = {"紅色": ("red", (220, 40, 40)), "藍色": ("blue", (40, 80, 220)), "綠色": ("green", (40, 170, 70)), "黃色": ("yellow", (240, 200, 30)), "紫色": ("purple", (140, 60, 190)), "橘色": ("orange", (240, 130, 30))}
SHAPES = {"圓形": "circle", "正方形": "square", "三角形": "triangle", "星形": "star"}
BGS = {"白色": ("white", (255, 255, 255)), "黑色": ("black", (15, 15, 15)), "灰色": ("gray", (150, 150, 150)), "米色": ("beige", (235, 225, 200))}
NUM_ZH = {1: "一個", 2: "兩個", 3: "三個"}
NUM_EN = {1: "a", 2: "two", 3: "three"}


def draw_shape(d, shape, cx, cy, r, col):
    if shape == "circle": d.ellipse([cx - r, cy - r, cx + r, cy + r], fill=col)
    elif shape == "square": d.rectangle([cx - r, cy - r, cx + r, cy + r], fill=col)
    elif shape == "triangle": d.polygon([(cx, cy - r), (cx - r, cy + r), (cx + r, cy + r)], fill=col)
    else:
        pts = [(cx + (r if i % 2 == 0 else r * 0.42) * math.sin(i * math.pi / 5), cy - (r if i % 2 == 0 else r * 0.42) * math.cos(i * math.pi / 5)) for i in range(10)]
        d.polygon(pts, fill=col)


def scene(spec, rng, size=384):
    zbg, ebg, bgc = spec["bg"]
    img = Image.new("RGB", (size, size), BGS[zbg][1]); d = ImageDraw.Draw(img)
    n = spec["n"]
    xs = {1: [size // 2], 2: [size // 3, 2 * size // 3], 3: [size // 4, size // 2, 3 * size // 4]}[n]
    for x in xs:
        draw_shape(d, SHAPES[spec["shape"]], x + rng.randint(-8, 8), size // 2 + rng.randint(-40, 40), size // 9 + rng.randint(-4, 4), COLORS[spec["color"]][1])
    return img


def chart(rng, size=(640, 420)):
    labels = rng.sample(["甲", "乙", "丙", "丁", "戊"], 4); vals = rng.sample(range(10, 95), 4)
    img = Image.new("RGB", size, (255, 255, 255)); d = ImageDraw.Draw(img)
    d.text((20, 10), rng.choice(["各組得分", "銷售數量", "參加人數"]), font=font("sans", 28, "Bold"), fill=(0, 0, 0))
    for i, (l, v) in enumerate(zip(labels, vals)):
        x = 80 + i * 130
        d.rectangle([x, size[1] - 60 - v * 3, x + 80, size[1] - 60], fill=(50, 100, 200))
        d.text((x + 28, size[1] - 50), l, font=font("sans", 28), fill=(0, 0, 0))
        d.text((x + 18, size[1] - 95 - v * 3), str(v), font=font("sans", 26), fill=(0, 0, 0))
    return img, labels, vals


def sha(p):
    h = hashlib.sha256(); h.update(Path(p).read_bytes()); return h.hexdigest()


def main():
    out = Path(sys.argv[1]); seed = int(sys.argv[sys.argv.index("--seed") + 1]) if "--seed" in sys.argv else 20261212
    rng = random.Random(seed)
    for sub in ("ocr", "rec_lines", "retrieval", "vlm_smoke"):
        (out / sub).mkdir(parents=True, exist_ok=True)
    # ---- OCR pages
    pages, k = [], 0
    for kind, maker, count in MAKERS:
        for i in range(count):
            c, bg = maker(rng)
            deg = DEGRADES[rng.randrange(len(DEGRADES))] if i >= 4 else None  # first 4 of each kind stay clean
            img = degrade(c.img, c.lines, deg, rng, bg) if deg else c.img
            name = f"ocr/page_{k:03d}_{kind}.png"
            img.save(out / name)
            ent = {"file": name, "kind": kind, "degrade": deg, "size": list(img.size), "lines": c.lines}
            if hasattr(c, "invoice"): ent["invoice"] = c.invoice
            pages.append(ent); k += 1
    json.dump(pages, open(out / "ocr/labels.json", "w"), ensure_ascii=False, indent=1)
    # ---- recognition crops (one line each)
    recs = []
    for i in range(300):
        fam = rng.choice(list(FONTS)); size = rng.choice([24, 28, 32, 40, 48, 64])
        txt = rng.choice([sentence(rng)[: rng.randint(6, 26)], rng.choice(ITEMS) + f" x{rng.randint(1, 9)} ${rng.randint(10, 999)}", rng.choice(SHOPS) + rng.choice(SHOP_TYPES), phone(rng), f"{rng.choice(SURN)}{rng.choice(GIVEN)} {rng.randint(2020, 2026)}/{rng.randint(1, 12)}/{rng.randint(1, 28)}", rng.choice(SIGNS)])
        fnt = font(fam, size, rng.choice(WEIGHTS[fam]))
        probe = ImageDraw.Draw(Image.new("RGB", (4, 4)))
        l, t, r, b = probe.textbbox((0, 0), txt, font=fnt)
        padx, pady = rng.randint(6, 24), rng.randint(4, 14)
        fgc = rng.choice([(0, 0, 0), (30, 30, 30), (200, 20, 20), (20, 40, 160)]); bgc = rng.choice([(255, 255, 255), (240, 240, 230), (255, 250, 205)])
        img = Image.new("RGB", (r - l + 2 * padx, b - t + 2 * pady), bgc)
        ImageDraw.Draw(img).text((padx - l, pady - t), txt, font=fnt, fill=fgc)
        deg = rng.choice([None, None, "blur", "noise", "jpeg", "lowcontrast"])
        if deg: img = degrade(img, [], deg, rng, bgc)
        name = f"rec_lines/line_{i:03d}.png"; img.save(out / name)
        recs.append({"file": name, "text": txt, "degrade": deg, "font": fam, "size": size})
    json.dump(recs, open(out / "rec_lines/labels.json", "w"), ensure_ascii=False, indent=1)
    # ---- retrieval pairs (unique attribute tuples so each caption names exactly one image)
    specs, seen = [], set()
    while len(specs) < 100:
        s = {"n": rng.choice([1, 1, 2, 3]), "shape": rng.choice(list(SHAPES)), "color": rng.choice(list(COLORS)), "bg": (lambda z: (z, BGS[z][0], BGS[z][1]))(rng.choice(list(BGS)))}
        key = (s["n"], s["shape"], s["color"], s["bg"][0])
        if key not in seen: seen.add(key); specs.append(s)
    pairs = []
    for i, s in enumerate(specs):
        img = scene(s, rng); name = f"retrieval/img_{i:03d}.png"; img.save(out / name)
        sh_en, col_en, bg_en = SHAPES[s["shape"]], COLORS[s["color"]][0], s["bg"][1]
        plural = "s" if s["n"] > 1 else ""
        pairs.append({"image": name, "caption_en": f"{NUM_EN[s['n']]} {col_en} {sh_en}{plural} on a {bg_en} background",
                      "caption_zh": f"{s['bg'][0]}背景上有{NUM_ZH[s['n']]}{s['color']}{s['shape']}", "spec": {"n": s["n"], "shape": s["shape"], "color": s["color"], "bg": s["bg"][0]}})
    json.dump(pairs, open(out / "retrieval/pairs.json", "w"), ensure_ascii=False, indent=1)
    # ---- VLM smoke (50): 20 read-text, 10 count/colour, 10 chart, 10 invoice field
    items = []
    reads = [p for p in pages if p["kind"] in ("sign", "form")][:10] + [p for p in pages if p["kind"] == "invoice"][:10]
    for j, p in enumerate(reads):
        items.append({"id": f"read_{j:02d}", "image": p["file"], "prompt": "請辨識圖片中的所有文字，逐行輸出。", "type": "text", "expected": "\n".join(l["text"] for l in p["lines"]), "metric": "cer"})
    for j in range(10):
        s = specs[j * 7 % 100]; name = pairs[j * 7 % 100]["image"]
        if j % 2 == 0:
            items.append({"id": f"count_{j:02d}", "image": name, "prompt": "圖中有幾個形狀？只回答數字。", "type": "int", "expected": s["n"], "metric": "exact"})
        else:
            items.append({"id": f"color_{j:02d}", "image": name, "prompt": "圖中的形狀是什麼顏色？只回答顏色名稱。", "type": "choice", "expected": s["color"], "metric": "contains"})
    for j in range(10):
        img, labels, vals = chart(rng); name = f"vlm_smoke/chart_{j:02d}.png"; img.save(out / name)
        items.append({"id": f"chart_{j:02d}", "image": name, "prompt": "圖中哪一個類別的數值最高？只回答類別名稱。", "type": "choice", "expected": labels[int(np.argmax(vals))], "metric": "contains"})
    for j, p in enumerate([p for p in pages if p["kind"] == "invoice"][10:15] + [p for p in pages if p["kind"] == "invoice"][:5]):
        items.append({"id": f"invoice_{j:02d}", "image": p["file"], "prompt": "這張發票的合計金額是多少？只回答數字。", "type": "int", "expected": p["invoice"]["total"], "metric": "exact"})
    assert len(items) == 50, len(items)
    json.dump(items, open(out / "vlm_smoke/items.json", "w"), ensure_ascii=False, indent=1)
    # ---- manifest + freeze
    files = {str(p.relative_to(out)): sha(p) for p in sorted(out.rglob("*")) if p.is_file() and p.name != "manifest.json"}
    chars = sorted({ch for p in pages for l in p["lines"] for ch in l["text"]} | {ch for r in recs for ch in r["text"]})
    json.dump({"dataset": "npu_vision_v1", "seed": seed, "generator_sha256": sha(__file__), "counts": {"ocr_pages": len(pages), "rec_lines": len(recs), "retrieval_pairs": len(pairs), "vlm_items": len(items), "distinct_chars": len(chars)}, "files": files}, open(out / "manifest.json", "w"), indent=1)
    for p in sorted(out.rglob("*")):
        os.chmod(p, (p.stat().st_mode & ~(stat.S_IWUSR | stat.S_IWGRP | stat.S_IWOTH)))
    print(f"ocr {len(pages)}, rec {len(recs)}, retrieval {len(pairs)}, vlm {len(items)}, distinct chars {len(chars)}, files {len(files)}")


if __name__ == "__main__":
    main()