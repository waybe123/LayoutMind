"""Local PDF and raster extraction with top-left pixel coordinates."""

import csv
import hashlib
import json
import os
import re
import logging
from pathlib import Path
from dataclasses import dataclass, asdict
import cv2
import numpy as np
import pypdfium2 as pdf
from PIL import Image, ImageDraw, ImageOps
from tesserocr import PyTessBaseAPI, RIL, PSM


def digest(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def union(items):
    boxes = np.asarray([w["box"] for w in items])
    return [int(v) for v in [*boxes[:, :2].min(0), *boxes[:, 2:].max(0)]]


class DocumentLoader:
    def __init__(self, max_pages=50, max_bytes=50000000, max_pixels=20000000, dpi=200):
        self.max_pages, self.max_bytes, self.max_pixels, self.dpi = (
            max_pages,
            max_bytes,
            max_pixels,
            dpi,
        )

    def check(self, w, h):
        if w * h > self.max_pixels or min(w, h) <= 0:
            raise ValueError("Page size limit")

    def pages(self, path):
        path = Path(path)
        if path.stat().st_size > self.max_bytes:
            raise ValueError("File size limit")
        if path.suffix.lower() == ".pdf":
            scale = self.dpi / 72
            with pdf.PdfDocument(path) as doc:
                if len(doc) > self.max_pages:
                    raise ValueError("Page count limit")
                for i in range(len(doc)):
                    page = doc[i]
                    self.check(*(np.ceil(np.array(page.get_size()) * scale)))
                    bitmap = page.render(scale=scale)
                    image = bitmap.to_pil().convert("RGB")
                    tp = page.get_textpage()
                    if tp.count_chars() > 250000:
                        raise ValueError("Text size limit")
                    words = []
                    chars = []
                    line = 0
                    for j in range(tp.count_chars() + 1):
                        c = tp.get_text_range(j, 1) if j < tp.count_chars() else " "
                        if not c.strip():
                            if chars:
                                words.append(
                                    dict(
                                        text="".join(a["text"] for a in chars),
                                        box=union(chars),
                                        line=line,
                                        confidence=None,
                                    )
                                )
                                chars = []
                            if c == "\n":
                                line += 1
                        elif not page.get_rotation():
                            left, b, r, t = tp.get_charbox(j)
                            chars.append(
                                dict(
                                    text=c,
                                    box=[
                                        left * scale,
                                        image.height - t * scale,
                                        r * scale,
                                        image.height - b * scale,
                                    ],
                                )
                            )
                    yield image, words, page.get_rotation(), self.dpi
                    page.close()
        else:
            with Image.open(path) as im:
                if im.format not in ("PNG", "JPEG", "TIFF", "BMP"):
                    raise ValueError("Unsupported image")
                if getattr(im, "n_frames", 1) > self.max_pages:
                    raise ValueError("Page count limit")
                for j in range(getattr(im, "n_frames", 1)):
                    im.seek(j)
                    self.check(*im.size)
                    yield (
                        ImageOps.exif_transpose(im).convert("RGB"),
                        [],
                        0,
                        float(im.info.get("dpi", (0,))[0]),
                    )


class DocumentPreprocessor:
    def apply(self, image, mode="gray", angle=0, deskew=False, border=0):
        a = np.asarray(
            image.convert("L").rotate(angle, expand=True, fillcolor=255)
        ).copy()
        if border:
            a[:border] = a[-border:] = 255
            a[:, :border] = a[:, -border:] = 255
        if deskew:
            y, x = np.where(a < 150)
            if len(x) > 10:
                theta = cv2.minAreaRect(np.column_stack((x, y)).astype("float32"))[-1]
                theta = (theta + 45) % 90 - 45
                h, w = a.shape
                a = cv2.warpAffine(
                    a,
                    cv2.getRotationMatrix2D((w / 2, h / 2), theta, 1),
                    (w, h),
                    borderValue=255,
                )
        if mode == "otsu":
            a = cv2.threshold(a, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1]
        elif mode == "adaptive":
            a = cv2.adaptiveThreshold(
                a, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 31, 10
            )
        elif mode == "denoise":
            a = cv2.medianBlur(a, 3)
        elif mode == "contrast":
            a = cv2.equalizeHist(a)
        elif mode != "gray":
            raise ValueError("Unknown preprocessing mode")
        return Image.fromarray(a)


class OCREngine:
    def __init__(self, language="eng", data=None):
        self.language = language
        self.data = data or os.environ.get("TESSDATA_PREFIX")

    def read(self, image: Image.Image):
        options = dict(path=str(self.data)) if self.data else {}
        with PyTessBaseAPI(lang=self.language, psm=PSM.AUTO, **options) as api:
            api.SetImage(image)
            api.Recognize()
            it = api.GetIterator()
            words = []
            line = 0
            while it and not it.Empty(RIL.WORD):
                if it.IsAtBeginningOf(RIL.TEXTLINE):
                    line += 1
                text = it.GetUTF8Text(RIL.WORD)
                if text:
                    words.append(
                        dict(
                            text=text,
                            box=list(it.BoundingBox(RIL.WORD)),
                            line=line,
                            confidence=float(it.Confidence(RIL.WORD)),
                        )
                    )
                if not it.Next(RIL.WORD):
                    break
            return words


class ReadingOrderEngine:
    def order(self, blocks):
        if len(blocks) < 2:
            return blocks
        for axis in (0, 1):
            ordered = sorted(blocks, key=lambda b: b["box"][axis])
            end = ordered[0]["box"][axis + 2]
            gaps = []
            for j, b in enumerate(ordered[1:], 1):
                gaps.append((b["box"][axis] - end, j))
                end = max(end, b["box"][axis + 2])
            gap, j = max(gaps)
            if gap > (30 if axis == 0 else 0):
                return self.order(ordered[:j]) + self.order(ordered[j:])
        return sorted(blocks, key=lambda b: (b["box"][1], b["box"][0]))


class LayoutAnalyzer:
    def lines(self, words, height):
        groups = {}
        for w in words:
            groups.setdefault(w["line"], []).append(w)
        blocks = []
        median = np.median([w["box"][3] - w["box"][1] for w in words]) if words else 0
        for group in groups.values():
            box = union(group)
            text = " ".join(w["text"] for w in group)
            size = box[3] - box[1]
            kind = "paragraph"
            if box[1] > 0.9 * height:
                kind = "page_number" if text.isdigit() else "footer"
            elif size > 1.55 * median:
                kind = "title"
            elif size > 1.25 * median:
                kind = "heading"
            elif box[1] < 0.06 * height:
                kind = "header"
            elif re.match(r"^([-•*]|\d+\.) ", text):
                kind = "list"
            blocks.append(
                dict(
                    box=box,
                    text=text,
                    type=kind,
                    confidence=float(np.mean([w["confidence"] for w in group]))
                    if group[0]["confidence"] is not None
                    else None,
                )
            )
        return ReadingOrderEngine().order(blocks)

    def regions(self, image):
        gray = np.asarray(image.convert("L"))
        bw = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)[1]
        k = max(3, image.width // 100)
        joined = cv2.dilate(bw, np.ones((k, k * 2), np.uint8))
        stats = cv2.connectedComponentsWithStats(joined)[2]
        return [
            list(map(int, [x, y, x + w, y + h]))
            for x, y, w, h, area in stats[1:]
            if area > k * k * 3
        ]


class TableExtractor:
    def extract(self, image, words):
        a = cv2.threshold(
            np.asarray(image.convert("L")), 150, 255, cv2.THRESH_BINARY_INV
        )[1]
        h, w = a.shape
        horizontal = cv2.morphologyEx(
            a, cv2.MORPH_OPEN, np.ones((1, max(25, w // 12)), np.uint8)
        )
        vertical = cv2.morphologyEx(
            a, cv2.MORPH_OPEN, np.ones((max(25, h // 15), 1), np.uint8)
        )

        def peaks(profile):
            p = np.flatnonzero(profile > 255 * 40)
            return [
                int(g.mean())
                for g in np.split(p, np.flatnonzero(np.diff(p) > 1) + 1)
                if len(g)
            ]

        xs, ys = peaks(vertical.sum(0)), peaks(horizontal.sum(1))
        if min(len(xs), len(ys)) < 2 or len(xs) * len(ys) > 5000:
            return []
        cells = []
        for t, b in zip(ys, ys[1:]):
            row = []
            for left, r in zip(xs, xs[1:]):
                text = " ".join(
                    word["text"]
                    for word in words
                    for x, y, u, v in [word["box"]]
                    if left <= (x + u) / 2 < r and t <= (y + v) / 2 < b
                )
                row.append(dict(box=[left, t, r, b], text=text))
            cells.append(row)
        return cells


class FormExtractor:
    def extract(self, blocks, templates=None):
        text = "\n".join(b["text"] for b in blocks)
        fields = dict(re.findall(r"^([^:\n]{1,50}):\s*([^\n]+)", text, re.M))
        for name, pattern in (templates or {}).items():
            m = re.search(pattern, text)
            if m:
                fields[name] = m.group(1) if m.groups() else m.group()
        return fields


@dataclass
class DocumentResult:
    fingerprint: str
    pages: list

    def export_json(self, path):
        with open(path, "x", encoding="utf8") as f:
            json.dump(asdict(self), f, ensure_ascii=False)

    def export_markdown(self, path):
        with open(path, "x", encoding="utf8") as f:
            for p in self.pages:
                for b in p["blocks"]:
                    if b["type"] != "table":
                        f.write(
                            ("# " if b["type"] == "title" else "") + b["text"] + "\n\n"
                        )
                for j, row in enumerate(p["table"]):
                    f.write(
                        "| "
                        + " | ".join(c["text"].replace("|", "\\|") for c in row)
                        + " |\n"
                    )
                    if not j:
                        f.write("|" + "---|" * len(row) + "\n")

    def export(self, folder):
        root = Path(folder)
        root.mkdir(parents=True, exist_ok=True)
        self.export_json(root / "document.json")
        self.export_markdown(root / "document.md")
        with (
            (root / "blocks.jsonl").open("x", encoding="utf8") as f,
            (root / "document.txt").open("x", encoding="utf8") as t,
        ):
            for p in self.pages:
                for b in p["blocks"]:
                    f.write(json.dumps(b) + "\n")
                    t.write(b["text"] + "\n")
                if p["table"]:
                    with (root / f"table-{p['page']}.csv").open(
                        "x", newline="", encoding="utf8"
                    ) as g:
                        csv.writer(g).writerows(
                            [
                                [
                                    (
                                        "'" + c["text"]
                                        if c["text"].startswith(("=", "+", "-", "@"))
                                        else c["text"]
                                    )
                                    for c in row
                                ]
                                for row in p["table"]
                            ]
                        )


class DocumentParser:
    def __init__(
        self,
        ocr_language="eng",
        detect_tables=True,
        detect_layout=True,
        data=None,
        **limits,
    ):
        self.loader = DocumentLoader(**limits)
        self.ocr = OCREngine(ocr_language, data)
        self.tables = detect_tables
        self.layout = detect_layout

    def parse(
        self, path, preprocess=None, force_ocr=False, preview=None, templates=None
    ) -> DocumentResult:
        pages = []
        if Path(path).stat().st_size > self.loader.max_bytes:
            raise ValueError("File size limit")
        fingerprint = digest(path)
        for n, (image, native, rotation, dpi) in enumerate(self.loader.pages(path), 1):
            method = "native" if native and not force_ocr else "ocr"
            if preprocess and method == "ocr":
                image = DocumentPreprocessor().apply(image, preprocess)
            source = image
            if self.tables and method == "ocr" and TableExtractor().extract(image, []):
                gray = np.asarray(image.convert("L")).copy()
                bw = (gray < 150).astype("uint8")
                for shape in [
                    (1, max(25, image.width // 12)),
                    (max(25, image.height // 15), 1),
                ]:
                    lines = cv2.morphologyEx(
                        bw, cv2.MORPH_OPEN, np.ones(shape, np.uint8)
                    )
                    gray[lines > 0] = 255
                source = Image.fromarray(gray)
            words = native if method == "native" else self.ocr.read(source)
            layout = LayoutAnalyzer()
            lines = layout.lines(words, image.height)
            table = TableExtractor().extract(image, words) if self.tables else []
            regions = layout.regions(image) if self.layout else []
            blocks = lines.copy()
            if not self.layout:
                for line in blocks:
                    line["type"] = "text"
            if table:
                blocks.append(
                    dict(
                        type="table",
                        box=union([c for row in table for c in row]),
                        text="",
                        confidence=None,
                    )
                )
            for left, t, r, b in regions:
                if (r - left) * (
                    b - t
                ) > 0.015 * image.width * image.height and not any(
                    left <= w["box"][0] < r and t <= w["box"][1] < b for w in words
                ):
                    blocks.append(
                        dict(
                            type="image", box=[left, t, r, b], text="", confidence=None
                        )
                    )
            blocks = ReadingOrderEngine().order(blocks)
            for j, block in enumerate(blocks):
                block.update(id=f"{n}-{j}", page=n, order=j, parent=None, method=method)
            if preview:
                draw = ImageDraw.Draw(image)
                for block in blocks:
                    draw.rectangle(
                        block["box"],
                        outline="red" if image.mode == "RGB" else 0,
                        width=2,
                    )
                folder = Path(preview)
                folder.mkdir(exist_ok=True, parents=True)
                with (folder / f"{fingerprint}-{n}.png").open("xb") as f:
                    image.save(f, format="PNG")
            pages.append(
                dict(
                    page=n,
                    width=image.width,
                    height=image.height,
                    rotation=rotation,
                    dpi=dpi,
                    native=bool(native),
                    words=words,
                    blocks=blocks,
                    regions=regions,
                    table=table,
                    fields=FormExtractor().extract(lines, templates),
                )
            )
        return DocumentResult(fingerprint, pages)


class DocumentEvaluator:
    @staticmethod
    def text(reference, actual):
        from rapidfuzz.distance import Levenshtein

        a, b = [" ".join(s.split()) for s in (reference, actual)]
        return dict(
            cer=Levenshtein.distance(a, b) / max(1, len(a)),
            wer=Levenshtein.distance(a.split(), b.split()) / max(1, len(a.split())),
            exact=a == b,
        )

    @staticmethod
    def iou(a, b):
        left, t, r, u = a
        x, y, z, w = b
        inter = max(0, min(r, z) - max(left, x)) * max(0, min(u, w) - max(t, y))
        return inter / max(1, (r - left) * (u - t) + (z - x) * (w - y) - inter)


def _parse(path, options):
    return asdict(DocumentParser(**options).parse(path))


def batch(folder, output, workers=2, timeout=60, **options):
    from concurrent.futures import ProcessPoolExecutor

    root = Path(output)
    root.mkdir(parents=True, exist_ok=True)
    cache = hashlib.sha256(
        json.dumps(options, sort_keys=True, default=str).encode()
    ).hexdigest()[:12]
    results = {}
    paths = [
        p
        for p in Path(folder).iterdir()
        if p.suffix.lower()
        in (".pdf", ".png", ".jpg", ".jpeg", ".tiff", ".tif", ".bmp")
        and p.is_file()
        and not p.is_symlink()
    ]
    with ProcessPoolExecutor(max_workers=min(4, max(1, workers))) as pool:
        pending = {}
        for path in paths:
            try:
                if path.stat().st_size > options.get("max_bytes", 50000000):
                    raise ValueError("Oversized")
                dest = root / f"{digest(path)}-{cache}.json"
                if dest.exists():
                    results[path.name] = "cached"
                else:
                    pending[path] = (dest, pool.submit(_parse, path, options))
            except Exception as e:
                results[path.name] = type(e).__name__
        for path, (dest, job) in pending.items():
            try:
                result = job.result(timeout=timeout)
                if not dest.exists():
                    with dest.open("x", encoding="utf8") as f:
                        json.dump(result, f)
                results[path.name] = "parsed"
            except Exception as e:
                results[path.name] = type(e).__name__
            logging.info("Processed %d/%d", len(results), len(paths))
    return results
