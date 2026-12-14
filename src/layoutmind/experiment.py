"""Synthetic fixtures are generated locally. External evaluation requires explicit setup."""

from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from dataclasses import asdict
import os
from itertools import combinations
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageFilter
from . import DocumentParser, DocumentEvaluator, batch


def fixture(index, path):
    kind = [
        "single",
        "columns",
        "rotated",
        "blur",
        "contrast",
        "grid",
        "borderless",
        "form",
        "Turkish",
        "mixed",
    ][index % 10]
    image = Image.new("RGB", (960, 800), "white")
    draw = ImageDraw.Draw(image)
    font = ImageFont.truetype(
        "arial.ttf" if os.name == "nt" else "DejaVuSans.ttf", 31 + index // 10
    )
    boxes = []
    values = []
    fields = {}
    cells = []

    def add(x, y, text):
        draw.text(
            (x, y),
            text,
            fill=(175, 175, 175) if kind == "contrast" else "black",
            font=font,
        )
        boxes.append(list(draw.textbbox((x, y), text, font=font)))
        values.append(text)

    if kind in ("grid", "borderless"):
        for i in range(4):
            if kind == "grid":
                draw.line(
                    (60, 120 + 120 * i, 900, 120 + 120 * i), fill="black", width=3
                )
                draw.line((60 + 280 * i, 120, 60 + 280 * i, 480), fill="black", width=3)
        for i, row in enumerate(
            [
                ["Item", "Units", "Price"],
                ["Paper", "25", "120"],
                ["Books", "30", str(500 + index)],
            ]
        ):
            for j, value in enumerate(row):
                x, y = 60 + j * 280, 120 + i * 120
                add(x + 40, y + 35, value)
                cells.append(dict(text=value, box=[x, y, x + 280, y + 120]))
    elif kind == "columns":
        for j in range(2):
            for i in range(5):
                add(60 + 470 * j, 80 + 75 * i, f"Section {j + 1} entry {i + 1}")
    elif kind == "form":
        fields = dict(
            Order=str(12345 + index), Date="2026-04-18", Currency="USD", Total="435.20"
        )
        for i, (k, v) in enumerate(fields.items()):
            add(70, 90 + i * 90, f"{k}: {v}")
    else:
        for i, text in enumerate(
            ["İstanbul ve İzmir", "Çalışma günü", "Ağaç ve güneş", "Öğrenci ücreti"]
            if kind == "Turkish"
            else [
                f"Annual inventory report {index + 1}",
                "Paper and office supplies",
                "Delivery scheduled for Monday",
                "Storage room number seven",
                "Review the final total",
            ]
        ):
            add(70, 100 + i * 70, text)
        if kind == "mixed":
            draw.rectangle((90, 510, 450, 710), fill="#506983")
    if kind == "rotated":
        image = image.rotate(3, fillcolor="white")
        import cv2

        matrix = cv2.getRotationMatrix2D((480, 400), 3, 1)
        boxes = [
            list(
                cv2.boundingRect(
                    cv2.transform(
                        np.float32([[[x, y], [x, b], [a, y], [a, b]]]), matrix
                    )
                )
            )
            for x, y, a, b in boxes
        ]
        boxes = [[x, y, x + w, y + h] for x, y, w, h in boxes]
    if kind == "blur":
        image = image.filter(ImageFilter.GaussianBlur(1.6))
    image.save(path)
    return kind, values, boxes, fields, cells


def match(gold, pred):
    pairs = []
    for i, j in sorted(
        ((i, j) for i in range(len(gold)) for j in range(len(pred))),
        key=lambda ij: -DocumentEvaluator.iou(gold[ij[0]], pred[ij[1]]),
    ):
        if DocumentEvaluator.iou(gold[i], pred[j]) >= 0.5 and all(
            i != a and j != b for a, b in pairs
        ):
            pairs.append((i, j))
    return pairs


def ratios(n, a, b):
    return dict(precision=n / max(1, b), recall=n / max(1, a), f1=2 * n / max(1, a + b))


def evaluate(parser, path, ref, boxes, mode, real=False):
    start = perf_counter()
    page = parser.parse(path, preprocess=mode).pages[0]
    ms = (perf_counter() - start) * 1000
    lines = [b for b in page["blocks"] if b["text"]]
    metrics = DocumentEvaluator.text(ref, " ".join(b["text"] for b in lines))
    if boxes:
        pred = page["regions"] if real else [b["box"] for b in lines]
        pairs = match(boxes, pred)
        metrics.update(
            **ratios(len(pairs), len(boxes), len(pred)),
            mean_matched_iou=float(
                np.mean([DocumentEvaluator.iou(boxes[i], pred[j]) for i, j in pairs])
            )
            if pairs
            else None,
        )
        if len(pairs) > 1 and not real:
            order = np.mean(
                [(a - c) * (b - d) > 0 for (a, b), (c, d) in combinations(pairs, 2)]
            )
            metrics.update(pairwise=order, order_error=1 - order)
    return page, dict(**metrics, ms=ms)


def run(command="benchmark", inputs=(), seed=42):
    if command == "batch":
        return batch(*inputs)
    if command == "evaluate":
        return DocumentEvaluator.text(
            *(Path(p).read_text(encoding="utf8") for p in inputs)
        )
    if command != "benchmark":
        doc = DocumentParser().parse(inputs[0], force_ocr=command == "ocr")
        if len(inputs) > 1:
            doc.export(inputs[1])
        if command == "parse":
            return asdict(doc)
        if command == "inspect":
            return [
                {
                    k: v
                    for k, v in p.items()
                    if k in ("page", "width", "height", "rotation", "native", "dpi")
                }
                for p in doc.pages
            ]
        return [
            p[
                {
                    "ocr": "words",
                    "layout": "blocks",
                    "tables": "table",
                    "forms": "fields",
                }[command]
            ]
            for p in doc.pages
        ]
    records = []
    with TemporaryDirectory() as tmp:
        path = Path(tmp) / "sample.png"
        for index in range(20):
            kind, values, boxes, fields, cells = fixture(index, path)
            parser = DocumentParser("tur" if kind == "Turkish" else "eng")
            for mode in (None, "otsu"):
                page, m = evaluate(parser, path, " ".join(values), boxes, mode)
                m.update(name=f"{index + 1} {kind} {mode or 'raw'}", mode=mode or "raw")
                if fields:
                    n = sum(page["fields"].get(k) == v for k, v in fields.items())
                    m["form"] = dict(
                        **ratios(n, len(fields), len(page["fields"])),
                        exact=fields == page["fields"],
                    )
                if cells:
                    found = [c for row in page["table"] for c in row]
                    pairs = match([c["box"] for c in cells], [c["box"] for c in found])
                    m["table"] = dict(
                        **ratios(len(pairs), 9, len(found)),
                        text_accuracy=sum(
                            cells[i]["text"] == found[j]["text"] for i, j in pairs
                        )
                        / 9,
                        rows=len(page["table"]) == 3,
                        columns=bool(found) and len(page["table"][0]) == 3,
                    )
                records.append(m)
    rows = []
    for mode in ("raw", "otsu"):
        sub = [r for r in records if r["mode"] == mode]
        times = [r["ms"] for r in sub]
        rows.append(
            dict(
                name="controlled " + mode,
                p50_ms=np.median(times),
                p95_ms=np.percentile(times, 95),
                pages_s=1000 / np.mean(times),
                **{
                    k: np.mean([r[k] for r in sub])
                    for k in ("cer", "wer", "exact", "precision", "recall", "f1")
                },
                pages=sub,
            )
        )
    data = Path(os.environ.get("LAYOUTMIND_BENCH", "data"))
    for name in ("phototest", "8071_093.3B"):
        ref = (
            data / (name + (".gold.txt" if name == "phototest" else ".txt"))
        ).read_text(encoding="latin1")
        boxes = []
        if name != "phototest":
            for line in (data / (name + ".uzn")).read_text().splitlines():
                x, y, w, h = map(int, line.split()[:4])
                boxes.append([x, y, x + w, y + h])
        page, m = evaluate(
            DocumentParser(detect_tables=False),
            data / (name + ".tif"),
            ref,
            boxes,
            None,
            True,
        )
        rows.append(dict(name="external " + name, **m))
    return rows
