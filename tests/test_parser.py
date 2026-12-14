import pytest
from reportlab.pdfgen.canvas import Canvas
from PIL import Image
from layoutmind import (
    DocumentParser,
    DocumentPreprocessor,
    DocumentEvaluator,
    ReadingOrderEngine,
    TableExtractor,
    batch,
)
from layoutmind.experiment import fixture
import json
import os
from pathlib import Path


def test_native(tmp_path):
    path = tmp_path / "native.pdf"
    c = Canvas(str(path), pagesize=(320, 320))
    for i in range(2):
        c.drawString(20, 260, f"Order: {110 + i}")
        c.showPage()
    c.save()
    result = DocumentParser(dpi=144).parse(path)
    assert len(result.pages) == 2
    page = result.pages[0]
    assert page["native"] and abs(page["words"][0]["box"][0] - 40) < 4
    assert page["fields"]["Order"] == "110"
    result.export(tmp_path)
    assert (
        json.loads((tmp_path / "document.json").read_text())["fingerprint"]
        == result.fingerprint
    )
    with pytest.raises(FileExistsError):
        result.export_json(path)
    with pytest.raises(ValueError):
        DocumentParser(max_pages=1).parse(path)


def test_scan(tmp_path):
    path = tmp_path / "sample.png"
    fixture(0, path)
    c = Canvas(str(tmp_path / "scan.pdf"), pagesize=(480, 400))
    c.drawImage(str(path), 0, 0, 480, 400)
    c.save()
    page = DocumentParser(dpi=144).parse(tmp_path / "scan.pdf").pages[0]
    assert not page["native"] and "inventory" in " ".join(
        w["text"] for w in page["words"]
    )
    assert DocumentPreprocessor().apply(Image.open(path), "otsu", deskew=True).size == (
        960,
        800,
    )


def test_turkish(tmp_path):
    f = tmp_path / "turkish.png"
    fixture(8, f)
    page = DocumentParser("tur").parse(f).pages[0]
    assert "İzmir" in [w["text"] for w in page["words"]]


def test_table(tmp_path):
    path = tmp_path / "grid.png"
    fixture(5, path)
    cells = TableExtractor().extract(
        Image.open(path), [dict(box=[80, 130, 120, 180], text="Item")]
    )
    assert len(cells) == 3 and len(cells[0]) == 3 and cells[0][0]["text"] == "Item"


def test_order():
    blocks = [
        dict(box=[120, 0, 160, 40]),
        dict(box=[0, 50, 40, 80]),
        dict(box=[0, 0, 40, 30]),
    ]
    assert ReadingOrderEngine().order(blocks) == blocks[::-1]
    assert DocumentEvaluator.iou([0, 0, 2, 2], [0, 0, 1, 2]) == 0.5


def test_batch(tmp_path):
    fixture(0, tmp_path / "a.png")
    (tmp_path / "bad.png").write_bytes(b"bad")
    out = tmp_path / "out"
    r = batch(tmp_path, out, workers=1)
    assert r["a.png"] == "parsed" and r["bad.png"] != "parsed"
    assert batch(tmp_path, out, workers=1)["a.png"] == "cached"


def test_external():
    f = Path(os.environ["LAYOUTMIND_BENCH"]) / "phototest.tif"
    result = DocumentParser().parse(f)
    assert len(result.pages[0]["words"]) > 20
