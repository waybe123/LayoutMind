![LayoutMind](docs/logo.svg)

# LayoutMind

A local document intelligence toolkit featuring OCR, document layout analysis, reading-order reconstruction, table extraction, structured document parsing, and reproducible extraction benchmarks.

## Install

Python 3.10–3.12 target. Local measurements used CPython 3.12.16 on Windows x64, Intel Core i7-12700H, 16 GB RAM. CPU only. CUDA unverified.

```sh
python -m pip install git+https://github.com/waybe123/LayoutMind.git@v1.0.0
layoutmind --help
layoutmind benchmark --seed 42
```

## Quick start

```python
from layoutmind import DocumentEvaluator, DocumentParser

print(DocumentEvaluator.text("Order 25", "Order 25"))
parser = DocumentParser(ocr_language="eng", detect_tables=True, detect_layout=True)
# document = parser.parse("document.pdf")
# document.export_json("document.json")
# document.export_markdown("document.md")

```

## Architecture and API

~~~mermaid
flowchart LR
File --> Page --> Native
Page --> Raster --> Tesseract
Native --> Words
Tesseract --> Words --> XYcut --> Blocks
Raster --> Grid --> Cells
Words --> Cells
Blocks --> Fields
~~~

### Local setup

Use the repository checkout for setup. Install with `python -m pip install ".[dev]"` then run `python examples/prepare.py`. This explicit download verifies checksums for the Apache-2.0 [Tesseract test fixtures](https://github.com/tesseract-ocr/test) and [fast language data](https://github.com/tesseract-ocr/tessdata_fast). Weights and images stay outside the wheel. Set TESSDATA_PREFIX and LAYOUTMIND_BENCH to the absolute data directory. In PowerShell use `$env:TESSDATA_PREFIX = (Resolve-Path data).Path` then `$env:LAYOUTMIND_BENCH = $env:TESSDATA_PREFIX`. Linux uses DejaVu Sans for test pages, Windows uses installed Arial.

Try `layoutmind parse sample.pdf output`, `layoutmind tables sample.png`, `layoutmind batch input output` or `layoutmind evaluate reference.txt extracted.txt`. inspect, forms, ocr and layout take a document path. Use a new output directory for exports. DocumentParser accepts max_pages, max_bytes, max_pixels and dpi. Optional preview writes marked PNGs. OCREngine accepts eng, tur or eng+tur with matching data files.

### Algorithms and limits

PDFium renders one page at a time without initializing scripting. Native glyphs are mapped to pixels. Rotated PDF pages use OCR. Boxes are [left, top, right, bottom] from the top-left of the displayed raster, in pixels, pages numbered from one. Tesseract confidence uses its own 0–100 scale. Native confidence is null. Recursive whitespace cuts order lines. Morphological opening and projection peaks recover one ruled grid per page. Cell assignment uses word centers. FormExtractor accepts colon-separated lines and regex templates. Region detection uses dilated connected components. Type labels and image detection are heuristic. Parent links remain null for flat blocks.

Batch caches by file hash and parser options. Change output folder after changing language models. Timeouts bound the result wait per future. Running processes may still finish during pool shutdown. Use trusted local files and sandbox untrusted documents separately. PDFium and Tesseract run native code. No embedded actions are invoked. CPU only. No reliable borderless or merged cells, arbitrary perspective correction or automatic orientation beyond EXIF. Keep CSV and Markdown viewers in safe mode.

### Measurements

20 generated pages cover ten fixture types twice, raw and Otsu. CER and WER normalize whitespace. Greedy one-to-one box matching uses IoU ≥ 0.5. Order compares matched pairs only. Synthetic layout compares annotated text spans against lines, so grouped table rows can score zero even with correct cell extraction. Grid values and form fields are evaluated separately. Borderless cells failed. The two external OCR samples are reported independently. Only 8071_093.3B has annotated zones here. Its high error includes multi-column ordering failures. Small fixtures do not establish production accuracy. No personal documents were used.


See [source](src/layoutmind/__init__.py) for signatures and [examples](examples/demo.py) for a runnable use case.
CLI operations share a deterministic experiment driver. Run `layoutmind --help` to list commands.

## Reproduction

From a checkout, install `pip install ".[dev]"`, run `pytest --cov=layoutmind`, then `python benchmarks/run.py`.
See [JSON](benchmarks/results.json) and [CSV](benchmarks/results.csv) for the detailed records.
Timing is sensitive to system load. Results are local experiments.

![Measured results](benchmarks/chart.png)

### Measurements

{'seed': 42, 'device': 'CPU', 'peak_vram_mb': None, 'python': '3.12.16', 'os': 'Windows', 'threads': 20, 'ram_gb': 16.87, 'cpu': 'Intel64 Family 6 Model 154 Stepping 3, GenuineIntel', 'runtime_s': 16.819980999920517, 'peak_ram_mb': 297.086976, 'versions': {'numpy': '2.5.5', 'psutil': '7.2.2', 'matplotlib': '3.11.2', 'layoutmind': '1.0.0'}}

name|p50_ms|p95_ms|cer|wer|f1
---|---|---|---|---|---
controlled raw|280.73|340.31|0|0|0.79091
controlled otsu|230.78|289.56|0.00076336|0.0025|0.79091
external phototest|||0|0|
external 8071_093.3B|||0.74176|0.94136|0.35294

See README for datasets, method and limitations. RAM is cumulative process peak on Windows. GPU memory was not measured.


## License

MIT for original code. Dependencies and external data retain their respective licenses.
