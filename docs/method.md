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
