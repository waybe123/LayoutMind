# layoutmind measurements

{'seed': 42, 'device': 'CPU', 'peak_vram_mb': None, 'python': '3.12.16', 'os': 'Windows', 'threads': 20, 'ram_gb': 16.87, 'cpu': 'Intel64 Family 6 Model 154 Stepping 3, GenuineIntel', 'runtime_s': 16.819980999920517, 'peak_ram_mb': 297.086976, 'versions': {'numpy': '2.5.5', 'psutil': '7.2.2', 'matplotlib': '3.11.2', 'layoutmind': '1.0.0'}}

name|p50_ms|p95_ms|cer|wer|f1
---|---|---|---|---|---
controlled raw|280.73|340.31|0|0|0.79091
controlled otsu|230.78|289.56|0.00076336|0.0025|0.79091
external phototest|||0|0|
external 8071_093.3B|||0.74176|0.94136|0.35294

See README for datasets, method and limitations. RAM is cumulative process peak on Windows. GPU memory was not measured.
