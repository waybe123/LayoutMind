"""Explicitly download and verify Apache-2.0 Tesseract fixtures and language files."""

from pathlib import Path
from urllib.request import urlopen
import hashlib
import sys

checks = {
    "8071_093.3B.tif": "D4F01CBA19C99F8894D94A6D43EB8ED8013F8CF17FC08AF9346BB9FB3697D452",
    "8071_093.3B.txt": "29F290E47012A809F5139C796493B3C693E44E009DD8FB3DAFE15420E8B4C7D5",
    "8071_093.3B.uzn": "B18F3F0949379D8A37587126CD8F87E81B4F8C1C576105125E240625100A49D6",
    "eng.traineddata": "7D4322BD2A7749724879683FC3912CB542F19906C83BCC1A52132556427170B2",
    "phototest.gold.txt": "76EF157BAEB6AB275B7D90F310477A8060D5822AEA2B2E05D480F459B016A6ED",
    "phototest.tif": "D2241A1EB6D6CD2EB6544B8E228C2862C852B7467D16ED636CAA32179B780692",
    "tur.traineddata": "7393381111E1152420FC4092CB44EEF4237580D21B92BF30D7D221AAD192C6B7",
}
folder = Path(sys.argv[1] if len(sys.argv) > 1 else "data")
folder.mkdir(exist_ok=True)
for name, checksum in checks.items():
    repo = (
        "tessdata_fast/main/" if name.endswith("traineddata") else "test/main/testing/"
    )
    dest = folder / name
    if dest.exists():
        raw = dest.read_bytes()
    else:
        with urlopen(
            "https://raw.githubusercontent.com/tesseract-ocr/" + repo + name, timeout=45
        ) as response:
            raw = response.read()
    if hashlib.sha256(raw).hexdigest().upper() != checksum:
        raise ValueError(name)
    if not dest.exists():
        with dest.open("xb") as f:
            f.write(raw)
