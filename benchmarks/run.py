from pathlib import Path
import json
import csv
import platform
import psutil
import time
import importlib.metadata as meta
import matplotlib.pyplot as plt
import numpy as np
import layoutmind.experiment as exp

if __name__ == "__main__":
    root = Path(__file__).resolve().parent
    start = time.perf_counter()
    seed = json.loads((root.parent / "configs/default.json").read_text())["seed"]
    rows = exp.run(seed=seed)
    info = dict(
        seed=seed,
        device="CPU",
        peak_vram_mb=None,
        python=platform.python_version(),
        os=platform.system(),
        threads=psutil.cpu_count(),
        ram_gb=round(psutil.virtual_memory().total / 1e9, 2),
        cpu=platform.processor(),
        runtime_s=time.perf_counter() - start,
        peak_ram_mb=getattr(psutil.Process().memory_info(), "peak_wset", 0) / 1e6
        or None,
        versions={
            k: meta.version(k) for k in ["numpy", "psutil", "matplotlib", "layoutmind"]
        },
    )

    def convert(v):
        if isinstance(v, np.generic):
            return v.item()
        if isinstance(v, np.ndarray):
            return v.tolist()
        raise TypeError(type(v))

    (root / "results.json").write_text(
        json.dumps(
            dict(environment=info, results=rows),
            default=convert,
            indent=2,
            allow_nan=False,
        ),
        encoding="utf8",
    )
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with (root / "results.csv").open("w", newline="", encoding="utf8") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)
    fields = [
        k
        for k in "name accuracy macro_f1 perplexity validation_loss params active train_s p50_ms p95_ms tokens_s peak_ram_mb ate bias rmse coverage worst ece auroc cer wer f1".split()
        if k in keys
    ]

    def fmt(x):
        return f"{x:.5g}" if isinstance(x, float) else str(x)

    lines = [
        "# layoutmind measurements",
        "",
        str(info),
        "",
        "|".join(fields),
        "|".join(["---"] * len(fields)),
    ]
    lines += ["|".join(fmt(r.get(k, "")) for k in fields) for r in rows]
    lines += [
        "",
        "See README for datasets, method and limitations. RAM is cumulative process peak on Windows. GPU memory was not measured.",
    ]
    (root / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf8")
    field = "cer"
    subset = [r for r in rows if r.get(field) is not None][:20]
    fig, ax = plt.subplots(figsize=(9, max(3, len(subset) * 0.42)))
    ax.barh([r["name"] for r in subset], [r[field] for r in subset], color="#187f80")
    ax.set_xlabel(field)
    ax.set_title("layoutmind • CPU experiment")
    fig.tight_layout()
    fig.savefig(root / "chart.png", dpi=130)
    print("\n".join(lines[:16]))
