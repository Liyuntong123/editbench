import csv
import html
import io
import json
import math
import os
from collections import Counter
from pathlib import Path
from urllib.parse import quote

from .datasets import digest, read_json
from .runner import read_results
from .storage import write_json, write_text

EFFICIENCY = ("steps", "nfe", "seconds", "peak_cuda_allocated_bytes")


def _as_url(path, output):
    return quote(os.path.relpath(path, output), safe="/")


def _formatted(value):
    if value is None:
        return "—"
    if isinstance(value, float):
        return f"{value:.5g}"
    return str(value)


def _aggregate(rows, keys):
    statuses = Counter(row["status"] for row in rows)
    summary = {"expected": len(rows), "status": dict(statuses), "metrics": {}}
    for key in keys:
        values = [float(row[key]) for row in rows if row.get(key) is not None]
        if not values:
            continue
        average = sum(values) / len(values)
        if math.isnan(average):
            average = None
        elif math.isinf(average):
            average = "inf" if average > 0 else "-inf"
        summary["metrics"][key] = {"mean": average, "count": len(values)}
    return summary


def compare_runs(directories, output):
    directories = [Path(path).resolve() for path in directories]
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    loaded = []
    for directory in directories:
        manifest = read_json(directory / "run.json")
        samples = read_json(directory / "samples.json")
        results = read_results(directory, samples)
        score_file = directory / "scores.json"
        scores = read_json(score_file) if score_file.exists() else {}
        for sample_id, row in results.items():
            score = scores.get("samples", {}).get(sample_id, {})
            if score.get("output_signature") == digest(row):
                row.update(score.get("metrics", {}))
                if "error" in score:
                    row["evaluation_error"] = score["error"]
        loaded.append((directory, manifest, samples, results, scores.get("protocol")))
    if not loaded:
        raise ValueError("Choose at least one run to compare")
    dataset = loaded[0][1]["dataset"]
    if any(item[1]["dataset"] != dataset for item in loaded):
        raise ValueError("Comparison requires the same dataset and selected sample IDs")
    protocols = [item[4] for item in loaded if item[4] is not None]
    if any(protocol != protocols[0] for protocol in protocols):
        raise ValueError(
            "Comparison requires matching evaluation protocols. Score each run identically."
        )
    sample_list = loaded[0][2]
    score_names = protocols[0]["metrics"] if protocols else []
    keys = [*score_names, *EFFICIENCY]
    names = [item[1]["config"]["name"] for item in loaded]
    if len(set(names)) != len(names):
        raise ValueError("Comparison requires distinct run names")
    paired = [
        sample["id"]
        for sample in sample_list
        if all(
            results[sample["id"]]["status"] == "ok" for _, _, _, results, _ in loaded
        )
    ]
    scored = [
        sample["id"]
        for sample in sample_list
        if score_names
        and all(
            all(key in results[sample["id"]] for key in score_names)
            for _, _, _, results, _ in loaded
        )
    ]
    categories = sorted({sample["category"] for sample in sample_list})
    summary = {
        "dataset": dataset,
        "evaluation": protocols[0] if protocols else None,
        "common_success": len(paired),
        "common_scored": len(scored),
        "runs": {},
    }
    csv_file = io.StringIO(newline="")
    fields = [
        "sample_id",
        "category",
        "run",
        "status",
        "error",
        "evaluation_error",
        "source_prompt",
        "target_prompt",
        "conditions",
        "result",
        *keys,
    ]
    writer = csv.DictWriter(csv_file, fieldnames=fields)
    writer.writeheader()

    def cell(value):
        return html.escape(_formatted(value))

    def picture(path, alt):
        if not path.is_file():
            return ""
        url = _as_url(path, output)
        return f'<a href="{url}"><img src="{url}" alt="{cell(alt)}" loading="lazy"></a>'

    for name, (directory, manifest, _, results, _) in zip(names, loaded, strict=True):
        summary["runs"][name] = {
            "run_config": manifest["config"],
            "source": manifest["source"],
            "overall": _aggregate(list(results.values()), keys),
            "common_success": _aggregate([results[key] for key in paired], keys),
            "common_scored": _aggregate([results[key] for key in scored], keys),
            "by_category": {
                category: _aggregate(
                    [
                        results[sample["id"]]
                        for sample in sample_list
                        if sample["category"] == category
                    ],
                    keys,
                )
                for category in categories
            },
        }
        runtime_path = directory / "runtime.json"
        if runtime_path.is_file():
            summary["runs"][name]["runtime"] = read_json(runtime_path)

    rows = []
    for sample in sample_list:
        sample_id = sample["id"]
        sort_values = []
        cells = []
        for name, (directory, _, _, results, _) in zip(names, loaded, strict=True):
            row = results[sample_id]
            sort_values.extend(row.get(key) for key in keys)
            output_image = directory / row["image"] if row.get("image") else None
            error = row.get("error", row.get("evaluation_error", ""))
            values = "".join(
                f"<dt>{cell(key)}</dt><dd>{cell(row[key])}</dd>"
                for key in keys
                if key in row
            )
            thumbnail = picture(output_image, name) if output_image else ""
            cells.append(
                f"<td>{thumbnail}<p>{cell(row['status'])} {cell(error)}</p><dl>{values}</dl></td>"
            )
            writer.writerow(
                {
                    "sample_id": sample_id,
                    "category": sample["category"],
                    "run": name,
                    "source_prompt": sample["source_prompt"],
                    "target_prompt": sample["target_prompt"],
                    "status": row["status"],
                    "error": row.get("error"),
                    "evaluation_error": row.get("evaluation_error"),
                    "conditions": ",".join(row.get("conditions", [])),
                    "result": _as_url(output_image, output) if output_image else None,
                    **{key: row.get(key) for key in keys},
                }
            )
        ordering = html.escape(json.dumps(sort_values), quote=True)
        source_cell = picture(Path(sample["image"]), "Source image")
        rows.append(
            f'<tr data-values="{ordering}" data-category="{cell(sample["category"])}"><td>'
            f"<strong>{cell(sample_id)}</strong> · {cell(sample['category'])}{source_cell}"
            f"<p>{cell(sample['source_prompt'])} → {cell(sample['target_prompt'])}</p></td>"
            + "".join(cells)
            + "</tr>"
        )
    overview = []
    bands = [
        ("All", "overall"),
        ("Common successful edits", "common_success"),
        ("Common scored edits", "common_scored"),
    ]
    for name, run_summary in summary["runs"].items():
        aggregates = [(label, run_summary[key]) for label, key in bands]
        aggregates += list(run_summary["by_category"].items())
        for label, aggregate in aggregates:
            metrics_cells = []
            for key in keys:
                item = aggregate["metrics"].get(key)
                metrics_cells.append(
                    f"<td>{cell(item['mean'])} ({item['count']})</td>"
                    if item
                    else "<td>—</td>"
                )
            counts = aggregate["status"]
            status = ", ".join(
                f"{key} {value}" for key, value in sorted(counts.items())
            )
            overview.append(
                f"<tr><td>{cell(name)}</td><td>{cell(label)}</td>"
                f"<td>{aggregate['expected']}</td><td>{cell(status)}</td>"
                + "".join(metrics_cells)
                + "</tr>"
            )
    options = "".join(
        f'<option value="{index}">{cell(name)} · {cell(key)}</option>'
        for index, (name, key) in enumerate((n, k) for n in names for k in keys)
    )
    filters = "".join(
        f'<option value="{cell(cat)}">{cell(cat)}</option>' for cat in categories
    )
    write_json(output / "summary.json", summary)
    write_text(output / "samples.csv", csv_file.getvalue())
    write_text(
        output / "index.html",
        _page(
            dataset["type"],
            len(sample_list),
            len(paired),
            len(scored),
            names,
            keys,
            "".join(overview),
            options,
            filters,
            "".join(rows),
        ),
    )
    return summary


def _page(
    dataset, sample_count, paired_count, scored_count, names, keys, overview, options, filters, rows
):
    heading = html.escape(dataset)
    columns = "".join(f"<th>{html.escape(name)}</th>" for name in names)
    summaries = "".join(f"<th>{html.escape(key)}</th>" for key in keys)
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>{heading} · EditBench</title><style>
body {{ font: 15px/1.5 system-ui,sans-serif; max-width: 1500px; margin: 2rem auto; padding: 0 1rem; }}
.scroll {{ overflow: auto; }} table {{ width: 100%; border-collapse: collapse; }}
td,th {{ border: 1px solid #ccd2d8; padding: .55rem; text-align: left; vertical-align: top; }}
th {{ background: #eef2f5; }} img {{ display: block; width: min(100%, 280px); height: auto; }}
dt {{ float: left; clear: left; margin-right: .5em; }} dd {{ margin-left: 0; }}
label {{ display: inline-block; margin: .5em .75em .5em 0; }} p {{ overflow-wrap: anywhere; }}
</style></head><body>
<h1>{heading}</h1><p>{sample_count} samples · {paired_count} common successful edits · {scored_count} common scored edits</p>
<p><a href="samples.csv">Per-sample CSV</a> · <a href="summary.json">Run metadata and summary</a></p>
<details><summary>Summary by method, coverage, and category</summary><div class="scroll">
<table><thead><tr><th>Method</th><th>Group</th><th>Expected</th><th>Status</th>{summaries}</tr></thead>
<tbody>{overview}</tbody></table></div></details>
<label>Category <select id="category"><option value="">All</option>{filters}</select></label>
<label>Sort by <select id="metric"><option value="">Sample ID</option>{options}</select></label>
<label><input type="checkbox" id="descending"> Descending</label>
<div class="scroll"><table><thead><tr><th>Source and prompts</th>{columns}</tr></thead>
<tbody id="samples">{rows}</tbody></table></div>
<script>
const category = document.getElementById('category');
const metric = document.getElementById('metric');
const descending = document.getElementById('descending');
const body = document.getElementById('samples');
const rows = Array.from(body.rows, (row, index) => ({{ row, index, values: JSON.parse(row.dataset.values) }}));
const number = value => value === 'inf' ? Infinity : value === '-inf' ? -Infinity : value;
function update() {{
  const key = metric.value;
  const ordered = rows.slice();
  if (key !== '') {{
    ordered.sort((a, b) => {{
      const x = number(a.values[key]), y = number(b.values[key]);
      if (x === y) return a.index - b.index;
      if (x == null) return 1;
      if (y == null) return -1;
      return (x < y ? -1 : 1) * (descending.checked ? -1 : 1);
    }});
  }}
  for (const entry of ordered) {{
    entry.row.hidden = category.value !== '' && entry.row.dataset.category !== category.value;
    body.appendChild(entry.row);
  }}
}}
for (const control of [category, metric, descending]) control.addEventListener('change', update);
</script></body></html>
"""
