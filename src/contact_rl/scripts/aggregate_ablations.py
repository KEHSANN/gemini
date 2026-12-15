#!/usr/bin/env python3
"""Phase 4 Multi-Seed Ablation & Baseline Aggregator (``mean ± std`` CSV/MD/LaTeX).

Aggregates ``diagnostic_report.csv`` (or ``heterogeneous_report.csv``) files
across multiple random seeds (e.g., seeds 42, 43, 44) for each compared method:
  * Ours (Full Journal Model)
  * Baseline 1: Paper Rewards + Our Curriculum & Asymmetric Critic
  * Baseline 2: Ours w/o Sink Forgiveness (d_sink=0, calf2 penalized)
  * Baseline 3: Ours w/o Online Estimator

Outputs:
  * ``ablation_summary.csv``  : flat numerical mean & std table
  * ``ablation_summary.md``   : Markdown table formatted as ``mean ± std``
  * ``ablation_table.tex``    : publication-ready LaTeX ``booktabs`` table

Usage:
  uv run --no-sync contact-aggregate-ablations \
    --method "Ours (Full)=diag_ours_s42/diagnostic_report.csv,diag_ours_s43/diagnostic_report.csv,diag_ours_s44/diagnostic_report.csv" \
    --method "Paper Rewards + Ours Curr/Critic=diag_paper_s42/diagnostic_report.csv,diag_paper_s43/diagnostic_report.csv,diag_paper_s44/diagnostic_report.csv" \
    --method "Ours w/o Sink Forgive=diag_nosink_s42/diagnostic_report.csv,diag_nosink_s43/diagnostic_report.csv,diag_nosink_s44/diagnostic_report.csv" \
    --out-dir ablation_tables_out
"""

from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path
from typing import Any

METRIC_SPECS: tuple[tuple[str, str, int], ...] = (
  ("promote_rate_pct", "Promote (%)", 2),
  ("survival_rate_pct", "Survive (%)", 2),
  ("tracking_error_cm", "TrackErr (cm)", 2),
  ("contact_location_error_cm", "LocErr (cm)", 2),
  ("hamming_error", "Hamming", 3),
  ("cot", "CoT", 3),
  ("peak_torque_nm", "Peak Torque (Nm)", 2),
  ("landing_impact_force_n", "Impact Force (N)", 1),
  ("lateral_drift_cm", "Lat. Drift (cm)", 2),
  ("foot_pulling_force_osc_n", "Force Osc. (N)", 2),
  ("stance_chatter_hz", "Chatter (Hz)", 3),
  ("illegal_contact_pct", "Illegal (%)", 2),
  ("est_slope_rmse_deg", "Slope RMSE (deg)", 2),
  ("est_per_foot_tc_rmse_ms", "Per-Foot tc RMSE (ms)", 2),
)


def _mean_std(vals: list[float]) -> tuple[float, float]:
  clean = [v for v in vals if math.isfinite(v)]
  if not clean:
    return float("nan"), float("nan")
  m = sum(clean) / len(clean)
  if len(clean) < 2:
    return m, 0.0
  var = sum((x - m) ** 2 for x in clean) / (len(clean) - 1)
  return m, math.sqrt(var)


def load_csv_seed_means(
  csv_path: Path,
  condition_filter: str | None = None,
  gait_filter: str | None = None,
) -> dict[str, float]:
  """Load one seed's diagnostic CSV and return mean across matching rows."""
  rows: list[dict[str, str]] = []
  with open(csv_path, newline="", encoding="utf-8") as f:
    for row in csv.DictReader(f):
      if condition_filter and condition_filter not in row.get("condition_key", ""):
        continue
      if gait_filter and row.get("gait", "") != gait_filter:
        continue
      rows.append(row)
  out: dict[str, float] = {}
  for key, _, _ in METRIC_SPECS:
    vals = []
    for r in rows:
      raw = r.get(key)
      if raw is not None and raw != "":
        try:
          vals.append(float(raw))
        except ValueError:
          pass
    if vals:
      out[key] = sum(vals) / len(vals)
  return out


def aggregate_methods(
  method_csvs: list[tuple[str, list[Path]]],
  condition_filter: str | None = None,
  gait_filter: str | None = None,
) -> list[dict[str, Any]]:
  """Compute ``mean`` and ``std`` across seeds for each method."""
  summary: list[dict[str, Any]] = []
  for name, paths in method_csvs:
    seed_dicts = [
      load_csv_seed_means(p, condition_filter=condition_filter, gait_filter=gait_filter)
      for p in paths
    ]
    row: dict[str, Any] = {"method": name, "num_seeds": len(paths)}
    for key, _, dec in METRIC_SPECS:
      vals = [sd[key] for sd in seed_dicts if key in sd]
      m, s = _mean_std(vals)
      row[f"{key}_mean"] = round(m, dec) if math.isfinite(m) else float("nan")
      row[f"{key}_std"] = round(s, dec) if math.isfinite(s) else float("nan")
      row[f"{key}_fmt"] = (
        f"{m:.{dec}f} ± {s:.{dec}f}" if math.isfinite(m) else "—"
      )
      row[f"{key}_tex"] = (
        f"${m:.{dec}f} \\pm {s:.{dec}f}$" if math.isfinite(m) else "--"
      )
    summary.append(row)
  return summary


def format_markdown_table(summary: list[dict[str, Any]]) -> str:
  active_specs = [
    spec for spec in METRIC_SPECS
    if any(math.isfinite(r[f"{spec[0]}_mean"]) for r in summary)
  ]
  headers = ["Method", "Seeds"] + [lbl for _, lbl, _ in active_specs]
  lines = [
    "| " + " | ".join(headers) + " |",
    "| " + " | ".join(["---"] * len(headers)) + " |",
  ]
  for r in summary:
    vals = [str(r["method"]), str(r["num_seeds"])] + [
      str(r[f"{k}_fmt"]) for k, _, _ in active_specs
    ]
    lines.append("| " + " | ".join(vals) + " |")
  return "\n".join(lines) + "\n"


def format_latex_table(
  summary: list[dict[str, Any]],
  caption: str = "Controlled Ablation & Baseline Comparison (mean $\\pm$ std across 3 random seeds).",
  label: str = "tab:ablations",
) -> str:
  active_specs = [
    spec for spec in METRIC_SPECS
    if any(math.isfinite(r[f"{spec[0]}_mean"]) for r in summary)
  ]
  cols = "l" + "c" * len(active_specs)
  escaped_headers = ["\\textbf{Method}"]
  for _, lbl, _ in active_specs:
    safe_lbl = lbl.replace("%", "\\%")
    escaped_headers.append(f"\\textbf{{{safe_lbl}}}")
  hdr = " & ".join(escaped_headers)
  body_lines = []
  for r in summary:
    m_name = str(r["method"]).replace("_", "\\_").replace("&", "\\&")
    vals = [m_name] + [str(r[f"{k}_tex"]) for k, _, _ in active_specs]
    body_lines.append("    " + " & ".join(vals) + " \\\\")
  return (
    "\\begin{table*}[t]\n"
    "  \\centering\n"
    f"  \\caption{{{caption}}}\n"
    f"  \\label{{{label}}}\n"
    "  \\resizebox{\\textwidth}{!}{%\n"
    f"  \\begin{{tabular}}{{{cols}}}\n"
    "    \\toprule\n"
    f"    {hdr} \\\\\n"
    "    \\midrule\n"
    + "\n".join(body_lines)
    + "\n"
    "    \\bottomrule\n"
    "  \\end{tabular}%\n"
    "  }\n"
    "\\end{table*}\n"
  )


def build_arg_parser() -> argparse.ArgumentParser:
  p = argparse.ArgumentParser(
    description="Aggregate multi-seed diagnostic CSVs into mean +- std CSV, Markdown, and LaTeX tables."
  )
  p.add_argument(
    "--method",
    action="append",
    required=True,
    help="Method specification: 'Label=seed1.csv,seed2.csv,seed3.csv' (repeat per method).",
  )
  p.add_argument("--condition-filter", default=None, help="Optional substring filter on condition_key (e.g. '20_down_soft').")
  p.add_argument("--gait-filter", default=None, help="Optional exact gait filter (e.g. 'jump').")
  p.add_argument("--out-dir", default="ablation_tables_out")
  return p


def main(argv: list[str] | None = None) -> None:
  args = build_arg_parser().parse_args(argv)
  method_csvs: list[tuple[str, list[Path]]] = []
  for spec in args.method:
    if "=" not in spec:
      raise SystemExit(f"Invalid --method '{spec}'; expected 'Label=path1.csv,path2.csv'.")
    label, csv_list = spec.split("=", 1)
    paths = [Path(p.strip()) for p in csv_list.split(",") if p.strip()]
    method_csvs.append((label.strip(), paths))

  summary = aggregate_methods(
    method_csvs,
    condition_filter=args.condition_filter,
    gait_filter=args.gait_filter,
  )
  out_dir = Path(args.out_dir)
  out_dir.mkdir(parents=True, exist_ok=True)

  csv_path = out_dir / "ablation_summary.csv"
  csv_fields = ["method", "num_seeds"] + [
    f"{k}_{sfx}" for k, _, _ in METRIC_SPECS for sfx in ("mean", "std")
  ]
  with open(csv_path, "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=csv_fields, extrasaction="ignore")
    w.writeheader()
    w.writerows(summary)

  md_str = format_markdown_table(summary)
  md_path = out_dir / "ablation_summary.md"
  md_path.write_text(md_str, encoding="utf-8")

  tex_str = format_latex_table(summary)
  tex_path = out_dir / "ablation_table.tex"
  tex_path.write_text(tex_str, encoding="utf-8")

  print(md_str)
  print(f"[DONE] Wrote CSV   : {csv_path.resolve()}")
  print(f"[DONE] Wrote MD    : {md_path.resolve()}")
  print(f"[DONE] Wrote LaTeX : {tex_path.resolve()}")


if __name__ == "__main__":
  main()
