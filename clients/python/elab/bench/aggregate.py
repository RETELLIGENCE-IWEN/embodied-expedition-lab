"""Turning per-episode results into a benchmark summary, and comparing runs."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Iterable

import numpy as np

OUTCOMES = ("success", "failure", "timeout")


def wilson_interval(successes: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% confidence interval of a success rate (Wilson score), sound for small n and 0 or 1."""
    if n == 0:
        return (0.0, 1.0)
    p = successes / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


def stats(values: Iterable[Any]) -> dict:
    """mean, median, std (sample), min, max and n of the numbers among `values` (None skipped)."""
    xs = np.array([float(v) for v in values if isinstance(v, (int, float, bool)) and v is not None
                   and math.isfinite(float(v))], dtype=float)
    if xs.size == 0:
        return {"n": 0, "mean": None, "median": None, "std": None, "min": None, "max": None}
    return {"n": int(xs.size), "mean": float(xs.mean()), "median": float(np.median(xs)),
            "std": float(xs.std(ddof=1)) if xs.size > 1 else 0.0, "min": float(xs.min()), "max": float(xs.max())}


def summarize(episodes: list[dict], primary: str = "success_rate", secondary: Iterable[str] = (),
              expected: int | None = None) -> dict:
    """Aggregates episode records (lines of episodes.jsonl).

    success_rate with its 95% interval; counts per outcome and per failure reason; per metric,
    stats over all episodes ("all") and over successful ones ("success"); a row per scenario.
    primary / secondary name a score: "success_rate", or "metric" (mean over all episodes) or
    "metric:median|mean|std|min|max"."""
    n = len(episodes)
    wins = sum(1 for e in episodes if e["outcome"] == "success")
    outcomes = {o: sum(1 for e in episodes if e["outcome"] == o) for o in OUTCOMES}
    reasons: dict[str, int] = {}
    for e in episodes:
        if e["outcome"] != "success":
            reasons[e["reason"]] = reasons.get(e["reason"], 0) + 1

    names: list[str] = []
    for e in episodes:
        for k in e.get("metrics", {}):
            if k not in names:
                names.append(k)
    successes = [e for e in episodes if e["outcome"] == "success"]
    metrics = {k: {"all": stats(e["metrics"].get(k) for e in episodes),
                   "success": stats(e["metrics"].get(k) for e in successes)} for k in names}

    per_scenario: dict[str, dict] = {}
    for e in episodes:
        row = per_scenario.setdefault(e["scenario_id"], {"trials": 0, "successes": 0, "results": [], "metrics": {},
                                                         "recordings": []})
        row["trials"] += 1
        row["successes"] += e["outcome"] == "success"
        row["results"].append(e["reason"] if e["outcome"] != "success" else "success")
        if e.get("recording"):
            row["recordings"].append(e["recording"])
        for k, v in e.get("metrics", {}).items():
            row["metrics"].setdefault(k, []).append(v)
    for row in per_scenario.values():
        row["metrics"] = {k: stats(v)["mean"] for k, v in row["metrics"].items()}

    summary = {
        "episodes": n,
        "complete": expected is None or n >= expected,
        "expected_episodes": expected,
        "success_rate": wins / n if n else None,
        "success_rate_ci95": list(wilson_interval(wins, n)),
        "outcomes": outcomes,
        "failure_reasons": dict(sorted(reasons.items(), key=lambda kv: -kv[1])),
        "metrics": metrics,
        "sim_time_s": sum(float(e.get("sim_time", 0.0)) for e in episodes),
        "wall_time_s": sum(float(e.get("wall_time", 0.0)) for e in episodes),
        "per_scenario": per_scenario,
    }
    summary["scores"] = {s: score(summary, s) for s in [primary, *secondary]}
    summary["primary"] = primary
    return summary


def score(summary: dict, spec: str) -> float | None:
    if spec == "success_rate":
        return summary["success_rate"]
    name, _, stat = spec.partition(":")
    m = summary["metrics"].get(name)
    if m is None:
        return None
    return m["all"].get(stat or "mean")


# --- reports ---------------------------------------------------------------------------------

def _fmt(v: Any, digits: int = 3) -> str:
    if v is None:
        return "-"
    if isinstance(v, float):
        return f"{v:.{digits}g}" if abs(v) < 1e4 else f"{v:.0f}"
    return str(v)


def markdown(manifest: dict, summary: dict) -> str:
    b, p, lab = manifest["benchmark"], manifest["policy"], manifest.get("lab", {})
    lo, hi = summary["success_rate_ci95"]
    lines = [f"# {b['id']} - {p['name']}", ""]
    if not summary["complete"]:
        lines += [f"**Incomplete:** {summary['episodes']} of {summary['expected_episodes']} episodes.", ""]
    lines += [f"- Level {b['level']}, {b['scenario_count']} scenarios x {b['trials']} trial(s), "
              f"scenario set {b['scenario_hash']}",
              f"- Task {manifest['task']['name']} v{manifest['task']['version']}",
              f"- Lab {lab.get('lab_version')} (commit {str(manifest.get('client', {}).get('git_commit'))[:10]}), "
              f"MuJoCo {lab.get('mujoco_version')}, model {lab.get('model_hash')}",
              f"- Started {manifest.get('started_at')}, status {manifest.get('status')}, "
              f"wall time {summary['wall_time_s']:.1f} s for {summary['sim_time_s']:.1f} s simulated",
              "", "## Scores", "", "| score | value |", "|---|---|"]
    for name, value in summary["scores"].items():
        extra = f" (95% CI {lo:.2f}-{hi:.2f})" if name == "success_rate" else ""
        lines.append(f"| {name}{' (primary)' if name == summary['primary'] else ''} | {_fmt(value)}{extra} |")
    lines += ["", "## Outcomes", "", "| outcome | episodes |", "|---|---|"]
    for o, c in summary["outcomes"].items():
        lines.append(f"| {o} | {c} |")
    for r, c in summary["failure_reasons"].items():
        lines.append(f"| - {r} | {c} |")
    lines += ["", "## Metrics", "", "Mean ± std, median, min-max over all episodes; mean over successful ones.", "",
              "| metric | all: mean ± std | median | min-max | n | successes: mean |", "|---|---|---|---|---|---|"]
    for k, m in summary["metrics"].items():
        a, s = m["all"], m["success"]
        lines.append(f"| {k} | {_fmt(a['mean'])} ± {_fmt(a['std'])} | {_fmt(a['median'])} | "
                     f"{_fmt(a['min'])}-{_fmt(a['max'])} | {a['n']} | {_fmt(s['mean'])} |")
    cols = [s.partition(":")[0] for s in summary["scores"] if s != "success_rate"]
    cols = [c for c in dict.fromkeys(["duration_s", *cols])]
    lines += ["", "## Per scenario", "", "Recordings are under the world's Saved/ELabRecordings; "
              "`python -m elab.bench replay <run> <scenario>` plays one in the level.", "",
              "| scenario | result | " + " | ".join(cols) + " | recording |", "|---|---|" + "---|" * (len(cols) + 1)]
    for sid, row in summary["per_scenario"].items():
        res = ", ".join(row["results"])
        recs = ", ".join(f"`{r}`" for r in row.get("recordings", [])) or "-"
        lines.append(f"| {sid} | {res} | " + " | ".join(_fmt(row["metrics"].get(c)) for c in cols) + f" | {recs} |")
    return "\n".join(lines) + "\n"


# --- reading runs and comparing them ------------------------------------------------------------

def load_run(folder: str | Path) -> tuple[dict, list[dict]]:
    folder = Path(folder)
    manifest = json.loads((folder / "run.json").read_text(encoding="utf-8"))
    episodes = []
    path = folder / "episodes.jsonl"
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                episodes.append(json.loads(line))
    return manifest, episodes


def summarize_run(folder: str | Path, write: bool = True) -> dict:
    """Recomputes summary.json / summary.md of a run folder from its episodes."""
    folder = Path(folder)
    manifest, episodes = load_run(folder)
    b = manifest["benchmark"]
    expected = b["scenario_count"] * b["trials"]
    summary = summarize(episodes, b["primary"], b["secondary"], expected=expected)
    if write:
        (folder / "summary.json").write_text(json.dumps(summary, indent=1) + "\n", encoding="utf-8")
        (folder / "summary.md").write_text(markdown(manifest, summary), encoding="utf-8")
    return summary


def compare(folders: Iterable[str | Path], force: bool = False) -> str:
    """A table of several runs of the same benchmark. Refuses runs of different benchmarks,
    versions or scenario sets (force=True to compare anyway); warns about different scenes,
    lab commits or incomplete runs."""
    runs = []
    for f in folders:
        manifest, _ = load_run(f)
        runs.append((Path(f), manifest, summarize_run(f, write=False)))
    if not runs:
        return "no runs"
    ref = runs[0][1]["benchmark"]
    problems, warnings = [], []
    for f, m, s in runs:
        b = m["benchmark"]
        if (b["name"], b["version"], b["scenario_hash"]) != (ref["name"], ref["version"], ref["scenario_hash"]):
            problems.append(f"{f.name}: {b['id']} scenario set {b['scenario_hash']} differs from "
                            f"{ref['id']} {ref['scenario_hash']}")
        if m.get("lab", {}).get("model_hash") != runs[0][1].get("lab", {}).get("model_hash"):
            warnings.append(f"{f.name}: different scene (model hash {m.get('lab', {}).get('model_hash')})")
        if m.get("client", {}).get("git_commit") != runs[0][1].get("client", {}).get("git_commit"):
            warnings.append(f"{f.name}: different lab commit")
        if not s["complete"]:
            warnings.append(f"{f.name}: incomplete ({s['episodes']} of {s['expected_episodes']} episodes)")
    if problems and not force:
        raise ValueError("runs are not comparable:\n  " + "\n  ".join(problems))
    score_names = list(runs[0][2]["scores"])
    head = ["run", "policy", "episodes", *score_names, "success 95% CI", "failures"]
    rows = []
    for f, m, s in runs:
        lo, hi = s["success_rate_ci95"]
        fails = ", ".join(f"{k} {v}" for k, v in s["failure_reasons"].items()) or "-"
        rows.append([f.name, m["policy"]["name"], str(s["episodes"]), *(_fmt(s["scores"].get(k)) for k in score_names),
                     f"{lo:.2f}-{hi:.2f}", fails])
    out = [f"{ref['id']} (scenario set {ref['scenario_hash']})", "",
           "| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    out += ["| " + " | ".join(r) + " |" for r in rows]
    if problems:
        out += ["", "NOT COMPARABLE (forced):", *("  " + p for p in problems)]
    if warnings:
        out += ["", "Warnings:", *("  " + w for w in warnings)]
    return "\n".join(out) + "\n"
