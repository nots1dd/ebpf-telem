"""Time-series plotter for daemon telemetry (docs/METHODOLOGY.md).

Reads a daemon telemetry JSONL plus the controller action log for the same
arm and renders one aligned timeline:

    LLC miss % / runq / CPU busy   (hardware signals)
    state                          (classifier output)
    controller actions             (state_change / contain_refresh markers)

Usage:
    python3 -m benchmarks.plot_timeseries --telemetry T.jsonl \
        [--actions A.jsonl] [--out plot.png]
"""

from __future__ import annotations

import argparse
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

STATE_NAMES = {0: "HEALTHY", 1: "CPU_CONTENTION", 2: "VRAM_PRESSURE",
               3: "GPU_COMPUTE_CONTENDED", 4: "THERMAL_THROTTLED"}


def load_telemetry(path):
    rows = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    rows.sort(key=lambda r: r.get("ts_ms") or 0)
    return rows


def load_actions(path):
    if not path:
        return []
    out = []
    try:
        with open(path, encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    out.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
    except FileNotFoundError:
        pass
    return out


def plot(telemetry, actions, out_path):
    if not telemetry:
        raise SystemExit("no telemetry rows to plot")
    t0 = telemetry[0]["ts_ms"]
    t = [(r["ts_ms"] - t0) / 1000.0 for r in telemetry]

    def series(getter):
        xs, ys = [], []
        for ti, r in zip(t, telemetry):
            v = getter(r)
            if v is not None:
                xs.append(ti)
                ys.append(v)
        return xs, ys

    fig, axes = plt.subplots(4, 1, figsize=(11, 9), sharex=True,
                             gridspec_kw={"height_ratios": [2, 2, 1, 1]})

    xs, ys = series(lambda r: (r.get("cpu") or {}).get("llc_miss_pct"))
    axes[0].plot(xs, ys, color="tab:red", lw=1, label="LLC miss %")
    xs, ys = series(lambda r: (r.get("cpu") or {}).get("busy_pct"))
    axes[0].plot(xs, ys, color="tab:orange", lw=1, alpha=0.7,
                 label="CPU busy %")
    axes[0].set_ylabel("%")
    axes[0].legend(loc="upper right", fontsize=8)
    axes[0].grid(alpha=0.3)

    xs, ys = series(lambda r: (r.get("cpu") or {}).get("runq"))
    axes[1].plot(xs, ys, color="tab:blue", lw=1)
    axes[1].set_ylabel("runqueue")
    axes[1].grid(alpha=0.3)

    xs, ys = series(lambda r: r.get("state"))
    axes[2].step(xs, ys, where="post", color="tab:green", lw=1.5)
    axes[2].set_yticks(sorted(STATE_NAMES))
    axes[2].set_yticklabels([STATE_NAMES[i] for i in sorted(STATE_NAMES)],
                            fontsize=7)
    axes[2].set_ylabel("state")
    axes[2].grid(alpha=0.3)

    axes[3].set_ylabel("actions")
    axes[3].set_yticks([])
    axes[3].set_xlabel("seconds since first telemetry row")
    for a in actions:
        ts = a.get("ts_ms")
        if ts is None:
            continue
        x = (ts - t0) / 1000.0
        for ax in axes:
            ax.axvline(x, color="tab:purple", alpha=0.4, lw=0.8)
        label = a.get("event", "?")
        if a.get("actions"):
            label += ":" + ",".join(a["actions"])
        axes[3].annotate(label, (x, 0.1), rotation=90, fontsize=6,
                         va="bottom")
    axes[3].set_xlim(t[0], t[-1])

    fig.suptitle("contention -> detection -> mitigation -> recovery")
    fig.tight_layout()
    fig.savefig(out_path, dpi=130)
    print(f"wrote {out_path}")


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python3 -m benchmarks.plot_timeseries")
    ap.add_argument("--telemetry", required=True, help="daemon telemetry JSONL")
    ap.add_argument("--actions", default=None, help="controller action JSONL")
    ap.add_argument("--out", default=None,
                    help="output PNG (default: <telemetry>.png)")
    args = ap.parse_args(argv)
    out = args.out or args.telemetry.rsplit(".", 1)[0] + ".png"
    plot(load_telemetry(args.telemetry), load_actions(args.actions), out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
