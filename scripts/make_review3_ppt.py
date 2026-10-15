#!/usr/bin/env python3
"""Generate the Review-3 presentation (editable .pptx).

Usage:
    triton-env/bin/python scripts/make_review3_ppt.py [output.pptx]

Default output: Review3_LLM_Inference_Optimization_eBPF_GPU_Telemetry.pptx
in the repo root. Matches the Review-2 slide format (same title page with
"Review-3", contents page, blue title-bar content slides, page numbers).
All numbers come from the measured results in docs/RESULTS.md
(results/final_all.log).
"""

import sys

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN
from pptx.util import Emu, Inches, Pt

BLUE = RGBColor(0x1F, 0x4E, 0x79)
DARK = RGBColor(0x17, 0x17, 0x17)
GRAY = RGBColor(0x59, 0x59, 0x59)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)

prs = Presentation()
prs.slide_width = Inches(13.333)   # 16:9
prs.slide_height = Inches(7.5)
BLANK = prs.slide_layouts[6]
PAGE = [0]  # mutable slide counter


def _footer(slide):
    PAGE[0] += 1
    box = slide.shapes.add_textbox(Inches(12.4), Inches(7.0), Inches(0.8), Inches(0.4))
    p = box.text_frame.paragraphs[0]
    r = p.add_run()
    r.text = str(PAGE[0])
    r.font.size = Pt(12)
    r.font.color.rgb = GRAY


def content_slide(title, bullets, note=None, font_size=None):
    """Blue title bar + bulleted body. bullets: list of (level, text) or
    (level, text, bold) tuples. note: optional small italic footer line."""
    slide = prs.slides.add_slide(BLANK)
    bar = slide.shapes.add_shape(1, 0, 0, prs.slide_width, Inches(0.9))
    bar.fill.solid()
    bar.fill.fore_color.rgb = BLUE
    bar.line.fill.background()
    tf = bar.text_frame
    tf.margin_top = Inches(0.18)
    p = tf.paragraphs[0]
    r = p.add_run()
    r.text = title
    r.font.size = Pt(28)
    r.font.bold = True
    r.font.color.rgb = WHITE

    body = slide.shapes.add_textbox(Inches(0.5), Inches(1.15), Inches(12.4),
                                    Inches(5.9))
    tf = body.text_frame
    tf.word_wrap = True
    first = True
    for item in bullets:
        level, text = item[0], item[1]
        bold = item[2] if len(item) > 2 else False
        p = tf.paragraphs[0] if first else tf.add_paragraph()
        first = False
        p.level = level
        marker = "" if level > 0 else ""
        r = p.add_run()
        r.text = marker + text
        r.font.size = font_size or Pt(18 if level == 0 else 16)
        r.font.bold = bold
        r.font.color.rgb = DARK
        p.space_after = Pt(8)
    if note:
        nb = slide.shapes.add_textbox(Inches(0.5), Inches(6.9), Inches(12.4),
                                      Inches(0.5))
        p = nb.text_frame.paragraphs[0]
        r = p.add_run()
        r.text = note
        r.font.size = Pt(12)
        r.font.italic = True
        r.font.color.rgb = GRAY
    _footer(slide)
    return slide


def table_slide(title, headers, rows, note=None, col_widths=None):
    slide = prs.slides.add_slide(BLANK)
    bar = slide.shapes.add_shape(1, 0, 0, prs.slide_width, Inches(0.9))
    bar.fill.solid()
    bar.fill.fore_color.rgb = BLUE
    bar.line.fill.background()
    p = bar.text_frame.paragraphs[0]
    r = p.add_run()
    r.text = title
    r.font.size = Pt(28)
    r.font.bold = True
    r.font.color.rgb = WHITE

    n_rows, n_cols = len(rows) + 1, len(headers)
    tbl_shape = slide.shapes.add_table(n_rows, n_cols, Inches(0.4),
                                       Inches(1.2), Inches(12.5),
                                       Inches(0.5) * n_rows)
    tbl = tbl_shape.table
    if col_widths:
        for i, w in enumerate(col_widths):
            tbl.columns[i].width = Inches(w)
    for j, h in enumerate(headers):
        cell = tbl.cell(0, j)
        cell.text = h
        for p in cell.text_frame.paragraphs:
            for r in p.runs:
                r.font.bold = True
                r.font.size = Pt(14)
    for i, row in enumerate(rows, start=1):
        for j, val in enumerate(row):
            cell = tbl.cell(i, j)
            cell.text = str(val)
            for p in cell.text_frame.paragraphs:
                for r in p.runs:
                    r.font.size = Pt(13)
    if note:
        nb = slide.shapes.add_textbox(Inches(0.5), Inches(6.6), Inches(12.4),
                                      Inches(0.8))
        p = nb.text_frame.paragraphs[0]
        r = p.add_run()
        r.text = note
        r.font.size = Pt(12)
        r.font.italic = True
        r.font.color.rgb = GRAY
    _footer(slide)
    return slide


# ---------------------------------------------------------------- title page
slide = prs.slides.add_slide(BLANK)
box = slide.shapes.add_textbox(Inches(0.8), Inches(1.0), Inches(11.7),
                               Inches(5.5))
tf = box.text_frame
tf.word_wrap = True
lines = [
    ("LLM INFERENCE OPTIMIZATION THROUGH eBPF AND GPU TELEMETRY", 26, True,
     PP_ALIGN.CENTER, 24),
    ("B.Tech Project Review-3", 22, False, PP_ALIGN.CENTER, 28),
    ("Presented by", 18, False, PP_ALIGN.CENTER, 16),
    ("SIDDHARTH KARANAM (23BCE1368)", 18, True, PP_ALIGN.LEFT, 6),
    ("B.Tech Computer Science and Engineering", 15, False, PP_ALIGN.LEFT, 14),
    ("ANANTA KRISHNAN B (23BCE1397)", 18, True, PP_ALIGN.LEFT, 6),
    ("B.Tech Computer Science and Engineering", 15, False, PP_ALIGN.LEFT, 14),
    ("REUBEN PHILIP (23BCE1932)", 18, True, PP_ALIGN.LEFT, 6),
    ("B.Tech Computer Science and Engineering", 15, False, PP_ALIGN.LEFT, 22),
    ("Under the Guidance of", 16, False, PP_ALIGN.CENTER, 8),
    ("SIVAGAMI M", 18, True, PP_ALIGN.CENTER, 4),
    ("Professor", 15, False, PP_ALIGN.CENTER, 2),
    ("School of Computer Science and Engineering", 15, False, PP_ALIGN.CENTER,
     2),
    ("Vellore Institute of Technology, Chennai.", 15, False, PP_ALIGN.CENTER,
     2),
]
first = True
for text, size, bold, align, space_after in lines:
    p = tf.paragraphs[0] if first else tf.add_paragraph()
    first = False
    p.alignment = align
    r = p.add_run()
    r.text = text
    r.font.size = Pt(size)
    r.font.bold = bold
    r.font.color.rgb = DARK
    p.space_after = Pt(space_after)
_footer(slide)

# ---------------------------------------------------------------- contents
content_slide("CONTENTS", [
    (0, "RECAP: PROBLEM AND APPROACH"),
    (0, "SCOPE UPDATE SINCE REVIEW-2"),
    (0, "IMPLEMENTATION (WORKING MODULES)"),
    (0, "TECHNICAL ACCURACY (METHODS AND PARAMETERS)"),
    (0, "RESULTS OBTAINED SO FAR"),
    (0, "STATE DEEP-DIVES: CPU CONTENTION AND THERMAL (WHAT WORKS, WHAT DOES NOT, WHY)"),
    (0, "FUTURE SCOPE"),
    (0, "SYSTEM ARCHITECTURE"),
    (0, "TIMELINE / GANTT CHART"),
    (0, "REFERENCES"),
])

# ---------------------------------------------------------------- recap
content_slide("RECAP: PROBLEM AND APPROACH", [
    (0, "Problem: inference engines ship one static configuration, but "
        "production machines drift - CPU contention, VRAM pressure, GPU "
        "sharing, and thermal limits change during serving.", False),
    (0, "Solution: a telemetry-guided adaptive serving framework. A C daemon "
        "classifies live hardware state (eBPF/proc + NVML) into one of five "
        "states; a controller adapts the serving stack to match.", False),
    (0, "Key constraint honored: no CUPTI - GPU telemetry is NVML only.", False),
    (0, "Runtime: llama.cpp (llama-server), CUDA build, Qwen2.5-0.5B Q8_0. "
        "Chosen because vLLM cannot fit 4 GB VRAM and llama.cpp cold-starts "
        "in ~2 s.", False),
    (0, "Target device: NVIDIA GeForce GTX 1650 (4 GB), host i5-11300H "
        "(4C/8T), 16 GB RAM, Arch Linux - a deliberately constrained, "
        "consumer-grade edge setup.", False),
])

# ---------------------------------------------------------------- scope update
content_slide("SCOPE UPDATE SINCE REVIEW-2", [
    (0, "Review-2 plan: swap precompiled Triton kernel variants inside vLLM "
        "at Transformer-layer boundaries.", False),
    (0, "Measured finding: kernel/profile swapping has no lever on a "
        "GPU-bound constrained device - all profile deltas sat inside "
        "run-to-run variance, and each swap cost a 3-4 s restart dead "
        "window.", False),
    (0, "Current design keeps the telemetry spine (eBPF + NVML -> EMA -> "
        "hysteresis -> dwell -> priority state machine -> 1-byte shared "
        "state) and replaces the action side:", False),
    (1, "Zero-cost OS levers first: admission control at a proxy, CPU "
        "affinity pinning + hog containment.", False),
    (1, "Warm pool instead of restarts: pre-spawned llama-server profiles; "
        "switching is a proxy re-point measured at ~0.2 ms.", False),
    (1, "Availability as the headline win: the system serves when a static "
        "full-offload server cannot even start.", False),
])

# ---------------------------------------------------------------- impl modules
table_slide(
    "IMPLEMENTATION: WORKING MODULES",
    ["Module", "What it does", "Evidence"],
    [
        ["ebpf-telem-daemon (C)",
         "eBPF CO-RE probe (sched_switch ctx counts, per-thread runqueue "
         "latency), /proc runqueue+busy, perf LLC counters, NVML GPU sampling",
         "daemon/ebpf-telem-daemon; runs live"],
        ["Filter + state machine (C)",
         "EMA -> hysteresis -> dwell timers -> 5-state priority arbiter, "
         "1-byte POSIX shared-memory state",
         "36 C unit tests pass"],
        ["Controller (Python)",
         "Reads state byte, applies per-state action set: admission limit, "
         "proxy re-point, CPU governor; anti-churn; fail-soft",
         "78 Python tests pass"],
        ["Warm pool + proxy",
         "4 resident llama-server profiles (full / full_cpu_dim / reduced / "
         "lowpower), reverse proxy :8100 with admission gate",
         "switch cost ~0.2 ms"],
        ["CPU governor",
         "Pins server to least-loaded physical cores; contains same-UID CPU "
         "hogs to the remaining cores; restores on exit",
         "tested incl. shutdown restore"],
        ["Benchmark + demo suite",
         "6 paired static-vs-adaptive scenarios, noise injectors (cpu_hog, "
         "gpu_burn, co-tenant), scripts/demo.sh live tour",
         "results/*.json"],
    ],
    note="All modules are executable: scripts/setup.sh builds, scripts/demo.sh demonstrates, scripts/run_benchmarks.sh measures.",
    col_widths=[2.6, 6.4, 3.5])

# ---------------------------------------------------------------- impl evidence
content_slide("IMPLEMENTATION: EXECUTABLE EVIDENCE", [
    (0, "Build: scripts/setup.sh (eBPF probe via bpftool CO-RE, daemon, noise "
        "tools; checks llama-server + model).", False),
    (0, "Unit tests: make -C daemon test (36 C tests: EMA, hysteresis, dwell, "
        "state machine, pidfile); python3 -m unittest discover -s tests "
        "(78 tests, run with no GPU via stub servers + daemon --simulate).",
     False),
    (0, "Live demo: scripts/demo.sh - 4-minute guided run on the real GPU; "
        "static vs adaptive arms per noise phase; prints a scoreboard with a "
        "computed verdict.", False),
    (0, "Benchmarks: scripts/run_benchmarks.sh --all --quick|--full; paired "
        "interleaved arms, JSON + summary into results/.", False),
    (0, "Docs: docs/GUIDE.md (end-to-end), CONTROLLER.md, "
        "STATES_AND_PROFILES.md, INTERFACES.md, METHODOLOGY.md, RESULTS.md.",
     False),
])

# ---------------------------------------------------------------- tech accuracy 1
content_slide("TECHNICAL ACCURACY: TELEMETRY AND CONTROL", [
    (0, "Signal conditioning per metric: EMA (alpha=0.3) -> dual-threshold "
        "hysteresis (e.g. runq enter 12 / exit 8) -> dwell timers (3 cycles "
        "enter / 5 exit). Prevents flapping; zero false transitions measured "
        "at idle.", False),
    (0, "Priority state machine: THERMAL(4) > VRAM(2) > GPU_BUSY(3) > CPU(1) "
        "> HEALTHY(0); published as one atomic byte at "
        "/dev/shm/ebpf-telem-state.", False),
    (0, "Host signals: /proc runqueue + per-CPU busy (unprivileged), eBPF "
        "per-thread runqueue latency (wakeup->on-CPU) attributed to the pool "
        "PIDs, perf LLC miss rate (cap-gated, graceful null when absent).",
     False),
    (0, "GPU signals (NVML only, no CUPTI): temperature, SM/mem clocks, "
        "throttle-reason bitmask, utilization, per-process VRAM minus the "
        "pool's own members (PID exclusion file).", False),
    (0, "Daemon degrades gracefully without CAP_BPF/CAP_PERFMON: those "
        "metrics become null, decisions continue on the rest.", False),
])

# ---------------------------------------------------------------- tech accuracy 2
content_slide("TECHNICAL ACCURACY: MEASUREMENT METHODOLOGY", [
    (0, "Whole-run A/B comparison drifts several percent on a shared machine "
        "- enough to hide real effects.", False),
    (0, "Protocol: paired interleaved arms - STATIC and ADAPTIVE run "
        "back-to-back under identical noise, order alternated per rep "
        "(S,A,S,A,...), 6 reps per scenario.", False),
    (0, "Statistics: per-rep paired deltas, bootstrap 95% CI (10,000 "
        "resamples, fixed seed), Wilcoxon signed-rank p-value. A win is "
        "claimed only when the CI excludes zero.", False),
    (0, "Also tracked per rep: state transitions, dead-window ms (health "
        "probes), peak temperature; full telemetry JSONL kept for audit.",
     False),
])

# ---------------------------------------------------------------- results table
table_slide(
    "RESULTS: FINAL FULL RUN (6 reps, paired, GTX 1650)",
    ["Scenario", "Static", "Adaptive", "Paired delta (95% CI)", "p", "Verdict"],
    [
        ["baseline_overhead (tok/s)", "160.1", "160.0",
         "-0.12 [-1.18, +0.79]", "0.83", "overhead < 1%"],
        ["cpu_contention (tok/s)", "71.9", "71.7",
         "-0.13 [-1.93, +1.68]", "1.00", "parity"],
        ["vram_pressure (availability)", "0.00", "1.00",
         "+1.00 [1.00, 1.00]", "0.020", "ADAPTIVE WIN"],
        ["vram_pressure (tok/s)", "- (server dead)", "41.8", "-", "-",
         "serves via reduced profile"],
        ["gpu_contention (tok/s)", "34.9", "50.2",
         "+15.3 [+14.9, +15.7]", "0.036", "ADAPTIVE WIN (+44%)"],
        ["thermal (tok/s)", "40.9", "40.9", "+0.06 [+0.04, +0.07]", "0.036",
         "parity (no throttle reached)"],
        ["mixed (tok/s)", "36.2", "36.5", "+0.29 [-0.56, +1.36]", "1.00",
         "parity, 0 ms dead window"],
    ],
    note="Every adaptive arm: 0 ms dead window, no oscillation (<=2 transitions per rep).",
    col_widths=[3.0, 1.5, 1.5, 2.6, 0.9, 2.6])

# ---------------------------------------------------------------- results interp
content_slide("RESULTS: INTERPRETATION", [
    (0, "VRAM pressure is the headline: with a co-tenant holding 3.2 GB, the "
        "static full-offload server cannot start (availability 0.0 in 6/6 "
        "reps). The adaptive system detects the pressure via NVML and serves "
        "100% of requests at ~42 tok/s from the pre-warmed reduced profile.",
     True),
    (0, "GPU compute contention: admission control (1 in-flight request) "
        "under an SM-saturating burner raises useful throughput +44% "
        "(34.9 -> 50.2 tok/s, CI excludes 0).", True),
    (0, "Honest tradeoffs: P99 rises in that scenario (queueing), and CPU "
        "contention is parity - a fully GPU-offloaded model leaves nothing "
        "for CPU-side levers to recover. Both reported, not hidden.", False),
    (0, "Thermal path: verified deterministically (daemon --simulate, unit "
        "tests); the desktop GTX 1650 cooler peaks at 60-61 C, below its "
        "throttle point.", False),
])

# ---------------------------------------------------------------- demo
content_slide("RESULTS: LIVE DEMO SCOREBOARD (scripts/demo.sh)", [
    (0, "baseline (no noise): 118.6 tok/s through the adaptive stack "
        "(full speed)", False),
    (0, "CPU contention: static 41.5 tok/s vs adaptive 45.4 tok/s "
        "(state 1 detected; governor pinned the server and contained the "
        "hog)", False),
    (0, "VRAM pressure: static server failed to start (CUDA OOM, "
        "availability 0.00); adaptive served 30.9 tok/s via the pressure "
        "profile (state 2 detected, proxy re-pointed in ~0 ms)", False),
    (0, "Demo verdict: ADAPTIVE wins the contested phases - computed live "
        "from the measured numbers, not hardcoded.", True),
    (0, "The demo is config-driven: profiles, ports, and state mappings are "
        "read from config/ebpf-telem.toml at runtime; the VRAM grab is sized "
        "live from free memory.", False),
])

# ------------------------------------------------- CPU contention deep dive
content_slide("CPU CONTENTION: WHAT IT IS AND HOW WE RECOGNIZE IT", [
    (0, "What it is: host CPU saturation from co-runners (builds, browsers, "
        "batch jobs). It hurts llama.cpp's host-side work - prompt "
        "processing, sampling, kernel launches - even when generation is "
        "GPU-bound. Measured: 155 -> ~72 tok/s under an 8-thread "
        "cache-thrashing hog.", False),
    (0, "How we recognize it (any path is sufficient; all must clear to "
        "exit):", True),
    (1, "/proc/stat: runqueue >= 12 AND busy >= 90%, sustained 3 cycles "
        "(EMA alpha=0.3, hysteresis exit at runq < 8, 5-cycle dwell)", False),
    (1, "perf: LLC miss rate >= 35% (cap-gated; null when unprivileged)",
     False),
    (1, "eBPF (new): per-thread runqueue latency - wakeup-to-on-CPU delay of "
        "the server's own threads (sched_wakeup/sched_switch tracepoints, "
        "PIDs from the pool exclusion file). Enter >= 5 ms, exit < 2 ms.",
     False),
])

content_slide("CPU CONTENTION: OUR RESPONSE AND WHY IT SHOWS PARITY", [
    (0, "Response (state 1): pin the server to the 3 least-loaded physical "
        "cores (HT-aware), confine CPU hogs to the remaining core "
        "(sched_setaffinity - instant, unprivileged, restored on exit).",
     False),
    (0, "Why it does not beat static - the causal chain, start to finish:",
     True),
    (1, "1. The model is fully GPU-offloaded, so decode is GPU-bound; "
        "per-token CPU work is small.", False),
    (1, "2. The cache-mode hog's real weapon is LLC eviction + DRAM "
        "bandwidth, and the L3 cache is shared across ALL cores - affinity "
        "cannot partition it.", False),
    (1, "3. After containment the server already has enough CPU TIME; the "
        "residual slowdown is memory latency, which pinning cannot fix.",
     False),
    (1, "4. Proof: vs a pure spin hog (time theft only) pin+contain "
        "recovers ~119 -> ~126 tok/s; vs the cache hog it is parity "
        "(71.7 vs 72.0, p=1.0). The lever works exactly for the sub-case "
        "it can physically address.", False),
    (0, "Conclusion: detection was correct, the action was correct - the "
        "injury was simply of a kind affinity cannot repair.", False),
])

content_slide("THERMAL STATE: RECOGNITION, RESPONSE, AND THIS HARDWARE", [
    (0, "What it is: the GPU hits a thermal/power limit and the driver drops "
        "SM clocks - tokens slow down or the device shuts down.", False),
    (0, "Recognition (three redundant triggers, because driver reporting "
        "varies):", True),
    (1, "NVML throttle-reason bits (SW/HW thermal slowdown) set", False),
    (1, "or temperature >= 80 C", False),
    (1, "or SM clock < 60% of max while utilization > 50% (clock droop "
        "under load) - exit: clear 5 cycles and temp < 70 C", False),
    (0, "Response (state 4): re-point the proxy to the resident lowpower "
        "profile (4/24 GPU layers, 2 threads, small batches) to cut GPU "
        "power and let clocks recover; switch back when clear.", False),
    (0, "Why it shows no effect on this machine: the desktop GTX 1650 "
        "cooler peaks at 60-61 C under sustained 100% burn - far below the "
        "~83 C slowdown point, so the state never fires live. The path is "
        "verified deterministically (daemon --simulate, unit tests). Its "
        "value is on fanless/edge devices, and it is a safety action, not a "
        "speed win.", False),
])

content_slide("FUTURE SCOPE: MAKING THE ADAPTIVE SWITCH PAY OFF", [
    (0, "Split CPU contention by mechanism (detection already landed): "
        "per-thread runqueue latency (eBPF) vs per-PID LLC miss rate (perf) "
        "vs DRAM bandwidth (uncore counters).", False),
    (1, "high runq latency + normal LLC -> time starvation -> current "
        "governor is the right lever", False),
    (1, "normal latency + high LLC -> cache poisoning -> resctrl / Intel "
        "CAT: partition the L3 so the server keeps a protected share "
        "(Tiger Lake supports it; needs root) - this is the missing fix",
     False),
    (0, "Close the loop on outcomes: the proxy already sees every response's "
        "timings; trigger on 'server tok/s vs its own rolling baseline', "
        "not only on hardware thresholds.", False),
    (0, "Thermal: target fanless/laptop hardware (or cap power via "
        "nvidia-smi -pl) to exercise the path live; add predictive "
        "downshift from the temperature derivative.", False),
    (0, "VRAM: size the reduced profile dynamically from measured free VRAM "
        "instead of a fixed profile; extend to MoE/partial-offload models "
        "where CPU-side levers genuinely matter.", False),
])

# ------------------------------------------------------- architecture diagram
def make_arch_diagram(path):
    """Render the system architecture as a PNG (embedded in the deck)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

    fig, ax = plt.subplots(figsize=(12.2, 6.4), dpi=200)
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 64)
    ax.axis("off")

    def box(x, y, w, h, title, lines, fc="#eaf1f8", fontsize=10):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.6",
                                    fc=fc, ec="#1f4e79", lw=1.4))
        if title:
            ax.text(x + w / 2, y + h - 3.2, title, ha="center", va="center",
                    fontsize=fontsize + 1, fontweight="bold",
                    color="#1f4e79")
        if lines:
            ax.text(x + w / 2, y + (h - 4) / 2, "\n".join(lines),
                    ha="center", va="center", fontsize=fontsize - 1.6,
                    color="#171717")

    def arrow(x1, y1, x2, y2, label=None, dx=1.0):
        ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>",
                                     mutation_scale=16, lw=1.6,
                                     color="#1f4e79"))
        if label:
            ax.text((x1 + x2) / 2 + dx, (y1 + y2) / 2, label, fontsize=8.5,
                    color="#444444", style="italic", va="center")

    box(2, 50, 44, 13, "Linux kernel telemetry", [
        "eBPF sched probes (CO-RE): ctx-switch counts,",
        "per-thread runqueue latency (wakeup -> on-CPU)",
        "/proc/stat: runqueue length, per-CPU busy",
        "perf_event_open: LLC miss rate (cap-gated)"])
    box(54, 50, 44, 13, "GPU telemetry - NVML (no CUPTI)", [
        "temperature, SM / memory clocks",
        "throttle-reason bitmask (SW / HW thermal)",
        "SM and memory utilization",
        "per-process VRAM (pool's own PIDs excluded)"])

    box(20, 32, 60, 12, "ebpf-telem-daemon (C)", [
        "per metric: EMA (alpha=0.3) -> hysteresis -> dwell (3 enter / 5 exit)",
        "priority state machine: THERMAL > VRAM > GPU_BUSY > CPU > HEALTHY",
        "side channel: results/telemetry.jsonl, one row per 50 ms"],
        fc="#dbe9d8")

    box(30, 19.5, 40, 6.5, "/dev/shm/ebpf-telem-state",
        ["one atomic byte: state 0-4"], fc="#fdf2d0")

    box(8, 1, 84, 13, "controller (Python): state byte -> action set", [
        "admission proxy :8100 (concurrency gate; probes bypass)   +   "
        "CPU governor (pin server to least-loaded cores, contain hogs)",
        "warm pool: full :8110 | full_cpu_dim :8113 | reduced :8111 | "
        "lowpower :8112",
        "state switch = proxy re-point to a resident member (~0.2 ms)"],
        fc="#f8e3ea")

    arrow(24, 50, 40, 44.2)   # kernel -> daemon
    arrow(76, 50, 60, 44.2)   # gpu -> daemon
    arrow(50, 32, 50, 26.2)   # daemon -> shm
    arrow(50, 19.5, 50, 14.2, "poll every 100 ms")

    fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)


ARCH_IMG = "docs/architecture.png"
make_arch_diagram(ARCH_IMG)

slide = prs.slides.add_slide(BLANK)
bar = slide.shapes.add_shape(1, 0, 0, prs.slide_width, Inches(0.9))
bar.fill.solid()
bar.fill.fore_color.rgb = BLUE
bar.line.fill.background()
p = bar.text_frame.paragraphs[0]
r = p.add_run()
r.text = "SYSTEM ARCHITECTURE"
r.font.size = Pt(28)
r.font.bold = True
r.font.color.rgb = WHITE
slide.shapes.add_picture(ARCH_IMG, Inches(0.55), Inches(1.1),
                         width=Inches(12.2))
_footer(slide)

# ---------------------------------------------------------------- timeline
table_slide(
    "TIMELINE / GANTT (PROJECT WEEKS)",
    ["Work package", "Weeks", "Status"],
    [
        ["Literature, scope and protocol", "1-3", "Done (Review-1/2)"],
        ["Host/GPU telemetry probes (eBPF, NVML, runqueue latency)",
         "4-7", "Done"],
        ["Controller, shared state, warm-pool integration", "6-10", "Done"],
        ["Controlled stress, threshold tuning, ablation", "10-14",
         "Done (6 scenarios x 6 reps)"],
        ["Repeatability runs, analysis, documentation, review prep",
         "15-16", "Done (docs/ + this review)"],
    ],
    col_widths=[6.5, 2.0, 4.0])

# ---------------------------------------------------------------- references
REFS = [
    "[1] Tillet, P., Kung, H. T., & Cox, D. (2019). Triton: An intermediate "
    "language and compiler for tiled neural network computations. MAPL. "
    "https://doi.org/10.1145/3315508.3329973",
    "[2] Dao, T., Fu, D. Y., Ermon, S., Rudra, A., & Re, C. (2022). "
    "FlashAttention: Fast and memory-efficient exact attention with "
    "IO-awareness. NeurIPS 35. https://arxiv.org/abs/2205.14135",
    "[3] Chen, T., et al. (2018). TVM: An automated end-to-end optimizing "
    "compiler for deep learning. OSDI 2018, 578-594. "
    "https://www.usenix.org/conference/osdi18/presentation/chen",
    "[4] Lattner, C., et al. (2020). MLIR: A compiler infrastructure for the "
    "end of Moore's law. arXiv. https://arxiv.org/abs/2002.11054",
    "[5] Kwon, W., et al. (2023). Efficient memory management for large "
    "language model serving with PagedAttention. SOSP 2023. "
    "https://doi.org/10.1145/3600006.3613165",
    "[6] Yu, G.-I., Jeong, J. S., Kim, G.-W., Kim, S., & Chun, B.-G. (2022). "
    "Orca: A distributed serving system for Transformer-based generative "
    "models. OSDI 2022, 521-538. "
    "https://www.usenix.org/conference/osdi22/presentation/yu",
    "[7] Gujarati, A., et al. (2020). Serving DNNs like Clockwork: "
    "Performance predictability from the bottom up. OSDI 2020, 443-462. "
    "https://www.usenix.org/conference/osdi20/presentation/gujarati",
    "[8] Zhang, H., Tang, Y., Khandelwal, A., & Stoica, I. (2023). SHEPHERD: "
    "Serving DNNs in the wild. NSDI 2023, 787-808. "
    "https://www.usenix.org/conference/nsdi23/presentation/zhang-hong",
    "[9] Sheng, Y., et al. (2023). FlexGen: High-throughput generative "
    "inference of large language models with a single GPU. ICML 2023. "
    "https://arxiv.org/abs/2303.06865",
    "[10] Aminabadi, R. Y., et al. (2022). DeepSpeed Inference: Enabling "
    "efficient inference of Transformer models at unprecedented scale. "
    "arXiv. https://arxiv.org/abs/2207.00032",
    "[11] Leviathan, Y., Kalman, M., & Matias, Y. (2023). Fast inference from "
    "Transformers via speculative decoding. ICML 2023, PMLR 202, "
    "19274-19286. https://proceedings.mlr.press/v202/leviathan23a.html",
    "[12] Xu, F., et al. (2023). iGniter: Interference-aware GPU resource "
    "provisioning for predictable DNN inference in the cloud. IEEE TPDS, "
    "34(3), 812-827. https://doi.org/10.1109/TPDS.2022.3232712",
    "[13] Cassagnes, C. R., Trestioreanu, L. A., Joly, C., & State, R. "
    "(2020). The rise of eBPF for non-intrusive performance monitoring. "
    "NOMS 2020. https://doi.org/10.1109/NOMS47738.2020.9110434",
    "[14] Esposito, G., et al. (2025). GPU under pressure: Estimating "
    "application's stress via telemetry and performance counters. arXiv. "
    "https://arxiv.org/abs/2511.05067",
    "[15] Yang, Y., Gao, X., Zhou, Y., Gan, Y., Zheng, Y., & Quinn, A. "
    "(2026). GPUOS: A GPU operating system primitive for transparent "
    "operation fusion. arXiv. https://arxiv.org/abs/2604.17861",
    "[16] Wassermann, C., Dollenbauer, T. W., Terboven, C., & Muller, M. S. "
    "(2026). Leveraging NVML GPM for NVIDIA GPU monitoring. In Proceedings "
    "of the Supercomputing Asia and International Conference on High "
    "Performance Computing in Asia Pacific Region Workshops, 59-68. ACM. "
    "https://doi.org/10.1145/3784828.3785156",
]
content_slide("REFERENCES", [(0, t) for t in REFS[:8]], font_size=Pt(11.5))
content_slide("REFERENCES (CONTD..)", [(0, t) for t in REFS[8:]],
              font_size=Pt(11.5))

out = sys.argv[1] if len(sys.argv) > 1 else \
    "Review3_LLM_Inference_Optimization_eBPF_GPU_Telemetry.pptx"
prs.save(out)
print(f"wrote {out} ({PAGE[0]} slides)")
