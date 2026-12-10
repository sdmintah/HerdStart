#!/usr/bin/env python3
"""12 - Workflow diagram for the submission (Data -> Processing -> Outputs -> Decision -> Feedback).
Output: results/12_workflow_diagram.png  (no data needed; run anywhere)
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

OUT = (Path(__file__).resolve().parents[1] / "results/12_workflow_diagram.png")

COLS = [
    ("DATA", "#e8f0fb", [
        "Body-temp bolus (1 min)", "Neck collar IMU (10 Hz)", "UWB location (15 s)",
        "Ankle lying (1 min)", "Barn THI (1 min) + outdoor weather",
        "Daily milk (16 cows)", "Health records", "Cameras (1 labelled day)"]),
    ("PROCESSING", "#eef7ee", [
        "1-min table per cow",
        "Behaviour classifier\n(1 labelled day → 14 days;\nleave-one-cow-out; sensor fallback)",
        "Daily budgets: lying, feeding,\ndrinking, night body temp",
        "Each cow vs her OWN past 7 days;\nherd-wide change removed",
        "Heat-response slopes per cow\n(day-bootstrap uncertainty)"]),
    ("OUTPUTS", "#fdf3e6", [
        "Barn alert\n(herd-wide heat response)",
        "Cow list + evidence\n+ confidence",
        "Heat Sensitivity rank\n(with rank range)",
        "Next-day milk forecast",
        "Day-ahead heat rule\n(outdoor forecast)"]),
    ("DECISION", "#fbe9ec", [
        "Manage the barn:\nfans, soakers, water",
        "Walk to & check\nflagged cows",
        "Proactively watch\nheat-sensitive cows",
        "Plan cooling before\na hot day"]),
]

fig, ax = plt.subplots(figsize=(16, 8))
ax.set_xlim(0, 16); ax.set_ylim(0, 9); ax.axis("off")
xs = [0.3, 4.3, 8.5, 12.4]
w = 3.4
centers = []
for (title, color, items), x in zip(COLS, xs):
    ax.text(x + w / 2, 8.6, title, ha="center", fontsize=14, weight="bold")
    n = len(items)
    h = min(0.85, 7.6 / n - 0.15)
    ys = [8.1 - (i + 1) * (7.8 / n) + (7.8 / n - h) / 2 for i in range(n)]
    for it, y in zip(items, ys):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.05",
                                    fc=color, ec="grey"))
        ax.text(x + w / 2, y + h / 2, it, ha="center", va="center", fontsize=9)
    centers.append((x, x + w))
for (a0, a1), (b0, b1) in zip(centers[:-1], centers[1:]):
    ax.add_patch(FancyArrowPatch((a1 + 0.05, 4.2), (b0 - 0.05, 4.2),
                                 arrowstyle="-|>", mutation_scale=25, lw=2, color="grey"))
# feedback loop
ax.add_patch(FancyArrowPatch((centers[-1][0] + w / 2, 0.15), (centers[1][0] + w / 2, 0.15),
                             connectionstyle="arc3,rad=0", arrowstyle="-|>",
                             mutation_scale=20, lw=1.5, color="purple", ls="--"))
ax.text((centers[1][0] + centers[-1][1]) / 2, 0.3,
        "FEEDBACK: staff record 'found / nothing found' in the dashboard → tune thresholds",
        ha="center", color="purple", fontsize=10)
fig.tight_layout()
OUT.parent.mkdir(exist_ok=True)
fig.savefig(OUT, dpi=150)
print("wrote", OUT)
