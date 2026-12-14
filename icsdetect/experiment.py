"""Reproduce the table and figure in the README.

    python -m icsdetect.experiment            # 20 seeds per scenario, about 1 minute
    python -m icsdetect.experiment --runs 3   # quick check
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .attacks import NoAttack, Replay, default_attacks
from .detectors import NoveltyDetector, ResidualCUSUM, innovations
from .plant import simulate

WATERMARK = 0.03
FIT_SEEDS = range(100, 110)
HOLDOUT_SEEDS = range(200, 205)


def _first_alarm(alarms: np.ndarray, t: np.ndarray, start: float, end: float):
    window = alarms[(t >= start) & (t < end)]
    return float(np.argmax(window) * (t[1] - t[0])) if window.any() else None


def evaluate(runs: int = 20) -> dict:
    results = {"runs_per_scenario": runs, "watermark_std": WATERMARK, "configs": {}}
    for label, wm in (("no watermark", 0.0), (f"watermark (std {WATERMARK})", WATERMARK)):
        fit = [simulate(seed=s, watermark_std=wm) for s in FIT_SEEDS]
        hold = [simulate(seed=s, watermark_std=wm) for s in HOLDOUT_SEEDS]
        detectors = [ResidualCUSUM().fit(fit + hold), NoveltyDetector().fit(fit, hold)]

        clean = [simulate(seed=s, watermark_std=wm) for s in range(runs)]
        level_std = float(np.mean([c.h_true[(c.t >= 250) & (c.t < 400)].std() for c in clean]))
        cfg = {"level_std_m": round(level_std, 4), "detectors": {}}
        for det in detectors:
            row = {"false_alarm_runs": int(sum(det.alarms(c).any() for c in clean)), "scenarios": {}}
            for attack in default_attacks():
                delays, early = [], 0
                for s in range(runs):
                    tr = simulate(seed=s, attack=attack, watermark_std=wm)
                    alarms = det.alarms(tr)
                    early += bool(alarms[tr.t < attack.start].any())
                    delays.append(_first_alarm(alarms, tr.t, attack.start, attack.end))
                hits = [d for d in delays if d is not None]
                row["scenarios"][attack.name] = {
                    "detection_rate": round(len(hits) / runs, 3),
                    "median_delay_s": round(float(np.median(hits)), 1) if hits else None,
                    "alarms_before_attack": early,
                }
            cfg["detectors"][det.name] = row
        results["configs"][label] = cfg
    return results


def to_markdown(res: dict) -> str:
    attacks = [a.name for a in default_attacks()]
    lines = [
        "| Detector | Watermark | " + " | ".join(attacks) + " | False alarms |",
        "|---|---|" + "---|" * len(attacks) + "---:|",
    ]
    for label, cfg in res["configs"].items():
        wm = "yes" if label.startswith("watermark") else "no"
        for name, row in cfg["detectors"].items():
            cells = []
            for a in attacks:
                sc = row["scenarios"][a]
                rate = f"{sc['detection_rate']:.0%}"
                cells.append(f"{rate}, {sc['median_delay_s']} s" if sc["median_delay_s"] is not None else rate)
            fa = f"{row['false_alarm_runs']}/{res['runs_per_scenario']}"
            lines.append(f"| {name} | {wm} | " + " | ".join(cells) + f" | {fa} |")
    return "\n".join(lines)


def plot_replay(path: Path, seed: int = 3) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    attack = Replay()
    fit = {wm: [simulate(seed=s, watermark_std=wm) for s in [*FIT_SEEDS, *HOLDOUT_SEEDS]] for wm in (0.0, WATERMARK)}
    plain = simulate(seed=seed, attack=attack)
    marked = simulate(seed=seed, attack=attack, watermark_std=WATERMARK)
    stats = {
        "no watermark": ResidualCUSUM().fit(fit[0.0]).statistic(plain),
        "watermark": ResidualCUSUM().fit(fit[WATERMARK]).statistic(marked),
    }
    threshold = ResidualCUSUM().threshold

    navy, grey, red = "#1F5F99", "#9CA3AF", "#C2410C"
    fig, axes = plt.subplots(3, 1, figsize=(7.2, 6.4), dpi=150, sharex=True)
    for ax in axes:
        ax.axvspan(attack.start, attack.end, color="#FDE7DA", zorder=0)
        ax.spines[["top", "right"]].set_visible(False)

    axes[0].plot(plain.t, plain.y, color=grey, lw=0.8, label="level shown to operator")
    axes[0].plot(plain.t, plain.h_true, color=navy, lw=1.6, label="true tank level")
    axes[0].set_ylabel("Level (m)")
    axes[0].legend(frameon=False, fontsize=8, loc="lower left")
    axes[0].set_title("Replay attack: recorded sensor data hides a forced pump command", fontsize=10, loc="left")

    axes[1].plot(plain.t, plain.u, color=grey, lw=0.8, label="command sent by PLC")
    axes[1].plot(plain.t, plain.u_applied, color=navy, lw=1.4, label="command run by pump")
    axes[1].set_ylabel("Pump command")
    axes[1].legend(frameon=False, fontsize=8, loc="upper left")

    for (label, stat), color in zip(stats.items(), (grey, red)):
        axes[2].plot(plain.t, np.minimum(stat, 200), color=color, lw=1.3, label=f"residual CUSUM, {label}")
    axes[2].axhline(threshold, color="black", lw=0.8, ls="--", label="alarm threshold")
    axes[2].set_ylabel("CUSUM (clipped at 200)")
    axes[2].set_xlabel("Time (s)")
    axes[2].legend(frameon=False, fontsize=8, loc="upper left")
    axes[2].set_xlim(330, 570)

    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--runs", type=int, default=20)
    parser.add_argument("--out", default="results")
    args = parser.parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    res = evaluate(args.runs)
    (out / "metrics.json").write_text(json.dumps(res, indent=2))
    plot_replay(out / "replay_attack.png")
    print(to_markdown(res))
    for label, cfg in res["configs"].items():
        print(f"{label}: true level std in steady state {cfg['level_std_m'] * 100:.2f} cm")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
