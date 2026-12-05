"""Plot the largest common fixed-seed stage in a saved growth report."""

import argparse
import json
import math
import os
from pathlib import Path


SIZES = (1000, 2000, 4000, 6000, 8000)
INTERVALS = tuple(zip(SIZES, SIZES[1:]))


def _series(report):
    common = [(int(n), stage) for n, stage in report["stages"].items() if stage["all_five"] is True]
    if not common:
        raise ValueError("growth.json has no development prefix shared by all five training sizes")
    n, stage = max(common, key=lambda item: item[0])
    if n <= 0 or len(stage["seeds"]) != n or len(set(stage["seeds"])) != n:
        raise ValueError("The common stage must contain its exact number of unique seeds")

    reach = {}
    for tile in ("128", "256"):
        records = [stage["sizes"][str(size)]["reach"][tile] for size in SIZES]
        if any(row["n"] != n or not 0 <= row["lower"] <= row["rate"] <= row["upper"] <= 1 for row in records):
            raise ValueError(f"Invalid {tile} reach rates or Wilson intervals for the common stage")
        reach[tile] = ([100 * row["rate"] for row in records],
                       [[100 * (row["rate"] - row["lower"]) for row in records],
                        [100 * (row["upper"] - row["rate"]) for row in records]])

    rows = stage["adjacent_growth"]
    by_interval = {(row["from_rows"], row["to_rows"]): row for row in rows}
    if set(by_interval) != set(INTERVALS) or len(rows) != len(INTERVALS):
        raise ValueError("The common stage must have all four adjacent size intervals")
    gains = []
    rates = reach["256"][0]
    for i, (left, right) in enumerate(INTERVALS):
        row = by_interval[left, right]
        change = row["reach"]["256"]
        gain = change["change_pp_per_1000"]
        if (change["n"] != n or row["boards_added"] != right - left
                or not math.isclose(gain, (rates[i + 1] - rates[i]) * 1000 / (right - left), abs_tol=1e-9)):
            raise ValueError("The saved 256 gain disagrees with the common-stage rates")
        gains.append(gain)
    return n, reach, gains


def _chinese_font(font_manager):
    fonts = Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts"
    windows_font = fonts / "msyh.ttc"
    if windows_font.is_file():
        font_manager.fontManager.addfont(windows_font)
        return font_manager.FontProperties(fname=windows_font).get_name()
    candidates = ("Noto Sans CJK SC", "Noto Sans SC", "Microsoft YaHei")
    installed = {font.name for font in font_manager.fontManager.ttflist}
    return next((family for family in candidates if family in installed), None)


def plot(run: Path, out: Path):
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import font_manager
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator, PercentFormatter

    if out.suffix.lower() != ".png":
        raise ValueError("--out must be a PNG file")
    n, reach, gains = _series(json.loads((run / "growth.json").read_text(encoding="utf-8")))
    font = _chinese_font(font_manager)
    tile_label = "达到 {tile}" if font else "Reached {tile}"
    title, subtitle, reached, gain_title, per_thousand, note = (
        ("训练盘面规模与整局达成率", f"五档使用同一批固定开发种子，每档 n = {n:,} 局",
         "达成率", "相邻规模的 256 达成率增幅", "百分点／千张",
         "256 达成率的误差线为 95% Wilson 区间。样本量有限，增幅可能随种子变化。")
        if font else
        ("Training set size and game reach rates", f"Same development seed prefix for all five sizes · n = {n:,} games per size",
         "Reach rate", "Change in 256 reach rate between adjacent sizes", "Percentage points\nper 1,000 boards",
         "Error bars show 95% Wilson intervals for 256. The finite seed sample limits precision.")
    )
    x = [size / 1000 for size in SIZES]
    primary, companion, text = "#186585", "#705e8e", "#213144"
    with plt.rc_context({"font.family": font or "DejaVu Sans", "font.size": 11, "text.color": text,
                         "axes.labelcolor": text, "xtick.color": text, "ytick.color": text,
                         "axes.unicode_minus": not font}):
        figure, (upper, lower) = plt.subplots(2, figsize=(9.4, 7.0), height_ratios=(1.4, 1))
        figure.subplots_adjust(left=.15, right=.96, bottom=.14, top=.78, hspace=.60)
        figure.text(.15, .952, title, fontsize=19, fontweight="bold", va="top")
        figure.text(.15, .888, subtitle, fontsize=11, color="#4b6076", va="top")
        for axis in (upper, lower):
            axis.spines[["top", "right"]].set_visible(False)
            axis.spines[["left", "bottom"]].set_color("#b2bec9")
            axis.grid(axis="y", color="#dae3eb", linewidth=.8)
            axis.set_axisbelow(True)
            axis.set_xlim(.55, 8.45)
            axis.tick_params(axis="both", length=0, pad=7)

        rates, errors = reach["256"]
        p256 = upper.errorbar(x, rates, yerr=errors, color=primary, ecolor="#5898b2",
                             capsize=4, elinewidth=1.25, linewidth=2.1, marker="o", markersize=6,
                             label=tile_label.format(tile=256), zorder=3)
        p128, = upper.plot(x, reach["128"][0], "--D", color=companion, linewidth=1.8, markersize=4.8,
                           label=tile_label.format(tile=128))
        for position, rate in zip(x, rates, strict=True):
            above = rate < 12
            upper.annotate(f"{rate:.1f}%".replace(".0%", "%"), (position, rate),
                           xytext=(8, 6 if above else -10), textcoords="offset points",
                           va="bottom" if above else "top", color=primary, fontsize=9)
        upper.set_xticks(x, [f"{size:g}k" for size in x])
        upper.set_ylim(-9, 106)
        upper.set_yticks(range(0, 101, 25))
        upper.yaxis.set_major_formatter(PercentFormatter(xmax=100, decimals=0))
        upper.set_ylabel(reached)
        figure.legend(handles=(p256, p128), loc="lower left", bbox_to_anchor=(.144, .79), frameon=False,
                      ncols=2, handlelength=2.6)

        centers = [(left + right) / 2000 for left, right in INTERVALS]
        widths = [.69 * (right - left) / 1000 for left, right in INTERVALS]
        colors = ["#217e78" if value >= 0 else "#aa5138" for value in gains]
        lower.axhline(0, color="#7f8e9e", linewidth=1)
        lower.bar(centers, gains, width=widths, color=colors)
        for center, gain, color in zip(centers, gains, colors, strict=True):
            label = f"{gain:+.2f}".rstrip("0").rstrip(".") if gain else "0"
            lower.annotate(label, (center, gain), xytext=(0, 6 if gain >= 0 else -7),
                           textcoords="offset points", ha="center", va="bottom" if gain >= 0 else "top",
                           fontsize=10, color=color, fontweight="bold")
        lo, hi = min(0, *gains), max(0, *gains)
        margin = .31 * max(4, hi - lo)
        lower.set_ylim(lo - margin, hi + margin)
        lower.yaxis.set_major_locator(MaxNLocator(nbins=5))
        lower.set_xticks(centers, [f"{left // 1000}k → {right // 1000}k" for left, right in INTERVALS])
        lower.set_ylabel(per_thousand)
        lower.set_title(gain_title, loc="left", fontsize=12.5, fontweight="bold", pad=12)
        figure.text(.15, .053, note, fontsize=9.5, color="#4b6076")
        out.parent.mkdir(parents=True, exist_ok=True)
        try:
            figure.savefig(out, dpi=185, facecolor="white")
        finally:
            plt.close(figure)
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    print(plot(args.run.resolve(), args.out.resolve()))
