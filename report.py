"""Draw two rate matrices from the offline benchmark results."""

from matplotlib.figure import Figure
from matplotlib.patches import Rectangle

INK = "#102F46"
MUTED = "#486377"


def _cell_color(rate):
    """Use a shared, linear 0–100% scale on both panels."""
    light, dark = (236, 244, 247), (8, 74, 102)
    return tuple((a + (b - a) * rate) / 255 for a, b in zip(light, dark, strict=True))


def error_chart(results):
    models = list(dict.fromkeys(r.model for r in results))
    splits = sorted({r.split for r in results})
    by_key = {(r.model, r.split): r for r in results}
    if len(models) != 4 or len(splits) != 5 or len(by_key) != 20 or len(results) != 20:
        raise ValueError("Expected one observation per detector and test set")

    fig = Figure(figsize=(10, 6.30), facecolor="white")
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set(xlim=(0, 10), ylim=(0, 6.30))
    ax.set_axis_off()

    def label(x, y, text, *, color=INK, size=11, bold=False, align="left"):
        ax.text(
            x,
            y,
            text,
            fontsize=size,
            color=color,
            weight="bold" if bold else "normal",
            va="center",
            ha=align,
        )

    label(0.24, 5.92, "TLIGHT   /   Offline evaluation", size=19, bold=True)
    label(0.24, 5.48, "Lower is better. Darker cells indicate a higher error rate.", color=MUTED)
    for title, y, metric in (
        ("False alarms among normal observations", 4.97, "false_alarm_rate"),
        ("Misses among anomalies", 2.32, "miss_rate"),
    ):
        label(0.24, y, title, size=13, bold=True)
        for j, split in enumerate(splits):
            label(3.1 + j * 1.48, y - 0.33, f"Set {split}", align="center", color=MUTED, size=10)
        for i, model in enumerate(models):
            center = y - 0.72 - 0.42 * i
            label(0.24, center, model, size=10.5)
            for j, split in enumerate(splits):
                x = 3.1 + j * 1.48
                rate = getattr(by_key[model, split], metric)
                value = f"{rate:.2%}" if 0 < rate < 0.001 else f"{rate:.1%}"
                ax.add_patch(
                    Rectangle(
                        (x - 0.72, center - 0.19),
                        1.44,
                        0.38,
                        facecolor=_cell_color(rate),
                        linewidth=0,
                    )
                )
                label(
                    x,
                    center,
                    value,
                    align="center",
                    color="white" if rate > 0.59 else INK,
                    size=11,
                    bold=True,
                )
    return fig
