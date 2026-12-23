"""Small export helpers retained for earlier TLIGHT scripts."""

import csv
from itertools import zip_longest
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def save_plot(fig, path="plots", tight_layout=True, fig_extension="png", resolution=300):
    """Save the active pyplot figure using the historical file naming convention."""
    directory = Path(path)
    directory.mkdir(parents=True, exist_ok=True)
    if tight_layout:
        plt.tight_layout()
    plt.savefig(directory / f"{fig}.{fig_extension}", format=fig_extension, dpi=resolution)


def write_decisionScores2Csv(path, filename, positiveScores, negativeScores):
    """Export the training and test score vectors side by side."""
    directory = Path(path)
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / filename).open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(("Training", "Testing"))
        writer.writerows(
            zip_longest(np.ravel(positiveScores), np.ravel(negativeScores), fillvalue="")
        )
