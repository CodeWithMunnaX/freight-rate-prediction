"""Draw the two data charts and write report.docx from results/metrics.json.

Run after run.py and score.py.
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from docx import Document
from docx.shared import Inches, Pt

from freight_rate import data
from freight_rate.features import QUARTER_END_DAYS
from freight_rate.model import LabelCheck, RateModel

COLOR, WARN = "#064A56", "#C0392B"
RESULTS = Path("results")


def style(axis):
    axis.spines[["top", "right"]].set_visible(False)
    axis.grid(axis="y", color="#D9E2E4", linewidth=0.8)
    axis.set_axisbelow(True)


def quote_chart(loads):
    per_mile = loads["posted_rate"] / loads["distance"]
    months = loads["date"].dt.strftime("%b")
    figure, axes = plt.subplots(1, 3, figsize=(9, 3), sharex=True, sharey=True, dpi=180)
    for axis, month in zip(axes, ["Jun", "Jul", "Aug"]):
        rows = months == month
        r = np.corrcoef(per_mile[rows], loads["quote_signal"][rows])[0, 1]
        axis.scatter(loads["quote_signal"][rows], per_mile[rows], s=2, alpha=0.3, color=COLOR)
        axis.set_title(f"{month}: correlation {r:.2f}", loc="left", fontsize=10)
        axis.set_xlabel("quote_signal")
        style(axis)
    axes[0].set_ylabel("Actual rate per mile ($)")
    figure.tight_layout()
    figure.savefig(RESULTS / "quote_signal.png")
    plt.close(figure)


def quarter_end_chart(loads, market):
    """Average error by days left in the quarter when the quarter-end effect is switched off."""
    fitted = RateModel(market).fit(loads)
    fitted.weights["quarter_end"] = 0
    gap = np.log(loads["posted_rate"] / fitted.predict(loads)) * 100
    left = (loads["date"] + pd.offsets.QuarterEnd(0) - loads["date"]).dt.days
    first_three = loads["date"] < "2025-10-01"
    by_day = gap[first_three].groupby(left[first_three]).mean().loc[:60]
    figure, axis = plt.subplots(figsize=(9, 2.8), dpi=180)
    axis.bar(by_day.index, by_day, color=[COLOR if d < QUARTER_END_DAYS else "#B8C7CA" for d in by_day.index])
    axis.invert_xaxis()
    axis.set_xlabel("Days left in the quarter")
    axis.set_ylabel("Rate above expected (%)")
    style(axis)
    figure.tight_layout()
    figure.savefig(RESULTS / "quarter_end.png")
    plt.close(figure)


def table(document, header, rows):
    grid = document.add_table(rows=1, cols=len(header), style="Light Grid Accent 1")
    for cell, text in zip(grid.rows[0].cells, header):
        cell.text = text
    for row in rows:
        for cell, text in zip(grid.add_row().cells, row):
            cell.text = str(text)
    document.add_paragraph()


def write(metrics):
    doc = Document()
    doc.core_properties.author = "Munna Kumar"
    doc.core_properties.title = "Freight rate prediction"
    doc.core_properties.comments = ""
    doc.styles["Normal"].font.name = "Calibri"
    doc.styles["Normal"].font.size = Pt(11)
    for section in doc.sections:
        section.left_margin = section.right_margin = Inches(0.9)
        section.top_margin = section.bottom_margin = Inches(0.8)
    holdout, cities, final = metrics["holdout"], metrics["new_cities"], metrics["final_model"]

    doc.add_heading("Freight rate prediction", 0)
    doc.add_paragraph("Munna Kumar. Machine Learning Engineer assessment, Spotter.")
    doc.add_paragraph(
        f"The model is a ridge regression on the log of the rate per mile. Tested on six future months, one at "
        f"a time, its average error is {metrics['average_month_mape_pct']}%. The most important decision was to "
        f"leave out quote_signal, which leaks the answer in most training months and is useless in the months we "
        f"have to predict."
    )

    doc.add_heading("How the data was split", 1)
    doc.add_paragraph(
        "The labelled loads run from January to October 2025 and the loads to predict are from November and "
        "December. A random split would put loads from the same days in both parts and hide exactly the errors "
        "that matter, so every test trains on the past and predicts the future."
    )
    doc.add_paragraph("Six monthly tests: train on everything before the month, then predict that month.", style="List Bullet")
    doc.add_paragraph("One two-month holdout, September and October, the same length as the real task.", style="List Bullet")
    doc.add_paragraph(
        f"A new-city test, because 8 cities in validation.csv never appear in training: 8 random cities were "
        f"hidden from training, then loads using them were predicted.", style="List Bullet")
    rows = [
        (f["test"], f"{f['test_loads']:,}", f"{f['model']['mape_pct']}%", f"${f['model']['mae']}", f"{f['lane_baseline']['mape_pct']}%")
        for f in [*metrics["by_month"], holdout]
    ]
    rows.append(("New cities, Sep-Oct", f"{cities['loads']:,}", f"{cities['mape_pct']}%", f"${cities['mae']}", "-"))
    table(doc, ["Test period", "Loads", "Model MAPE", "Model MAE", "Lane median MAPE"], rows)
    kept = holdout["model_with_wrong_labels_kept"]
    doc.add_paragraph(
        f"The lane median is a simple baseline: the usual rate per mile for that lane and equipment. The scores "
        f"leave out test loads whose label is clearly wrong (next section). With those labels kept, the "
        f"September-October error is {kept['mape_pct']}% MAPE and ${kept['mae']} MAE; no model can predict them."
    )
    doc.add_paragraph(
        "The model choices were compared on these same months, so the scores may be slightly optimistic."
    )
    doc.add_paragraph("After validation, the final model was trained on all labelled loads.")

    doc.add_heading("Findings and data problems", 1)
    doc.add_heading("quote_signal leaks the answer", 2)
    doc.add_paragraph(
        "In January, February, March, June and September, quote_signal is the actual rate per mile, within about "
        "1%. In April, May, July and October it moves the opposite way. In August it is noise. In November and "
        "December it no longer changes with distance, although the rate per mile always does, so it is noise there "
        "too. An early LightGBM model that used it scored about 2% on September but 7% on August. I removed it."
    )
    doc.add_picture(str(RESULTS / "quote_signal.png"), width=Inches(6.6))
    doc.add_heading("Rates rise at the end of each quarter", 2)
    doc.add_paragraph(
        "In March, June and September rates climb over the last 30 days or so and finish about 4% higher. October, "
        "which does not end a quarter, shows no climb. December ends a quarter, so the model expects the same there."
    )
    doc.add_picture(str(RESULTS / "quarter_end.png"), width=Inches(6.6))
    doc.add_heading("Problems fixed", 2)
    table(
        doc,
        ["Problem", "What I did"],
        [
            (f"{final['dropped_labels']} posted rates are 2-5x too high or too low, with nothing in between", "Dropped from training"),
            ("Some weights are negative", "Removed the sign; the sizes look normal"),
            ("Some weights are missing", "Used the median weight"),
            ("Some market_index values are missing", "Used the average of that day's loads for every load"),
            ("8 cities appear only in validation.csv", "Used the average effect of the 5 nearest known cities"),
        ],
    )

    doc.add_heading("Why this model", 1)
    w = final["weights"]
    doc.add_paragraph(
        "After the fixes, what remains is simple and mostly multiplicative: distance, equipment, weight, city, "
        "market index, a slow rise over the year and the quarter end. A linear model on logs fits that shape and can "
        "carry the yearly rise forward into November and December. Tree models cannot go beyond the values they "
        "have seen: LightGBM without quote_signal had 3-5% error on August to October."
    )
    doc.add_paragraph(
        f"The weights are easy to check. A market index 10% higher means a rate about "
        f"{(1.1 ** w['log_market'] - 1) * 100:.1f}% higher. The yearly rise is about "
        f"{(np.exp(w['years']) - 1) * 100:.0f}%, and the quarter end adds up to {(np.exp(w['quarter_end']) - 1) * 100:.0f}%."
    )

    doc.add_heading("December prediction chart", 1)
    doc.add_picture("scorer_results/candidate_december.png", width=Inches(6.6))
    doc.add_paragraph(
        "The weekly waves come from the market index, which peaks around Thursday. The steady climb is mostly "
        "the quarter end. The chart file has no market index, so each day uses the average of that day's loads in "
        "validation.csv."
    )
    doc.add_heading("Limits", 1)
    doc.add_paragraph(
        "The quarter-end effect was learned from three quarters and the yearly rise from ten months. If the end of "
        "December behaves differently, for example because of the holidays, the error there will be higher. The "
        "model also needs the market index of the day it predicts."
    )
    doc.save("report.docx")


if __name__ == "__main__":
    labelled = data.clean(data.read("train_test.csv"))
    good = labelled[~LabelCheck().fit(labelled).is_bad(labelled)]
    quote_chart(good)
    quarter_end_chart(good, data.daily_market(labelled, data.read("validation.csv")))
    write(json.loads((RESULTS / "metrics.json").read_text()))
