from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from docx import Document
from docx.enum.section import WD_ORIENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Inches, Pt


ROOT = Path(__file__).resolve().parents[1]
TABLES = ROOT / "output" / "tables"
FIGURES = ROOT / "output" / "figures"
REPORT_PATH = ROOT / "output" / "stroke_results_summary_report.docx"


def set_default_font(doc: Document) -> None:
    style = doc.styles["Normal"]
    style.font.name = "Calibri"
    style.font.size = Pt(10.5)


def read_text(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def add_title(doc: Document, title: str, subtitle: str) -> None:
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run(title)
    r.bold = True
    r.font.size = Pt(18)

    p2 = doc.add_paragraph()
    p2.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r2 = p2.add_run(subtitle)
    r2.italic = True
    r2.font.size = Pt(11)


def add_markdown_like_text(doc: Document, text: str) -> None:
    for raw_line in text.splitlines():
        line = raw_line.rstrip()
        if not line:
            doc.add_paragraph("")
            continue
        if line.startswith("# "):
            doc.add_heading(line[2:], level=1)
        elif line.startswith("## "):
            doc.add_heading(line[3:], level=2)
        elif line.startswith("### "):
            doc.add_heading(line[4:], level=3)
        elif line.startswith("- "):
            doc.add_paragraph(line[2:], style="List Bullet")
        else:
            doc.add_paragraph(line)


def add_dataframe_table(doc: Document, df: pd.DataFrame, title: str, max_rows: int | None = None) -> None:
    doc.add_heading(title, level=2)
    if max_rows is not None:
        df = df.head(max_rows).copy()
    df = df.fillna("")
    table = doc.add_table(rows=1, cols=len(df.columns))
    table.style = "Table Grid"
    hdr = table.rows[0].cells
    for i, col in enumerate(df.columns):
        hdr[i].text = str(col)
    for _, row in df.iterrows():
        cells = table.add_row().cells
        for i, value in enumerate(row):
            if isinstance(value, float):
                cells[i].text = f"{value:.4f}"
            else:
                cells[i].text = str(value)


def save_primary_forest(results: pd.DataFrame, out_path: Path) -> None:
    subset = results[(results["score_family"] == "primary") & (results["model"] == "Model3") & (results["exposure_form"].isin(["per_sd", "quartile", "pattern"]))].copy()
    order = [
        ("CHARLS", "per_sd", "CHARLS per 1 SD"),
        ("CHARLS", "quartile", "CHARLS Q4 vs Q1"),
        ("CHARLS", "pattern", "CHARLS stable-high vs stable-low"),
        ("ELSA", "per_sd", "ELSA per 1 SD"),
        ("ELSA", "quartile", "ELSA Q4 vs Q1"),
        ("ELSA", "pattern", "ELSA stable-high vs stable-low"),
    ]
    plot_df = pd.DataFrame(order, columns=["cohort", "exposure_form", "label"]).merge(subset, on=["cohort", "exposure_form"], how="left")
    fig, ax = plt.subplots(figsize=(8, 4.8))
    y = list(range(len(plot_df)))[::-1]
    ax.errorbar(
        plot_df["estimate"],
        y,
        xerr=[plot_df["estimate"] - plot_df["lcl"], plot_df["ucl"] - plot_df["estimate"]],
        fmt="o",
        color="#1f4e79",
        ecolor="#1f4e79",
        capsize=3,
    )
    ax.axvline(1.0, color="gray", linestyle="--", linewidth=1)
    ax.set_yticks(y)
    ax.set_yticklabels(plot_df["label"])
    ax.set_xlabel("Hazard ratio")
    ax.set_title("Primary RIMB Associations With Incident Stroke")
    ax.set_xscale("log")
    fig.tight_layout()
    fig.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def save_flow_plot(sample_flow: pd.DataFrame, out_path: Path) -> None:
    cohorts = ["CHARLS", "ELSA"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 6))
    for ax, cohort in zip(axes, cohorts):
        sub = sample_flow[sample_flow["cohort"] == cohort].copy().reset_index(drop=True)
        ax.axis("off")
        y = 0.95
        for _, row in sub.iterrows():
            text = f"{row['step']}\nExcluded: {int(row['excluded_n'])} | Remaining: {int(row['remaining_n'])}"
            ax.text(0.5, y, text, ha="center", va="center", fontsize=9, bbox=dict(boxstyle="round,pad=0.4", fc="#eef5fb", ec="#4f81bd"))
            if y > 0.15:
                ax.annotate("", xy=(0.5, y - 0.09), xytext=(0.5, y - 0.03), arrowprops=dict(arrowstyle="->", color="#4f81bd", lw=1.5))
            y -= 0.12
        ax.set_title(cohort)
    fig.suptitle("Study Flow for the Discovery and Validation Cohorts")
    fig.tight_layout()
    fig.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def save_auc_gain_plot(perf: pd.DataFrame, out_path: Path) -> None:
    plot_df = perf[["cohort", "comparator", "auc_gain"]].copy()
    order = ["logCRP", "HbA1c", "WHtR", "RIMB", "IMABS"]
    cohorts = ["CHARLS", "ELSA"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    colors = {"logCRP": "#9ecae1", "HbA1c": "#6baed6", "WHtR": "#4292c6", "RIMB": "#08519c", "IMABS": "#08306b"}
    for ax, cohort in zip(axes, cohorts):
        sub = plot_df[plot_df["cohort"] == cohort].set_index("comparator").reindex(order).reset_index()
        ax.bar(sub["comparator"], sub["auc_gain"], color=[colors[x] for x in sub["comparator"]])
        ax.set_title(cohort)
        ax.set_ylabel("AUC gain")
        ax.tick_params(axis="x", rotation=45)
    fig.suptitle("Prediction Gain Versus Clinical Base Model")
    fig.tight_layout()
    fig.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def save_spline_plot(spline: pd.DataFrame, cohort: str, out_path: Path) -> None:
    sub = spline[spline["cohort"] == cohort].copy()
    fig, ax = plt.subplots(figsize=(6.5, 4))
    ax.plot(sub["rimb_cum"], sub["relative_hazard"], color="#8c2d04", linewidth=2)
    ax.axhline(1.0, color="gray", linestyle="--", linewidth=1)
    ax.set_xlabel("Cumulative RIMB")
    ax.set_ylabel("Relative hazard")
    ax.set_title(f"Restricted Cubic Spline: {cohort}")
    fig.tight_layout()
    fig.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def save_calibration_plot(calib: pd.DataFrame, out_path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 4), sharex=True, sharey=True)
    for ax, cohort in zip(axes, ["CHARLS", "ELSA"]):
        sub = calib[calib["cohort"] == cohort].copy()
        rim = sub[sub["comparator"] == "RIMB"]
        ax.plot([0, 1], [0, 1], linestyle="--", color="gray", linewidth=1)
        ax.plot(rim["mean_pred"], rim["obs_rate"], marker="o", color="#238b45")
        ax.set_title(f"{cohort} calibration")
        ax.set_xlabel("Mean predicted risk")
        ax.set_ylabel("Observed risk")
    fig.tight_layout()
    fig.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def build_figures() -> list[Path]:
    FIGURES.mkdir(parents=True, exist_ok=True)
    results = pd.read_csv(TABLES / "stroke_main_model_results.csv")
    perf = pd.read_csv(TABLES / "stroke_prediction_performance.csv")
    spline = pd.read_csv(TABLES / "stroke_rimb_spline_data.csv")
    calib = pd.read_csv(TABLES / "stroke_prediction_calibration_bins.csv")
    sample_flow = pd.read_csv(TABLES / "stroke_sample_flow.csv")

    flow = FIGURES / "stroke_sample_flow.png"
    forest = FIGURES / "stroke_primary_forest.png"
    auc_gain = FIGURES / "stroke_auc_gain.png"
    spline_charls = FIGURES / "stroke_spline_charls.png"
    spline_elsa = FIGURES / "stroke_spline_elsa.png"
    calibration = FIGURES / "stroke_calibration_rimb.png"

    save_flow_plot(sample_flow, flow)
    save_primary_forest(results, forest)
    save_auc_gain_plot(perf, auc_gain)
    save_spline_plot(spline, "CHARLS", spline_charls)
    save_spline_plot(spline, "ELSA", spline_elsa)
    save_calibration_plot(calib, calibration)
    return [flow, forest, auc_gain, spline_charls, spline_elsa, calibration]


def add_figure(doc: Document, image_path: Path, caption: str, width: float = 6.5) -> None:
    doc.add_picture(str(image_path), width=Inches(width))
    p = doc.add_paragraph(caption)
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER


def add_output_inventory(doc: Document) -> None:
    doc.add_heading("Included Output Files", level=2)
    keep = sorted(TABLES.glob("stroke_*"))
    for path in keep:
        if path.name.endswith(("_dataset.csv", "_background_summary.csv")):
            continue
        doc.add_paragraph(f"{path.name}", style="List Bullet")


def main() -> None:
    figures = build_figures()
    doc = Document()
    set_default_font(doc)
    section = doc.sections[0]
    section.page_width, section.page_height = section.page_height, section.page_width
    section.orientation = WD_ORIENT.LANDSCAPE

    add_title(
        doc,
        "Stroke Analysis Summary Report",
        "CHARLS discovery, ELSA external validation, and GBD background status",
    )

    doc.add_heading("Executive Summary", level=1)
    add_markdown_like_text(doc, read_text(TABLES / "stroke_manuscript_summary.md"))

    doc.add_heading("Statistical Analysis Summary", level=1)
    add_markdown_like_text(doc, read_text(TABLES / "stroke_statistical_analysis_report.md"))

    doc.add_heading("Methods and Results Draft", level=1)
    add_markdown_like_text(doc, read_text(TABLES / "stroke_methods_results_draft.md"))

    doc.add_heading("Figures", level=1)
    add_figure(doc, figures[0], "Figure 1. Study flow for CHARLS and ELSA.")
    add_figure(doc, figures[1], "Figure 2. Forest plot of primary Model 3 RIMB associations.")
    add_figure(doc, figures[2], "Figure 3. AUC gain versus the clinical base model.")
    add_figure(doc, figures[3], "Figure 4. Restricted cubic spline for cumulative RIMB in CHARLS.")
    add_figure(doc, figures[4], "Figure 5. Restricted cubic spline for cumulative RIMB in ELSA.")
    add_figure(doc, figures[5], "Figure 6. Calibration bins for the RIMB model.")

    key_results = pd.read_csv(TABLES / "stroke_manuscript_key_results.csv")
    sample_flow = pd.read_csv(TABLES / "stroke_sample_flow.csv")
    perf = pd.read_csv(TABLES / "stroke_prediction_performance.csv")
    benchmark_samples = pd.read_csv(TABLES / "stroke_benchmark_sample_table.csv")
    main_results = pd.read_csv(TABLES / "stroke_main_model_results.csv")
    sensitivity = pd.read_csv(TABLES / "stroke_sensitivity_results.csv")
    table1 = pd.read_csv(TABLES / "stroke_table1_by_rimb_quartile.csv")
    included = pd.read_csv(TABLES / "stroke_included_vs_excluded.csv")
    background = pd.read_csv(TABLES / "stroke_gbd_background_summary.csv")

    doc.add_heading("Core Tables", level=1)
    add_dataframe_table(doc, key_results, "Table 1. Key Association Results")
    add_dataframe_table(doc, sample_flow, "Table 2. Sample Flow")
    perf_show = perf[["cohort", "comparator", "sample_strategy", "n", "events", "auc_gain", "brier_gain", "idi", "nri", "calibration_slope_cv", "calibration_intercept_cv"]].copy()
    add_dataframe_table(doc, perf_show, "Table 3. Prediction Performance Comparison")
    add_dataframe_table(doc, benchmark_samples, "Table 4. Benchmark Sample Strategy")
    add_dataframe_table(doc, main_results, "Table 5. Full Main Model Results", max_rows=200)
    add_dataframe_table(doc, sensitivity, "Table 6. Sensitivity Analyses", max_rows=200)
    add_dataframe_table(doc, table1, "Table 7. Baseline Characteristics by RIMB Quartile", max_rows=200)
    add_dataframe_table(doc, included, "Table 8. Included Versus Excluded Comparison", max_rows=200)
    if not background.empty:
        add_dataframe_table(doc, background, "Table 9. GBD Background Summary", max_rows=200)

    add_output_inventory(doc)
    doc.save(REPORT_PATH)


if __name__ == "__main__":
    main()
