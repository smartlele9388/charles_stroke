from __future__ import annotations

from pathlib import Path

import pandas as pd
from docx import Document
from docx.enum.section import WD_ORIENT
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_CELL_VERTICAL_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Inches, Pt


ROOT = Path(__file__).resolve().parents[1]
TABLE1_CSV = ROOT / "output" / "tables" / "stroke_table1_by_rimb_quartile.csv"
DOCX_PATH = ROOT / "output" / "stroke_table1_final.docx"


def set_default_font(doc: Document) -> None:
    style = doc.styles["Normal"]
    style.font.name = "Calibri"
    style.font.size = Pt(10.5)


def format_variable_name(raw: str) -> str:
    mapping = {
        "N": "N",
        "age": "Age, years",
        "sbp": "Systolic blood pressure, mmHg",
        "stroke_final": "Incident stroke during follow-up",
        "female=0.0": "Male",
        "female=1.0": "Female",
        "edu_level=0.0": "Low education",
        "edu_level=1.0": "Middle education",
        "edu_level=2.0": "High education",
        "partnered=0.0": "Not partnered",
        "partnered=1.0": "Partnered",
        "smoke3=0.0": "Never smoker",
        "smoke3=1.0": "Former smoker",
        "smoke3=2.0": "Current smoker",
        "drink_current=0.0": "Not current drinker",
        "drink_current=1.0": "Current drinker",
        "htn=0.0": "No hypertension",
        "htn=1.0": "Hypertension",
        "diabetes=0.0": "No diabetes",
        "diabetes=1.0": "Diabetes",
        "heart_dz=0.0": "No heart disease",
        "heart_dz=1.0": "Heart disease",
    }
    return mapping.get(raw, raw)


def add_title(doc: Document) -> None:
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = p.add_run("Table 1. Baseline Characteristics by Cumulative RIMB Quartile")
    run.bold = True
    run.font.size = Pt(14)

    p2 = doc.add_paragraph()
    p2.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run2 = p2.add_run(
        "Final version based on the Wave 10 ELSA analytic freeze after SBP cleaning."
    )
    run2.italic = True
    run2.font.size = Pt(10.5)


def add_cohort_table(doc: Document, df: pd.DataFrame, cohort: str) -> None:
    sub = df[df["cohort"] == cohort].copy()
    quartiles = ["Q1", "Q2", "Q3", "Q4"]

    pivot = sub.pivot(index="variable", columns="quartile", values="stat")
    ordered_vars = sub["variable"].drop_duplicates().tolist()
    pivot = pivot.reindex(ordered_vars).reset_index()
    pivot["Characteristic"] = pivot["variable"].map(format_variable_name)
    pivot = pivot[["Characteristic"] + quartiles]

    doc.add_paragraph("")
    heading = doc.add_paragraph()
    heading.alignment = WD_ALIGN_PARAGRAPH.LEFT
    hr = heading.add_run(cohort)
    hr.bold = True
    hr.font.size = Pt(12)

    table = doc.add_table(rows=1, cols=5)
    table.style = "Table Grid"
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = True

    headers = ["Characteristic", "Q1", "Q2", "Q3", "Q4"]
    for i, header in enumerate(headers):
        cell = table.rows[0].cells[i]
        cell.text = header
        cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
        for paragraph in cell.paragraphs:
            paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER if i > 0 else WD_ALIGN_PARAGRAPH.LEFT
            for run in paragraph.runs:
                run.bold = True

    for _, row in pivot.iterrows():
        cells = table.add_row().cells
        cells[0].text = str(row["Characteristic"])
        for idx, q in enumerate(quartiles, start=1):
            cells[idx].text = "" if pd.isna(row[q]) else str(row[q])
        for idx, cell in enumerate(cells):
            cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
            for paragraph in cell.paragraphs:
                paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER if idx > 0 else WD_ALIGN_PARAGRAPH.LEFT


def add_footnote(doc: Document) -> None:
    p = doc.add_paragraph("")
    note = p.add_run(
        "Values are mean (SD) for continuous variables and n (%) for categorical variables, except incident stroke during follow-up, which is shown as proportion (SD). "
        "SBP values were cleaned before tabulation by treating values below 70 mmHg or above 250 mmHg as invalid/missing."
    )
    note.italic = True
    note.font.size = Pt(9.5)


def main() -> None:
    df = pd.read_csv(TABLE1_CSV)

    doc = Document()
    set_default_font(doc)
    section = doc.sections[0]
    section.orientation = WD_ORIENT.LANDSCAPE
    section.page_width = Inches(11.69)
    section.page_height = Inches(8.27)
    section.left_margin = Inches(0.55)
    section.right_margin = Inches(0.55)
    section.top_margin = Inches(0.55)
    section.bottom_margin = Inches(0.55)

    add_title(doc)
    add_cohort_table(doc, df, "CHARLS")
    add_cohort_table(doc, df, "ELSA")
    add_footnote(doc)

    doc.save(DOCX_PATH)


if __name__ == "__main__":
    main()
