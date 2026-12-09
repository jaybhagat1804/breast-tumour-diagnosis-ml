# Final report

* `Breast_Tumour_Diagnosis_Report.pdf`: the project report (10 pages: title page, contents and lists of figures and tables, 8 pages of content).
* `latex/`: its LaTeX source, `main.tex` plus the figures it uses.

## Rebuild the PDF

**Overleaf:** zip the `latex/` folder, then *New Project → Upload Project*. Set the compiler to **pdfLaTeX** (*Menu → Compiler*) and the main document to `main.tex`.

**Locally** (TeX Live or MiKTeX):

```bash
cd reports/final_report/latex
latexmk -pdf main.tex
```

The numbers in the report's tables come from `reports/model_comparison.csv`, `reports/test_metrics.json` and `models/model_metadata.json`. If a result changes, update the matching table in `main.tex`.
