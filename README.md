# Student Performance Data Analysis

A Python project that analyses student academic performance with **NumPy**, **Pandas** and **Matplotlib**.
It loads a CSV, finds and fixes missing values, calculates totals, averages, grades and ranks, finds what is linked to good marks, draws six charts and writes a summary of the findings.

> The dataset (`students.csv`) is **synthetic**. `generate_data.py` made it, so no real students are involved. A few blank values were left in on purpose so the missing-value step has something to find.

## What it does
1. **Loads** the CSV and checks that the required columns exist.
2. **Finds missing values** and prints how many there are per column.
3. **Cleans** the data: drops duplicate IDs, treats marks outside 0-100 as blank, fills blanks with the column median.
4. **Calculates** total, average, grade (A+ to F), pass/fail (40+ in every subject), rank and an "at risk" flag (average below 50 or attendance below 75%).
5. **Analyses** subject averages, section averages, and the correlation of study hours and attendance with marks.
6. **Charts** (saved in `output/`): grade distribution, subject averages, histogram of averages, study hours vs average with a trend line, section box plot, correlation heatmap.
7. **Summarises** the findings in `output/summary.txt`.

## Project structure
```
analysis.py            main program
generate_data.py       creates the sample students.csv
students.csv           sample dataset (120 students, with blanks)
requirements.txt
output/
  1_grade_distribution.png ... 6_correlation_heatmap.png
  students_processed.csv   cleaned data with Total, Average, Grade, Result, Rank, At_Risk
  summary.txt
```

## How to run
**VS Code / terminal**
```bash
pip install -r requirements.txt
python analysis.py
```
**Google Colab**: upload `analysis.py` and `students.csv`, then run `!python analysis.py --show`.

Use your own file with `python analysis.py --data my_students.csv`. It needs these columns:
`Student_ID, Name, Section, Attendance_Pct, Study_Hours, Math, Science, English, Computer, Social`.

## Findings on the sample data
- Class average **64.3**; **89.2%** of students passed every subject.
- Strongest subject: **Computer (69.1)**; weakest: **Math (58.3)**.
- Section D has the best average (67.0), section B the lowest (62.9).
- Study hours show a weak positive link with average marks (r = 0.28); attendance a weaker one (r = 0.17).
- **16 students (13.3%)** are flagged at risk.

Full details are in `output/summary.txt`.

## Tools
Python 3, NumPy, Pandas, Matplotlib.
