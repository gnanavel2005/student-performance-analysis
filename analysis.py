import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

SUBJECTS = ["Math", "Science", "English", "Computer", "Social"]
REQUIRED = ["Student_ID", "Name", "Section", "Attendance_Pct", "Study_Hours"] + SUBJECTS
GRADE_BINS = [(85, "A+"), (75, "A"), (65, "B"), (55, "C"), (45, "D"), (40, "E")]   # below 40 = F
GRADE_ORDER = ["A+", "A", "B", "C", "D", "E", "F"]
PASS_MARK = 40            # a student must score at least this in every subject
AT_RISK_AVG, AT_RISK_ATT = 55, 80
PURPLE, ORANGE, GREY = "#7451c4", "#ee8a3b", "#8a8294"


# ---------- 1. load and inspect ----------
def load_data(path):
    df = pd.read_csv(path)
    absent = [c for c in REQUIRED if c not in df.columns]
    if absent:
        raise SystemExit(f"Missing columns in {path}: {absent}")
    return df


def missing_report(df):
    """Return a table of columns that have blank values."""
    n = df.isna().sum()
    rep = pd.DataFrame({"missing": n, "percent": (n / len(df) * 100).round(1)})
    return rep[rep["missing"] > 0].sort_values("missing", ascending=False)


# ---------- 2. clean ----------
def clean(df):
    """Drop duplicate IDs, turn impossible values into blanks, fill blanks with the column median."""
    df = df.drop_duplicates(subset="Student_ID").copy()
    df[SUBJECTS] = df[SUBJECTS].where((df[SUBJECTS] >= 0) & (df[SUBJECTS] <= 100))
    df["Attendance_Pct"] = df["Attendance_Pct"].where(df["Attendance_Pct"].between(0, 100))
    filled = {}
    for col in SUBJECTS + ["Attendance_Pct", "Study_Hours"]:
        k = int(df[col].isna().sum())
        if k:
            df[col] = df[col].fillna(df[col].median())
            filled[col] = k
    return df, filled


# ---------- 3. metrics ----------
def add_metrics(df):
    df = df.copy()
    df["Total"] = df[SUBJECTS].sum(axis=1)
    df["Average"] = (df["Total"] / len(SUBJECTS)).round(2)
    df["Grade"] = np.select([df["Average"] >= m for m, _ in GRADE_BINS], [g for _, g in GRADE_BINS], default="F")
    df["Result"] = np.where((df[SUBJECTS] >= PASS_MARK).all(axis=1), "Pass", "Fail")
    df["Rank"] = df["Average"].rank(method="min", ascending=False).astype(int)
    df["At_Risk"] = (df["Average"] < AT_RISK_AVG) | (df["Attendance_Pct"] < AT_RISK_ATT)
    return df.sort_values("Rank")


# ---------- 4. charts ----------
def _finish(fig, path, show):
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    if show:
        plt.show()
    plt.close(fig)


def make_charts(df, out, show):
    out.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "font.size": 10})

    # grade distribution
    counts = df["Grade"].value_counts().reindex(GRADE_ORDER, fill_value=0)
    fig, ax = plt.subplots(figsize=(7, 4))
    bars = ax.bar(counts.index, counts.values, color=PURPLE)
    ax.bar_label(bars)
    ax.set(title="Grade distribution", xlabel="Grade", ylabel="Students")
    _finish(fig, out / "1_grade_distribution.png", show)

    # subject averages
    means = df[SUBJECTS].mean().sort_values()
    fig, ax = plt.subplots(figsize=(7, 4))
    bars = ax.barh(means.index, means.values, color=[ORANGE if v == means.min() else PURPLE for v in means.values])
    ax.bar_label(bars, fmt="%.1f", padding=3)
    ax.set(title="Average mark by subject (weakest subject in orange)", xlabel="Average mark", xlim=(0, 100))
    _finish(fig, out / "2_subject_averages.png", show)

    # histogram of averages
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.hist(df["Average"], bins=12, color=PURPLE, edgecolor="white")
    ax.axvline(df["Average"].mean(), color=ORANGE, ls="--", label=f"Class mean {df['Average'].mean():.1f}")
    ax.set(title="How student averages are spread", xlabel="Average mark", ylabel="Students")
    ax.legend(frameon=False)
    _finish(fig, out / "3_average_histogram.png", show)

    # study hours vs average with trend line
    x, y = df["Study_Hours"].to_numpy(), df["Average"].to_numpy()
    slope, intercept = np.polyfit(x, y, 1)
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.scatter(x, y, color=PURPLE, alpha=.7)
    xs = np.linspace(x.min(), x.max(), 50)
    ax.plot(xs, slope * xs + intercept, color=ORANGE, lw=2)
    ax.set(title=f"Study hours vs average (r = {np.corrcoef(x, y)[0, 1]:.2f})", xlabel="Study hours per day", ylabel="Average mark")
    _finish(fig, out / "4_study_hours_vs_average.png", show)

    # section box plot
    secs = sorted(df["Section"].unique())
    fig, ax = plt.subplots(figsize=(7, 4))
    bp = ax.boxplot([df.loc[df["Section"] == s, "Average"] for s in secs], tick_labels=secs, patch_artist=True)
    for b in bp["boxes"]:
        b.set(facecolor="#dccdf6", edgecolor=PURPLE)
    for m in bp["medians"]:
        m.set(color=ORANGE, lw=2)
    ax.set(title="Average marks by section", xlabel="Section", ylabel="Average mark")
    _finish(fig, out / "5_section_boxplot.png", show)

    # pass percentage by section (lowest section in orange)
    pr = (df["Result"] == "Pass").groupby(df["Section"]).mean().mul(100).round(1)
    fig, ax = plt.subplots(figsize=(7, 4))
    bars = ax.bar(pr.index, pr.values, color=[ORANGE if v == pr.min() else PURPLE for v in pr.values])
    ax.bar_label(bars, fmt="%.1f%%", padding=3)
    ax.set(title="Pass percentage by section (lowest in orange)", xlabel="Section", ylabel="Students who passed all subjects (%)", ylim=(0, 110))
    _finish(fig, out / "7_section_pass_percentage.png", show)

    # correlation heatmap
    cols = SUBJECTS + ["Attendance_Pct", "Study_Hours"]
    corr = df[cols].corr()
    fig, ax = plt.subplots(figsize=(7, 5.5))
    im = ax.imshow(corr, cmap="Purples", vmin=0, vmax=1)
    ax.set_xticks(range(len(cols)), cols, rotation=45, ha="right")
    ax.set_yticks(range(len(cols)), cols)
    for i in range(len(cols)):
        for j in range(len(cols)):
            ax.text(j, i, f"{corr.iloc[i, j]:.2f}", ha="center", va="center",
                    color="white" if corr.iloc[i, j] > .6 else "black", fontsize=8)
    ax.set_title("Correlation between marks, attendance and study hours")
    ax.spines[:].set_visible(False)
    fig.colorbar(im, ax=ax, shrink=.8)
    _finish(fig, out / "6_correlation_heatmap.png", show)


# ---------- 5. findings ----------
def build_summary(raw_shape, missing, filled, df):
    lines = []
    add = lines.append
    top = df.iloc[0]
    means = df[SUBJECTS].mean().round(1)
    sec = df.groupby("Section")["Average"].mean().round(1)
    pass_pct = (df["Result"] == "Pass").mean() * 100
    r_study = df["Study_Hours"].corr(df["Average"])
    r_att = df["Attendance_Pct"].corr(df["Average"])
    risk = df[df["At_Risk"]]

    add("STUDENT PERFORMANCE SUMMARY")
    add("=" * 60)
    add(f"Records loaded: {raw_shape[0]} rows x {raw_shape[1]} columns; students analysed: {len(df)}")
    add(f"Blank cells found: {int(missing['missing'].sum()) if len(missing) else 0} "
        f"in {len(missing)} columns; all filled with the column median ({dict(filled)})")
    add("")
    add(f"Class average: {df['Average'].mean():.1f}   Median: {df['Average'].median():.1f}   Std dev: {df['Average'].std():.1f}")
    add(f"Pass rate (>= {PASS_MARK} in every subject): {pass_pct:.1f}%  ({(df['Result'] == 'Pass').sum()} of {len(df)})")
    add(f"Topper: {top['Name']} ({top['Student_ID']}), average {top['Average']}, grade {top['Grade']}")
    add("")
    add("Subject averages: " + ", ".join(f"{k} {v}" for k, v in means.items()))
    add(f"Strongest subject: {means.idxmax()} ({means.max()});  weakest subject: {means.idxmin()} ({means.min()})")
    add(f"Best section: {sec.idxmax()} ({sec.max()});  lowest section: {sec.idxmin()} ({sec.min()})")
    pr = (df["Result"] == "Pass").groupby(df["Section"]).mean().mul(100).round(1)
    add("Pass % by section: " + ", ".join(f"{k} {v}%" for k, v in pr.items()))
    add("Grade counts: " + ", ".join(f"{g} {n}" for g, n in df["Grade"].value_counts().reindex(GRADE_ORDER, fill_value=0).items()))
    add("")
    add(f"Study hours vs average: r = {r_study:.2f};  attendance vs average: r = {r_att:.2f}")
    add(f"At-risk students (average < {AT_RISK_AVG} or attendance < {AT_RISK_ATT}%): {len(risk)} ({len(risk) / len(df) * 100:.1f}%)")
    add("")
    add("Top 5 students:")
    add(df.head(5)[["Rank", "Student_ID", "Name", "Section", "Average", "Grade"]].to_string(index=False))
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser(description="Student performance analysis")
    ap.add_argument("--data", default="students.csv")
    ap.add_argument("--out", default="output")
    ap.add_argument("--show", action="store_true", help="also display the charts")
    args = ap.parse_args()

    raw = load_data(args.data)
    print(f"Loaded {args.data}: {raw.shape[0]} rows, {raw.shape[1]} columns\n")
    print(raw.dtypes.to_string(), "\n")

    missing = missing_report(raw)
    print("Missing values:\n" + (missing.to_string() if len(missing) else "none"), "\n")

    df, filled = clean(raw)
    df = add_metrics(df)

    out = Path(args.out)
    make_charts(df, out, args.show)
    df.to_csv(out / "students_processed.csv", index=False)
    summary = build_summary(raw.shape, missing, filled, df)
    (out / "summary.txt").write_text(summary, encoding="utf-8")
    print(summary)
    print(f"\nSaved charts, students_processed.csv and summary.txt in '{out}/'")


if __name__ == "__main__":
    main()