"""Create a synthetic student dataset (students.csv) for the analysis.

The data is made up (no real students). A few marks and attendance values are
left blank on purpose so the analysis has missing values to find and fix.
Run:  python generate_data.py
"""
import numpy as np
import pandas as pd

rng = np.random.default_rng(42)
N = 120

first = ["Aarav", "Divya", "Karthik", "Meena", "Nivetha", "Pranav", "Sanjay", "Harini", "Vignesh", "Kavya",
         "Arun", "Janani", "Lokesh", "Priya", "Rahul", "Swetha", "Tarun", "Varsha", "Yogesh", "Anitha"]
last = ["K", "R", "S", "M", "V", "P", "N", "D", "G", "T"]

study = np.clip(rng.normal(3.0, 1.2, N), 0.5, 7).round(1)
attendance = np.clip(rng.normal(84, 8, N) + study * 0.8, 50, 100).round(1)
ability = rng.normal(0, 1, N)                       # hidden "talent" so subjects correlate
offset = {"Math": -4, "Science": 0, "English": 3, "Computer": 5, "Social": 1}

df = pd.DataFrame({
    "Student_ID": [f"S{1001 + i}" for i in range(N)],
    "Name": [f"{rng.choice(first)} {rng.choice(last)}" for _ in range(N)],
    "Section": rng.choice(list("ABCD"), N),
    "Attendance_Pct": attendance,
    "Study_Hours": study,
})
for subject, shift in offset.items():
    raw = 63 + shift + 9 * ability + 5 * (study - 3) + 0.35 * (attendance - 85) + rng.normal(0, 8, N)
    df[subject] = np.clip(raw, 0, 100).round().astype(float)

# leave some values blank on purpose
for col in list(offset) + ["Attendance_Pct", "Study_Hours"]:
    k = 3 if col in ("Attendance_Pct", "Study_Hours") else 7
    df.loc[rng.choice(N, k, replace=False), col] = np.nan

df.to_csv("students.csv", index=False)
print(f"students.csv written: {df.shape[0]} rows, {df.isna().sum().sum()} blank cells")
