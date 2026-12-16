"""Κοινές βοηθητικές συναρτήσεις: φόρτωση δεδομένων και είσοδος ορίων από τον χρήστη."""
import math
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

CSV = Path(__file__).resolve().parent / "data" / "Reviews_Clean.csv"
DIMS = ["Score", "Time", "HelpfulnessNumerator", "HelpfulnessDenominator"]
INF = math.inf

print("Αρχείο που διαβάζεται:", CSV)
print("Υπάρχει το αρχείο;", CSV.exists())

def load_items(csv=CSV, n=None):
    """Επιστρέφει [(point, id), ...]. point = (Score, Time, Num, Den). n = μέγιστο πλήθος γραμμών."""
    df = pd.read_csv(csv, usecols=["Id"] + DIMS, nrows=n)
    return [(tuple(map(int, r[1:])), int(r[0])) for r in df[["Id"] + DIMS].itertuples(index=False)]


def year_of(ts):
    return datetime.fromtimestamp(ts, timezone.utc).year


def year_start(y):
    return int(datetime(y, 1, 1, tzinfo=timezone.utc).timestamp())


def year_end(y):
    return year_start(y + 1) - 1          # 31/12 23:59:59 του έτους y


def limits(items):
    """Ελάχιστη/μέγιστη τιμή κάθε διάστασης στα δεδομένα (το Time σε έτη)."""
    pts = [p for p, _ in items]
    mins = [min(p[d] for p in pts) for d in range(4)]
    maxs = [max(p[d] for p in pts) for d in range(4)]
    mins[1], maxs[1] = year_of(mins[1]), year_of(maxs[1])
    return mins, maxs


def _ask(label, a, b, default, floor):
    """Ακέραιος μέσα στο [max(a, floor), b]. Enter = χωρίς όριο (default)."""
    low = max(a, floor)
    while True:
        s = input(f"  {label} ({a} - {b}) [Enter = χωρίς όριο]: ").strip()
        if not s:
            return default
        try:
            v = int(s)
        except ValueError:
            print("   Δώσε ακέραιο αριθμό.")
            continue
        if not low <= v <= b:
            print(f"   Επιτρεπτές τιμές: {low} - {b}.")
            continue
        return v


def ask_bounds(items):
    """Ρωτά κάτω/πάνω όριο για κάθε διάσταση. Επιστρέφει (lo, hi) για το range_query."""
    mins, maxs = limits(items)
    lo, hi = [], []
    for d, name in enumerate(DIMS):
        a, b = mins[d], maxs[d]
        unit = "έτος" if name == "Time" else ""
        l = _ask(f"{name} ελάχιστο {unit}".strip(), a, b, -INF, a)
        h = _ask(f"{name} μέγιστο {unit}".strip(), a, b, INF, a if l == -INF else l)
        if name == "Time":      # έτος -> Unix time (αρχή του έτους / τέλος του έτους)
            l = l if l == -INF else year_start(l)
            h = h if h == INF else year_end(h)
        lo.append(l)
        hi.append(h)
    return tuple(lo), tuple(hi)


def example_bounds():
    """Το παράδειγμα της εκφώνησης."""
    return (4, year_start(2008), 10, 0), (5, year_end(2012), INF, 30)