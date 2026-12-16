
"""
Χρήση:
python main.py
python main.py --n 20000
"""

import argparse
import time

from Trees.kd import KDTree
from Trees.range import RangeTree

# Όταν υλοποιηθούν τα δέντρα, προσθέτουμε τα αντίστοιχα imports:
# from Trees.quad import QuadTree
# from Trees.rtree import RTree

from common_functions import load_items, ask_bounds


# Αντιστοίχιση επιλογών με τις δομές δεδομένων
TREES = {
    "1": ("k-d Tree", KDTree),
    "2": ("4D Quad Tree", None),
    "3": ("Range Tree", RangeTree),
    "4": ("R-Tree", None)
}


def choose_tree():
    print("\n====================================")
    print(" MULTI-DIMENSIONAL DATA INDEXING")
    print("====================================")

    print("\nΕπίλεξε δομή δεδομένων:\n")
    print("1. k-d Tree")
    print("2. 4D Quad Tree")
    print("3. Range Tree")
    print("4. R-Tree")

    while True:
        choice = input("\nΔώσε επιλογή (1-4): ").strip()

        if choice not in TREES:
            print("Μη έγκυρη επιλογή. Προσπάθησε ξανά.")
            continue

        tree_name, TreeClass = TREES[choice]



        return tree_name, TreeClass


def main():

    # Επιλογή δέντρου
    tree_name, TreeClass = choose_tree()

    # Επιλογή πλήθους γραμμών από το Terminal
    p = argparse.ArgumentParser()
    p.add_argument("--n", type=int, default=None)
    args = p.parse_args()

    # Φόρτωση δεδομένων
    items = load_items(n=args.n)

    print(f"\nΦορτώθηκαν {len(items):,} κριτικές.")

    # Δημιουργία δέντρου με 4 διαστάσεις
    tree = TreeClass(k=4)

    # Κατασκευή δέντρου και μέτρηση χρόνου
    t0 = time.perf_counter()
    tree.build(items)

    build_time = time.perf_counter() - t0

    print(
        f"\n{tree_name}: build {len(items):,} σημείων "
        f"σε {build_time:.2f} s"
    )

    # Εισαγωγή ορίων από τον χρήστη
    print("\n========== ΟΡΙΑ ΑΝΑΖΗΤΗΣΗΣ ==========")

    lo, hi = ask_bounds(items)

    # Εκτέλεση range query
    t0 = time.perf_counter()
    result = tree.range_query(lo, hi)

    query_time = (time.perf_counter() - t0) * 1000

    print("\n========== ΑΠΟΤΕΛΕΣΜΑΤΑ ==========")
    print(f"Δέντρο: {tree_name}")
    print(f"Αποτελέσματα: {len(result):,}")
    print(f"Χρόνος κατασκευής: {build_time:.2f} s")
    print(f"Χρόνος αναζήτησης: {query_time:.2f} ms")

    # Επόμενο βήμα:
    # result (Id) -> MinHash/LSH -> οι N πιο όμοιες κριτικές


if __name__ == "__main__":
    main()
