"""Έλεγχοι ορθότητας του k-d tree έναντι brute force (τυχαία δεδομένα με πολλά διπλότυπα)."""
import math
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from Trees.kd import KDTree


def rand_point():
    return (random.randint(1, 5), random.randint(0, 200),
            random.randint(0, 20), random.randint(0, 30))


def brute_range(items, lo, hi):
    return sorted(i for p, i in items if all(lo[d] <= p[d] <= hi[d] for d in range(4)))


def main():
    random.seed(1)
    items = [(rand_point(), i) for i in range(3000)]
    tree = KDTree(4)
    tree.build(items[:2000])
    for p, i in items[2000:]:
        tree.insert(p, i)
    assert len(tree) == 3000

    def check_ranges():
        for _ in range(200):
            a, b = rand_point(), rand_point()
            lo = tuple(min(x, y) for x, y in zip(a, b))
            hi = tuple(max(x, y) for x, y in zip(a, b))
            got = sorted(i for _, i in tree.range_query(lo, hi))
            assert got == brute_range(items, lo, hi), (lo, hi)

    check_ranges()
    print("range query OK (build + insert)")

    # kNN: συγκρίνουμε τις αποστάσεις (οι ισοπαλίες μπορεί να δώσουν άλλα id)
    for _ in range(100):
        q = rand_point()
        got = [round(d, 9) for d, _, _ in tree.knn(q, 5)]
        exp = sorted(round(math.dist(q, p), 9) for p, _ in items)[:5]
        assert got == exp
    print("kNN OK")

    # διαγραφές
    random.shuffle(items)
    removed, items = items[:1200], items[1200:]
    for p, i in removed:
        assert tree.delete(p, i)
    assert not tree.delete(*removed[0])
    assert len(tree) == len(items) == 1800
    check_ranges()
    print("delete OK")

    # ενημερώσεις
    for idx in range(300):
        p, i = items[idx]
        newp = rand_point()
        assert tree.update(p, newp, i)
        items[idx] = (newp, i)
    check_ranges()
    print("update OK")

    # το παράδειγμα της εκφώνησης
    lo = (4, 1199145600, 10, 0)       # Score>=4, Time>=2008-01-01, Num>=10
    hi = (5, 1356998399, math.inf, 30)  # Time<=2012-12-31, Den<=30
    print("example query ->", len(tree.range_query(lo, hi)), "results (ok, τυχαία δεδομένα)")
    print("ALL TESTS PASSED, height =", tree.height())


if __name__ == "__main__":
    main()