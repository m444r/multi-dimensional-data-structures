"""
Range Tree για k <= 4 διαστάσεις (Score, Time, HelpfulnessNumerator, HelpfulnessDenominator).

Ιδέα (πολυεπίπεδο range tree):
  * Επίπεδο 1: τα σημεία ταξινομούνται κατά d1 και χτίζεται ισορροπημένο δυαδικό δέντρο
    πάνω στις θέσεις της ταξινομημένης λίστας.
  * ΚΑΘΕ κόμβος του δέντρου κρατάει ένα δεύτερο range tree (επίπεδο 2) με τα σημεία του
    υποδέντρου του, ταξινομημένα κατά d2. Κάθε κόμβος του επιπέδου 2 κρατάει επίπεδο 3, κ.ο.κ.
  * Στο τελευταίο επίπεδο υπάρχει απλώς ταξινομημένη λίστα -> δυαδική αναζήτηση (bisect).
  * Ένα range query στη d1 «σπάει» το διάστημα [lo, hi] σε O(log n) κόμβους (canonical nodes)
    που καλύπτονται ολόκληροι. Για καθένα ρωτάμε το δέντρο της επόμενης διάστασης.

Πολυπλοκότητες (n σημεία, k διαστάσεις, m αποτελέσματα):
  Build:  O(n log^(k-1) n)      Μνήμη: O(n log^(k-1) n)      Query: O(log^k n + m)

Το range tree είναι ΣΤΑΤΙΚΗ δομή. Για insert/delete/update χρησιμοποιούμε την κλασική λύση:
  * insert  -> το σημείο μπαίνει σε μικρό buffer (σαρώνεται γραμμικά στα ερωτήματα)
  * delete  -> «ταφόπλακα» (tombstone) αν το σημείο είναι στο δέντρο, αλλιώς αφαίρεση από το buffer
  * update  -> delete + insert
  * όταν το buffer/οι ταφόπλακες ξεπεράσουν ένα όριο, γίνεται ολική ανακατασκευή (rebuild).
"""
from bisect import bisect_left, bisect_right

LEAF_SIZE = 8  # κόμβοι με <= LEAF_SIZE σημεία δεν παίρνουν δικό τους υποδέντρο (σαρώνονται)


class _Level:
    """Range tree για τις διαστάσεις dim, dim+1, ..., k-1."""

    def __init__(self, items, dim, k):
        self.dim = dim
        self.k = k
        self.items = sorted(items, key=lambda it: it[0][dim])   # [(point, id), ...]
        self.keys = [it[0][dim] for it in self.items]
        self.root = None
        if dim < k - 1 and self.items:
            self.root = self._build(0, len(self.items))

    def _build(self, l, r):
        """Κόμβος = [l, r, assoc, left, right] πάνω στις θέσεις l..r-1 της ταξινομημένης λίστας."""
        if r - l <= LEAF_SIZE:
            return [l, r, None, None, None]          # μικρός κόμβος: θα σαρωθεί
        assoc = _Level(self.items[l:r], self.dim + 1, self.k)
        m = (l + r) // 2
        return [l, r, assoc, self._build(l, m), self._build(m, r)]

    # ---------------------------------------------------------------- query
    def query(self, lo, hi, out):
        i = bisect_left(self.keys, lo[self.dim])
        j = bisect_right(self.keys, hi[self.dim])
        if i >= j:
            return
        if self.dim == self.k - 1:                    # τελευταία διάσταση: ολόκληρο το κομμάτι
            out.extend(self.items[i:j])
            return
        self._collect(self.root, i, j, lo, hi, out)

    def _collect(self, node, i, j, lo, hi, out):
        l, r, assoc, left, right = node
        if r <= i or l >= j:
            return                                    # εκτός διαστήματος
        if assoc is None:                             # μικρός κόμβος: έλεγχος με το χέρι
            for p, id_ in self.items[max(l, i):min(r, j)]:
                if all(lo[d] <= p[d] <= hi[d] for d in range(self.dim + 1, self.k)):
                    out.append((p, id_))
            return
        if i <= l and r <= j:                         # canonical node: ολόκληρος μέσα
            assoc.query(lo, hi, out)
            return
        self._collect(left, i, j, lo, hi, out)
        self._collect(right, i, j, lo, hi, out)


class RangeTree:
    def __init__(self, k=4, rebuild_fraction=0.10):
        self.k = k
        self.rebuild_fraction = rebuild_fraction
        self._tree = None
        self._tree_pts = {}      # id -> point, για όσα είναι μέσα στο δέντρο
        self._dead = set()       # ids του δέντρου που έχουν διαγραφεί (tombstones)
        self._buffer = {}        # id -> point, για νέες εισαγωγές

    # ---------------------------------------------------------------- build
    def build(self, items):
        """items: λίστα από (point, id)."""
        items = list(items)
        self._tree_pts = {i: p for p, i in items}
        self._dead = set()
        self._buffer = {}
        self._tree = _Level(items, 0, self.k) if items else None

    def rebuild(self):
        self.build([(p, i) for i, p in self._alive_items()])

    def _alive_items(self):
        for i, p in self._tree_pts.items():
            if i not in self._dead:
                yield i, p
        yield from self._buffer.items()

    # ------------------------------------------------------- insert/delete/update
    def insert(self, point, id_):
        self._buffer[id_] = point
        self._maybe_rebuild()

    def delete(self, point, id_):
        if id_ in self._buffer:
            del self._buffer[id_]
            return True
        if id_ in self._tree_pts and id_ not in self._dead:
            self._dead.add(id_)
            self._maybe_rebuild()
            return True
        return False

    def update(self, old_point, new_point, id_):
        if not self.delete(old_point, id_):
            return False
        self.insert(new_point, id_)
        return True

    def _maybe_rebuild(self):
        limit = max(64, int(self.rebuild_fraction * max(1, len(self._tree_pts))))
        if len(self._buffer) + len(self._dead) > limit:
            self.rebuild()

    # ---------------------------------------------------------------- query
    def range_query(self, lo, hi):
        """[(point, id), ...] με lo[d] <= point[d] <= hi[d] για κάθε d."""
        out = []
        if self._tree is not None:
            self._tree.query(lo, hi, out)
            if self._dead:
                out = [(p, i) for p, i in out if i not in self._dead]
        for i, p in self._buffer.items():
            if all(lo[d] <= p[d] <= hi[d] for d in range(self.k)):
                out.append((p, i))
        return out

    def __len__(self):
        return len(self._tree_pts) - len(self._dead) + len(self._buffer)
