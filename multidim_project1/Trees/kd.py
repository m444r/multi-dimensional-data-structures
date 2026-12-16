"""
k-d Tree για k <= 4 διαστάσεις (Score, Time, HelpfulnessNumerator, HelpfulnessDenominator).

Συμβάσεις:
  * Κάθε σημείο είναι tuple αριθμών, π.χ. (score, time, h_num, h_den).
  * Κάθε σημείο συνοδεύεται από ένα `id` (το Id της αξιολόγησης) -> μοναδικό κλειδί.
  * Σε κάθε κόμβο με άξονα d:  αριστερά  coord[d] <  κόμβου
                                 δεξιά    coord[d] >= κόμβου
    (τα ίσα πάνε δεξιά - χρειάζεται επειδή το Score έχει πολλές επαναλαμβανόμενες τιμές).

Λειτουργίες:  build, insert, delete, update, range_query, knn
"""
import heapq
import math


class KDNode:
    __slots__ = ("point", "id", "axis", "left", "right")

    def __init__(self, point, id_, axis):
        self.point = point
        self.id = id_
        self.axis = axis
        self.left = None
        self.right = None


class KDTree:
    def __init__(self, k=4):
        self.k = k
        self.root = None
        self.size = 0

    # ------------------------------------------------------------------ BUILD
    def build(self, items):
        """items: λίστα από (point, id). Φτιάχνει ισορροπημένο δέντρο, O(n log^2 n)
        (με sort σε κάθε επίπεδο). Το ύψος είναι ~log2(n)."""
        self.size = len(items)
        self.root = self._build(list(items), 0)

    def _build(self, items, depth):
        if not items:
            return None
        axis = depth % self.k
        items.sort(key=lambda it: it[0][axis])
        mid = len(items) // 2
        # Ώστε τα ίσα της διαμέσου να πάνε δεξιά, πάμε στο πρώτο στοιχείο με την ίδια τιμή
        while mid > 0 and items[mid - 1][0][axis] == items[mid][0][axis]:
            mid -= 1
        point, id_ = items[mid]
        node = KDNode(point, id_, axis)
        node.left = self._build(items[:mid], depth + 1)
        node.right = self._build(items[mid + 1:], depth + 1)
        return node

    # ----------------------------------------------------------------- INSERT
    def insert(self, point, id_):
        """Μέσος χρόνος O(log n) (O(n) στη χειρότερη περίπτωση αν το δέντρο εκφυλιστεί)."""
        if self.root is None:
            self.root = KDNode(point, id_, 0)
            self.size = 1
            return
        node = self.root
        while True:
            if point[node.axis] < node.point[node.axis]:
                if node.left is None:
                    node.left = KDNode(point, id_, (node.axis + 1) % self.k)
                    break
                node = node.left
            else:
                if node.right is None:
                    node.right = KDNode(point, id_, (node.axis + 1) % self.k)
                    break
                node = node.right
        self.size += 1

    # ----------------------------------------------------------------- DELETE
    def delete(self, point, id_):
        """Διαγράφει το σημείο με το συγκεκριμένο id. Επιστρέφει True αν βρέθηκε."""
        found = [False]
        self.root = self._delete(self.root, point, id_, found)
        if found[0]:
            self.size -= 1
        return found[0]

    def _delete(self, node, point, id_, found):
        if node is None:
            return None
        if node.id == id_:
            found[0] = True
            if node.right is not None:
                # αντικατάσταση με το ελάχιστο του δεξιού υποδέντρου στον άξονα του κόμβου
                m = self._find_min(node.right, node.axis)
                node.point, node.id = m.point, m.id
                node.right = self._delete(node.right, m.point, m.id, [False])
            elif node.left is not None:
                # δεξιά κενό: παίρνουμε το ελάχιστο του αριστερού και το αριστερό γίνεται δεξί
                m = self._find_min(node.left, node.axis)
                node.point, node.id = m.point, m.id
                node.right = self._delete(node.left, m.point, m.id, [False])
                node.left = None
            else:
                return None
            return node
        if point[node.axis] < node.point[node.axis]:
            node.left = self._delete(node.left, point, id_, found)
        else:
            node.right = self._delete(node.right, point, id_, found)
        return node

    def _find_min(self, node, d):
        """Κόμβος με ελάχιστη τιμή στον άξονα d μέσα στο υποδέντρο."""
        if node is None:
            return None
        if node.axis == d:
            # αριστερά < κόμβου <= δεξιά, άρα το ελάχιστο είναι αριστερά (ή ο ίδιος ο κόμβος)
            return self._find_min(node.left, d) if node.left is not None else node
        best = node
        for child in (node.left, node.right):
            c = self._find_min(child, d)
            if c is not None and c.point[d] < best.point[d]:
                best = c
        return best

    # ----------------------------------------------------------------- UPDATE
    def update(self, old_point, new_point, id_):
        """Αλλαγή συντεταγμένων = διαγραφή + εισαγωγή."""
        if not self.delete(old_point, id_):
            return False
        self.insert(new_point, id_)
        return True

    # ------------------------------------------------------------ RANGE QUERY
    def range_query(self, lo, hi):
        """Επιστρέφει [(point, id), ...] με lo[d] <= point[d] <= hi[d] για κάθε d.
        Για «χωρίς όριο» χρησιμοποίησε -math.inf / math.inf.
        Κόστος: O(n^(1-1/k) + m) στη χειρότερη περίπτωση."""
        out = []
        stack = [self.root]
        while stack:
            node = stack.pop()
            if node is None:
                continue
            p = node.point
            if all(lo[d] <= p[d] <= hi[d] for d in range(self.k)):
                out.append((p, node.id))
            a = node.axis
            if lo[a] < p[a]:
                stack.append(node.left)
            if hi[a] >= p[a]:
                stack.append(node.right)
        return out

    # -------------------------------------------------------------------- kNN
    def knn(self, query, n, weights=None):
        """n πλησιέστεροι γείτονες (Ευκλείδεια απόσταση, προαιρετικά με βάρη ανά διάσταση).
        Επιστρέφει [(dist, point, id), ...] σε αύξουσα απόσταση."""
        w = weights or (1.0,) * self.k
        heap = []  # max-heap μέσω αρνητικών αποστάσεων: (-dist2, counter, point, id)
        counter = 0

        def d2(p):
            return sum(w[i] * (p[i] - query[i]) ** 2 for i in range(self.k))

        def visit(node):
            nonlocal counter
            if node is None:
                return
            dist = d2(node.point)
            counter += 1
            if len(heap) < n:
                heapq.heappush(heap, (-dist, counter, node.point, node.id))
            elif dist < -heap[0][0]:
                heapq.heapreplace(heap, (-dist, counter, node.point, node.id))
            a = node.axis
            diff = query[a] - node.point[a]
            near, far = (node.left, node.right) if diff < 0 else (node.right, node.left)
            visit(near)
            # επισκεπτόμαστε το «μακρινό» υποδέντρο μόνο αν ο διαχωριστικός υπερεπίπεδος
            # άξονας είναι πιο κοντά από τον n-οστό καλύτερο μέχρι τώρα
            if len(heap) < n or w[a] * diff * diff < -heap[0][0]:
                visit(far)

        visit(self.root)
        res = sorted(((-d, p, i) for d, _, p, i in heap), key=lambda t: t[0])
        return [(math.sqrt(d), p, i) for d, p, i in res]

    # ------------------------------------------------------------------ extra
    def height(self):
        def h(node):
            return 0 if node is None else 1 + max(h(node.left), h(node.right))
        return h(self.root)

    def __len__(self):
        return self.size
