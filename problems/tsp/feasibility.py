import numpy as np

from problems.tsp.operators import canonical, feasible


class PathForest:
    def __init__(self, n):
        self.parent = list(range(n))
        self.adj = [[] for _ in range(n)]
        self.count = 0

    def root(self, i):
        while self.parent[i] != i:
            self.parent[i] = self.parent[self.parent[i]]
            i = self.parent[i]
        return i

    def join(self, i, j):
        a, b = self.root(i), self.root(j)
        if len(self.adj[i]) == 2 or len(self.adj[j]) == 2 or a == b:
            return False
        self.adj[i].append(j)
        self.adj[j].append(i)
        self.parent[a] = b
        self.count += 1
        return True

    def complete(self, pairs, scores):
        if not np.isfinite(scores).all():
            raise ValueError("nonfinite edge scores")
        order = np.lexsort((pairs[:, 1], pairs[:, 0], -np.asarray(scores)))
        added = []
        for i, j in pairs[order].tolist():
            if self.join(i, j):
                added.append((i, j))
            if self.count == len(self.adj) - 1:
                break
        ends = [i for i, links in enumerate(self.adj) if len(links) == 1]
        if len(ends) != 2 or self.count != len(self.adj) - 1:
            raise RuntimeError("incomplete spanning path")
        i, j = ends
        if j in self.adj[i] or not ((pairs == ends).all(axis=1)).any():
            raise RuntimeError("ineligible closing edge")
        self.adj[i].append(j)
        self.adj[j].append(i)
        walk = [0]
        previous = -1
        for _ in range(len(self.adj) - 1):
            a, b = self.adj[walk[-1]]
            nxt = b if a == previous else a
            previous = walk[-1]
            walk.append(nxt)
        tour = canonical(walk)
        if not feasible(tour) or 0 not in self.adj[walk[-1]]:
            raise RuntimeError("invalid cycle")
        return tour, added + [(i, j)]


def global_decode(logits):
    """Form one canonical tour [N] from dense logits [N,N] using degree limits, DSU and explicit closure."""
    n = len(logits)
    pairs = np.stack(np.triu_indices(n, 1), axis=1)
    return PathForest(n).complete(pairs, logits[pairs[:, 0], pairs[:, 1]])[0]
