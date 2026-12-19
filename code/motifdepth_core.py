
"""MotifDepth / Temporal Distinguishability Theory (TDT): core exact routines.
All functions are deterministic; no external data are used."""
import numpy as np, itertools, math
from collections import deque
from functools import reduce

# ---------------------------------------------------------------- lag lattice
def gcdlist(S): return reduce(math.gcd, S)

def gauge_pattern(S):
    d = gcdlist(S); return tuple((p // d) % 2 for p in S)

def is_gauge(S, b):
    b = tuple(int(x) % 2 for x in b)
    return b == tuple(0 for _ in S) or b == gauge_pattern(S)

def depth_bfs(S, b, return_walk=False):
    """Shortest closed walk on the Cayley graph Cay(Z, {+-p}) with an odd number
    of steps whose lag carries b_i = 1 (parity-expanded BFS). Positions restricted
    to (-P, P] (Steinitz reordering), so the state space has 4P states."""
    S = list(S); b = [int(x) % 2 for x in b]; P = max(S)
    start = (0, 0); goal = (0, 1)
    prev = {start: None}; q = deque([start])
    while q:
        x, par = q.popleft()
        for i, p in enumerate(S):
            for s in (p, -p):
                y = x + s
                if y <= -P or y > P: continue
                st = (y, par ^ b[i])
                if st in prev: continue
                prev[st] = ((x, par), s)
                if st == goal:
                    if not return_walk:
                        # length
                        L = 0; cur = st
                        while prev[cur] is not None: cur = prev[cur][0]; L += 1
                        return L
                    steps = []; cur = st
                    while prev[cur] is not None:
                        steps.append(prev[cur][1]); cur = prev[cur][0]
                    steps = steps[::-1]
                    return len(steps), steps
                q.append(st)
    return (math.inf, None) if return_walk else math.inf

def depth_ilp(S, b):
    """min ||z||_1 s.t. sum z_i p_i = 0, sum b_i z_i odd, z integer (scipy MILP / HiGHS)."""
    from scipy.optimize import milp, LinearConstraint, Bounds
    r = len(S); B = 4 * max(S) + 2
    # variables: zp (r), zm (r), k (1)
    c = np.r_[np.ones(2 * r), 0.0]
    A1 = np.r_[np.array(S, float), -np.array(S, float), 0.0]
    A2 = np.r_[np.array(b, float), np.array(b, float), -2.0]
    cons = [LinearConstraint(A1[None, :], 0, 0), LinearConstraint(A2[None, :], 1, 1)]
    bounds = Bounds(np.r_[np.zeros(2 * r), -10 * B], np.r_[np.full(2 * r, B), 10 * B])
    res = milp(c, constraints=cons, integrality=np.ones(2 * r + 1), bounds=bounds)
    if res.status != 0: return math.inf
    return int(round(res.fun))

def depth_brute(S, b, box=None):
    """Exhaustive search over z in a box (independent check)."""
    r = len(S); box = box or (2 * max(S))
    best = math.inf
    rng = range(-box, box + 1)
    for z in itertools.product(rng, repeat=r):
        if sum(zi * p for zi, p in zip(z, S)) != 0: continue
        if sum(bi * zi for bi, zi in zip(b, z)) % 2 == 0: continue
        best = min(best, sum(abs(zi) for zi in z))
    return best

def two_lag_formula(p, q, flip):
    """the lattice-depth theorem: flip in {'p','q'}."""
    g = math.gcd(p, q)
    partner = q // g if flip == 'p' else p // g
    return (p + q) // g if partner % 2 == 1 else math.inf

def pairwise_bound(S, b):
    best = math.inf
    for i, j in itertools.combinations(range(len(S)), 2):
        g = math.gcd(S[i], S[j])
        if (b[i] * (S[j] // g) + b[j] * (S[i] // g)) % 2 == 1:
            best = min(best, (S[i] + S[j]) // g)
    return best

# ---------------------------------------------------------------- Wick / hafnian
def hafnian(C):
    """Hafnian of a symmetric matrix by bitmask recursion (sum over perfect matchings)."""
    n = C.shape[0]
    if n % 2: return 0.0
    memo = {}
    def rec(mask):
        if mask == 0: return 1.0
        if mask in memo: return memo[mask]
        i = (mask & -mask).bit_length() - 1
        rest = mask & ~(1 << i); tot = 0.0; m = rest
        while m:
            j = (m & -m).bit_length() - 1; m &= m - 1
            if C[i, j] != 0.0:
                tot += C[i, j] * rec(rest & ~(1 << j))
        memo[mask] = tot; return tot
    return rec((1 << n) - 1)

def gamma_scalar(lagdict):
    """lagdict {k: gamma_k} for k>=1; gamma_0=1; symmetric in k."""
    def g(k):
        k = abs(int(k))
        if k == 0: return 1.0
        return float(lagdict.get(k, 0.0))
    return g

def edge_moment_isotropic(factors, g):
    """E[prod_l E_{i_l j_l}(t_l)] for x with Gamma_k = gamma_k I (channels i.i.d.).
    factors: list of (i, j, t). Factorises over channels into hafnians."""
    bych = {}
    for (i, j, t) in factors:
        bych.setdefault(i, []).append(t); bych.setdefault(j, []).append(t)
    val = 1.0
    for ch, ts in bych.items():
        if len(ts) % 2: return 0.0
        C = np.array([[g(a - b) for b in ts] for a in ts])
        h = hafnian(C)
        if h == 0.0: return 0.0
        val *= h
    return val

def edge_moment_general(factors, Gam):
    """Full Wick sum for matrix lags. Gam: function k -> n x n matrix, Gam(-k)=Gam(k).T,
    Gamma_k[i,j] = E[x_i(t+k) x_j(t)]."""
    vars_ = []
    for (i, j, t) in factors: vars_ += [(i, t), (j, t)]
    n = len(vars_)
    C = np.zeros((n, n))
    for a in range(n):
        for c in range(n):
            (ia, ta), (ic, tc) = vars_[a], vars_[c]
            C[a, c] = Gam(ta - tc)[ia, ic]
    return hafnian(C)

# ---------------------------------------------------------------- motif construction
def walk_times(steps):
    t = [0]
    for s in steps[:-1]: t.append(t[-1] + s)
    return t

def colour_cycle(L, nch=3):
    """Proper edge-colouring of the matching cycle C_L by channels: c_0..c_{L-1}
    with c_l != c_{l+1 mod L}. Requires nch>=3 for odd L, nch>=2 for even L."""
    if L % 2 == 0: c = [l % 2 for l in range(L)]
    else:
        c = [l % 2 for l in range(L - 1)] + [2]
    return c

def cycle_motif(steps, nch=3):
    """Edge factors (i,j,t) realising the closed walk with a proper channel colouring:
    factor l sits at time t_l with channels (c_{l-1}, c_l)."""
    L = len(steps); ts = walk_times(steps); c = colour_cycle(L, nch)
    return [(c[(l - 1) % L], c[l], ts[l]) for l in range(L)]

# ---------------------------------------------------------------- edge observation graph
def odd_girth(adj):
    """Shortest odd closed walk length in a simple graph (adjacency dict of sets) via BFS
    on the bipartite double cover; returns inf if bipartite. Self-loops give 1."""
    best = math.inf
    for u in adj:
        if u in adj[u]: return 1
    nodes = list(adj)
    for s in nodes:
        dist = {(s, 0): 0}; dq = deque([(s, 0)])
        while dq:
            v, par = dq.popleft()
            if dist[(v, par)] >= best: break
            for w in adj[v]:
                st = (w, par ^ 1)
                if st not in dist:
                    dist[st] = dist[(v, par)] + 1
                    if st == (s, 1): best = min(best, dist[st])
                    dq.append(st)
    return best

def depth_observed(ell, adj):
    """Theorem (edge-observation parity): D_G = min{L >= ell : G has a closed walk of length L}."""
    if not any(len(v) for v in adj.values()): return math.inf
    og = odd_girth(adj)
    if ell % 2 == 0 or og <= ell: return ell
    return ell + 1
