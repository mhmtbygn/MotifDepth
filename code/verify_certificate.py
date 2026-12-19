"""Independent verifier for MotifDepth certificates (format 1). Uses only the Python standard library
(fractions, itertools, math, json, gzip, random) and scipy for the t distribution. It does not import any MotifDepth
module: every claim is re-derived from the certificate fields.

Each certificate receives one of three states:
  FULLY_VERIFIED       every field was re-derived and agrees;
  PARTIALLY_VERIFIED   every check that could be run agrees, but some fields could not be re-derived (listed);
  VERIFICATION_FAILED  at least one field disagrees with its re-derivation, or a required field is missing.
Fields that no check covers are reported and lead to PARTIALLY_VERIFIED, so an added or altered field is never
passed silently.

Usage: python verify_certificate.py cert.json [cert2.json.gz ...]
Exit code 0: all FULLY_VERIFIED; 2: some PARTIALLY_VERIFIED and none failed; 1: some VERIFICATION_FAILED.
"""
import json, sys, math, itertools, gzip, random
from fractions import Fraction

FULL, PARTIAL, FAILED = "FULLY_VERIFIED", "PARTIALLY_VERIFIED", "VERIFICATION_FAILED"
DESC_DIAG = "E[prod_k E_00(t_k)]: squared channel-0 signal at the walk positions (the projected matrix statistic with w_k = e_1)"
DESC_COL = "E[prod_l E_{c(l-1) c(l)}(t_l)]: proper colouring of the cycle, distinct channels per colour"
GAUGE_FUNCTION = "s(t) = (-1)^floor(t/d)"
CLAIM_ID = "b = 0: A and B have the same lag covariances, so every edge moment agrees"
CLAIM_GAUGE = "b_i = (p_i/d) mod 2 for every lag, so x -> s(t)x(t) maps A to B and leaves every edge unchanged"
MAX_EXACT_VARS = 40          # exact hafnian on at most 40 variables (depth 20)

class Report:
    def __init__(self): self.items = []; self.covered = set(); self.unverified = []
    def check(self, name, ok, msg, fields=()):
        self.items.append((name, "ok" if ok else "FAIL", msg)); self.covered.update(fields)
    def skip(self, name, msg, fields=()):
        self.items.append((name, "not re-derived", msg)); self.unverified.extend(fields); self.covered.update(fields)
    def state(self):
        if any(s == "FAIL" for _, s, _ in self.items): return FAILED
        return PARTIAL if self.unverified else FULL

def _rel_close(a, b, tol):
    """Relative agreement (p values included: no absolute floor, so small p values are compared to full precision)."""
    return abs(a - b) <= tol * max(abs(a), abs(b)) + 1e-300

def digest(obj):
    """SHA-256 of the canonical JSON form of an evidence object (block means)."""
    import hashlib
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(",", ":")).encode()).hexdigest()

def _gcd(xs):
    g = 0
    for x in xs: g = math.gcd(g, x)
    return g

# ----------------------------------------------------------------------------------- oracle part
def check_gauge(c, R):
    S, b = c["S"], [int(x) % 2 for x in c["b"]]
    d = _gcd(S); pattern = [(p // d) % 2 for p in S]
    identical = all(x == 0 for x in b); is_g = identical or b == pattern
    ok = (d == c["gcd"] and pattern == c.get("gauge_pattern") and identical == c.get("identical") and is_g == c["gauge"])
    R.check("gauge test", ok, f"gcd {d}; gauge pattern {pattern}; b {b}; identical {identical}; gauge {is_g} "
            f"(certificate: gcd {c['gcd']}, pattern {c.get('gauge_pattern')}, identical {c.get('identical')}, gauge {c['gauge']})",
            fields=("version", "S", "b", "gcd", "gauge_pattern", "identical", "gauge"))
    if c["gauge"] and ok:
        if identical:
            ok2 = c.get("depth") == "inf" and c.get("case") == "identical" and c.get("claim") == CLAIM_ID
        else:
            ok2 = (c.get("depth") == "inf" and c.get("case") == "temporal gauge" and c.get("gauge_function") == GAUGE_FUNCTION
                   and c.get("claim") == CLAIM_GAUGE)
            # the gauge transform s(t) maps the lag-k covariance to (-1)^(k/d) Gamma_k: check it equals the flip pattern
            ok2 = ok2 and all(((p // d) % 2) == bi for p, bi in zip(S, b))
        R.check("infinite depth", ok2, "identical systems" if identical else "temporal gauge with period d",
                fields=("depth", "case", "claim") if identical else ("depth", "case", "claim", "gauge_function"))

def check_walk(c, R):
    S, b, z, w, pos = c["S"], c["b"], c["z"], c["walk"], c["positions"]
    rel = sum(zi * p for zi, p in zip(z, S)) == 0
    witness = sum(bi * zi for bi, zi in zip(b, z))
    par = witness % 2 == 1 and witness == c["parity"]
    norm = sum(abs(x) for x in z) == c["depth"] == len(w)
    cnt = [0] * len(S); okstep = all(abs(s) in S for s in w)
    if okstep:
        for s in w: cnt[S.index(abs(s))] += 1 if s > 0 else -1
    same = okstep and cnt == list(z)
    p = [0]
    for s in w[:-1]: p.append(p[-1] + s)
    closed = sum(w) == 0; distinct = len(set(p)) == len(p) and p == list(pos)
    ok = rel and par and norm and same and closed and distinct
    R.check("walk and parity", ok, f"relation {rel}, parity witness {witness} odd and equal to certificate ({c['parity']}) {par}, "
            f"|z|_1 = depth = walk length {norm}, walk realises z {same}, closed {closed}, distinct positions {distinct}",
            fields=("z", "walk", "positions", "parity", "depth"))

def check_lower_bound(c, R):
    """No lattice vector of L1 norm < depth has odd parity (exhaustive, independent of BFS/ILP)."""
    S, b, L = c["S"], c["b"], c["depth"]; r = len(S); bad = []; count = [0]
    def rec(i, z, rem, s):
        if i == r:
            if s == 0 and any(z):
                count[0] += 1
                if sum(bi * zi for bi, zi in zip(b, z)) % 2 == 1: bad.append(tuple(z))
            return
        for v in range(-rem, rem + 1): rec(i + 1, z + [v], rem - abs(v), s + v * S[i])
    rec(0, [], L - 1, 0)
    R.check("lower bound", not bad, f"{count[0]} non-zero lattice vectors of norm < {L}; with odd parity: {len(bad)}")

def _hafnian(C):
    n = len(C)
    if n % 2: return Fraction(0)
    memo = {}
    def rec(mask):
        if mask == 0: return Fraction(1)
        if mask in memo: return memo[mask]
        i = (mask & -mask).bit_length() - 1; rest = mask & ~(1 << i); tot = Fraction(0); m = rest
        while m:
            j = (m & -m).bit_length() - 1; m &= m - 1
            if C[i][j] != 0: tot += C[i][j] * rec(rest & ~(1 << j))
        memo[mask] = tot; return tot
    return rec((1 << n) - 1)

def check_moments(c, R):
    """Factors of both separating moments are re-derived from the walk: the single-channel moment has one squared
    channel-0 edge at every position; the coloured cycle has factor l at position t_l joining the colours of steps
    l-1 and l, with consecutive colours different (a proper edge colouring of the cycle, at most three colours)."""
    pos, L = c["positions"], c["depth"]
    sm, em = c["separating_moment"], c["estimation_motif"]
    ok1 = sm["edges"] == [[0, 0, t] for t in pos] and sm.get("description") == DESC_DIAG
    fac = em["edges"]; ok2 = len(fac) == L and em.get("description") == DESC_COL
    if ok2:
        cols = [f[1] for f in fac]
        ok2 = (all(fac[l][2] == pos[l] for l in range(L)) and all(fac[l][0] == cols[(l - 1) % L] for l in range(L))
               and all(cols[l] != cols[(l + 1) % L] for l in range(L)) and set(cols) <= {0, 1, 2}
               and (len(set(cols)) == 2 if L % 2 == 0 else len(set(cols)) == 3))
    R.check("separating moments", ok1 and ok2, f"single-channel factors {ok1}; coloured-cycle factors form a proper colouring {ok2}",
            fields=("separating_moment", "estimation_motif"))

def check_exact_difference(c, R):
    if "magnitudes" not in c:
        if "exact_difference_abs" in c.get("separating_moment", {}) or "exact_difference_abs" in c.get("estimation_motif", {}):
            R.check("exact difference", False, "exact difference given without magnitudes")
        else: R.skip("exact difference", "no magnitudes given", fields=("exact difference",))
        return
    if 2 * c["depth"] > MAX_EXACT_VARS:
        R.skip("exact difference", f"depth {c['depth']} > {MAX_EXACT_VARS // 2}: exact hafnian not evaluated",
               fields=("magnitudes", "separating_moment.exact_difference_abs", "estimation_motif.exact_difference_abs"))
        return
    g = {int(k): Fraction(v) for k, v in c["magnitudes"].items()}
    okkeys = sorted(g) == sorted(c["S"])
    gB = {p: v * (-1) ** c["b"][c["S"].index(p)] for p, v in g.items()} if okkeys else g
    def cov(gg, k): return Fraction(1) if k == 0 else gg.get(abs(k), Fraction(0))
    var = [t for t in c["positions"] for _ in (0, 1)]
    mA = _hafnian([[cov(g, a - b_) for b_ in var] for a in var]); mB = _hafnian([[cov(gB, a - b_) for b_ in var] for a in var])
    d1 = abs(mA - mB); c1 = Fraction(c["separating_moment"]["exact_difference_abs"])
    fac = c["estimation_motif"]["edges"]
    var2 = [v for e in fac for v in ((e[0], e[2]), (e[1], e[2]))]
    def cv(gg, a, b_): return Fraction(0) if a[0] != b_[0] else cov(gg, a[1] - b_[1])
    cA = _hafnian([[cv(g, a, b_) for b_ in var2] for a in var2]); cB = _hafnian([[cv(gB, a, b_) for b_ in var2] for a in var2])
    d2 = abs(cA - cB); c2 = Fraction(c["estimation_motif"]["exact_difference_abs"])
    ok = okkeys and d1 == c1 and d2 == c2 and d1 != 0
    R.check("exact difference", ok, f"single-channel |E_A - E_B| = {d1} (certificate {c1}); coloured cycle {d2} (certificate {c2})",
            fields=("magnitudes", "separating_moment.exact_difference_abs", "estimation_motif.exact_difference_abs"))

# ----------------------------------------------------------------------------------- statistics
def _welch(A, B):
    from scipy.stats import t as tdist
    nA, nB = len(A), len(B); mA, mB = sum(A) / nA, sum(B) / nB
    vA = sum((x - mA) ** 2 for x in A) / (nA - 1); vB = sum((x - mB) ** 2 for x in B) / (nB - 1)
    sA, sB = vA / nA, vB / nB; se = math.sqrt(sA + sB) + 1e-300; t = (mA - mB) / se
    df = (sA + sB) ** 2 / (sA ** 2 / (nA - 1) + sB ** 2 / (nB - 1) + 1e-300); p = 2 * tdist.sf(abs(t), max(df, 1.0))
    d = (mA - mB) / math.sqrt(0.5 * (vA + vB) + 1e-300)
    sd = math.sqrt(0.5 * (vA + vB))
    if sd <= 1e-9 * (max(abs(mA), abs(mB)) + sd): t, p, d = 0.0, 1.0, 0.0      # constant feature: no information
    return t, df, p, d

def _bootstrap(A, B, n_boot, seed):
    rnd = random.Random(seed); nA, nB = len(A), len(B); est = sum(A) / nA - sum(B) / nB; reps = []
    for _ in range(n_boot):
        a = [A[rnd.randrange(nA)] for _ in range(nA)]; bb = [B[rnd.randrange(nB)] for _ in range(nB)]
        reps.append(sum(a) / nA - sum(bb) / nB)
    reps.sort(); lo = reps[int(math.floor(0.025 * n_boot))]; hi = reps[int(math.ceil(0.975 * n_boot)) - 1]
    m = sum(reps) / n_boot; se = math.sqrt(sum((r - m) ** 2 for r in reps) / (n_boot - 1))
    return est, lo, hi, se

def check_estimation(c, R):
    if "estimation" not in c: return
    e = c["estimation"]; A, B = e["block_means_A"], e["block_means_B"]
    dg = digest(dict(A=A, B=B))
    R.check("evidence digest", dg == e.get("evidence_sha256"), f"SHA-256 of the block means {dg[:16]}... (certificate {str(e.get('evidence_sha256'))[:16]}...)",
            fields=("estimation.evidence_sha256",))
    t, df, p, d = _welch(A, B); k = e["n_candidates"]; pb = min(1.0, p * k)
    ok = (isinstance(k, int) and k >= 1 and _rel_close(t, e["welch_t"], 1e-9) and _rel_close(df, e["welch_df"], 1e-9)
          and _rel_close(p, e["p_raw"], 1e-6) and _rel_close(pb, e["p_bonferroni"], 1e-6) and _rel_close(d, e["effect_d"], 1e-9))
    R.check("estimation test", ok, f"Welch t {t:.6g} (certificate {e['welch_t']:.6g}), df {df:.6g} ({e['welch_df']:.6g}), raw p {p:.4g} "
            f"({e['p_raw']:.4g}), Bonferroni p {pb:.4g} x {k} ({e['p_bonferroni']:.4g}), effect d {d:.6g} ({e['effect_d']:.6g})",
            fields=("estimation.block_means_A", "estimation.block_means_B", "estimation.welch_t",
                    "estimation.welch_df", "estimation.p_raw", "estimation.p_bonferroni", "estimation.effect_d"))
    bt = e.get("bootstrap")
    if bt is not None:
        est, lo, hi, se = _bootstrap(A, B, bt["n_boot"], bt["seed"])
        okb = (bt.get("method") == "block-mean bootstrap" and _rel_close(est, bt["estimate"], 1e-12) and _rel_close(lo, bt["ci95"][0], 1e-12)
               and _rel_close(hi, bt["ci95"][1], 1e-12) and _rel_close(se, bt["se"], 1e-9))
        R.check("bootstrap interval", okb, f"estimate {est:.6g} [{lo:.6g}, {hi:.6g}], se {se:.4g} (certificate {bt['estimate']:.6g} "
                f"[{bt['ci95'][0]:.6g}, {bt['ci95'][1]:.6g}], se {bt['se']:.4g})", fields=("estimation.bootstrap",))
    if "decision" in e:
        dc = e["decision"]; sub = Report(); verify_decision(dc, sub)
        for name, s_, msg in sub.items: R.items.append(("decision: " + name, s_, msg))
        R.unverified += ["estimation.decision." + f for f in sub.unverified]
        R.covered.update("estimation.decision." + f for f in sub.covered)
        # the separating statistic of the oracle certificate must be the one tested, when the decision is at depth;
        # its Bonferroni factor is then the decision's, otherwise the number of candidates of the decision
        ev = dc.get("evidence"); same = False
        if ev is not None and dc.get("status") == "distinguishable" and ev.get("family") == "lattice":
            same = ev["block_means_A"] == A and ev["block_means_B"] == B
            R.check("evidence link", same or ev["feature"].get("order") != c.get("depth"),
                    "block means of the separating statistic coincide with those of the decision" if same else
                    "the decision separated the systems with another statistic")
        kexp = ev["bonferroni_factor"] if same else max(1, dc.get("n_candidates", 0))
        R.check("candidate count", k == kexp, f"Bonferroni factor {k} (decision: {kexp})", fields=("estimation.n_candidates",))
        R.check("decision summary", e.get("motifdepth_status") == dc.get("status") and e.get("motifdepth_Dhat") == dc.get("Dhat"),
                f"status {dc.get('status')}, order {dc.get('Dhat')}", fields=("estimation.motifdepth_status", "estimation.motifdepth_Dhat"))
    else:
        R.skip("candidate count", "no decision certificate: the number of candidates is taken as stated", fields=("estimation.n_candidates",))
    for f in ("motifdepth_status", "motifdepth_Dhat"):
        if f in e and "decision" not in e: R.skip("decision summary", f"{f} reported without a decision certificate", fields=("estimation." + f,))

# ----------------------------------------------------------------------------------- decision certificates
REASONS = ("support: fewer than two lags detected", "support: unstable between halves",
           "order budget: candidate list truncated below the theoretical bound",
           "no difference detected up to the theoretical bound 2*max(S)-1: temporal gauge or too few samples")

def _order(L, statistic, n):
    return L + 1 if (statistic == "offdiag coloured cycle" and n < 3 and L % 2 == 1) else L

def _family_p(Acols, Bcols):
    """Bonferroni family p and per-feature raw p from block-mean arrays given row-wise (nb x F)."""
    F = len(Acols[0]); praw = []
    for j in range(F):
        a = [row[j] for row in Acols]; b = [row[j] for row in Bcols]
        a = [x for x in a if x == x]; b = [x for x in b if x == x]
        praw.append(_welch(a, b)[2])
    return min(1.0, min(praw) * F), praw

def _edges(n, diag):
    return [(i, j) for i in range(n) for j in range(i if diag else i + 1, n)]

def _n_order2(dc):
    n, K, Rp = dc["n"], dc["Kmax"], dc["projection_pairs"]; nd = n if dc["diag_observed"] else 0; off = 1 if n >= 2 else 0
    if dc["order2"] in ("complete","extended"): return (K + int(dc["order2"]=="extended")) * (nd * nd + off + Rp)
    if dc["order2"] == "partial": return K * (nd + off)
    return None

def _order2_index(dc, lab):
    """Column of an order-2 feature label in the block-mean array (complete family: diagonal cross-covariances for
    every lag, then the mean off-diagonal edge for every lag, then the projection pairs for every lag)."""
    n, K, Rp = dc["n"], dc["Kmax"], dc["projection_pairs"]; nd = n if dc["diag_observed"] else 0; off = 1 if n >= 2 else 0
    if dc["order2"] == "partial": return int(lab[1]) if lab[0] == "partial" else None
    first = 0 if dc["order2"]=="extended" else 1; count = K-first+1
    if lab[0] == "diag_cross" and nd: k, i, j = lab[1:]; return (k - first) * nd * nd + i * nd + j
    if lab[0] == "mean_offdiag" and off: return count * nd * nd + (lab[1] - first)
    if lab[0] == "projection": k, r = lab[1:]; return count * nd * nd + count * off + (k - first) * Rp + r
    return None

def _valid_desc(dsc, S, n):
    z, steps, L = dsc["z"], dsc["steps"], dsc["L"]; core = [x for x in steps if x != 0]
    return (len(z) == len(S) and sum(zi * p for zi, p in zip(z, S)) == 0 and sum(abs(v) for v in z) == L == len(core)
            and sum(steps) == 0 and all(abs(x) in S for x in core)
            and all(sum(1 for x in core if x == p) - sum(1 for x in core if x == -p) == zi for zi, p in zip(z, S))
            and dsc["order"] == _order(L, dsc["statistic"], n) and len(steps) == dsc["order"])

def verify_decision(dc, R):
    R.check("decision format", dc.get("type") == "decision" and dc.get("version") == 1,
            f"type {dc.get('type')}, version {dc.get('version')} (expected decision, 1)", fields=("type", "version"))
    alpha = dc["alpha"]; w = dc["weights"]; st = dc["status"]; n = dc["n"]
    if st == "gauge-equivalent":
        S, b = dc["S"], [int(x) % 2 for x in dc["b"]]; d = _gcd(S); pat = [(p // d) % 2 for p in S]
        same = all(x == 0 for x in b); ok = same or b == pat
        rs = "b = 0: the two systems are identical" if same else "b is the gauge pattern of S (the temporal-gauge theorem)"
        R.check("gauge decision", ok and dc.get("reason") == rs, f"b {b}, gauge pattern {pat}: {rs}", fields=("status", "S", "b", "reason"))
        # a gauge decision is the oracle short-cut: the test configuration does not enter it
        R.covered.update(("alpha", "weights", "test", "nb", "n", "diag_observed", "crossfit", "order2", "Kmax", "projection_pairs"))
        return
    fam = dc["families"]; ev = dc.get("evidence"); ab = dc.get("all_block_means"); nh = dc["halves"]; sup = dc["support"]; nb = dc["nb"]
    # ---- configuration: every count is re-derived from the stated design
    Lb = max((2 * max(x) - 1 for x in sup if len(x) >= 2), default=None)
    F1 = len(_edges(n, dc["diag_observed"])); F2 = _n_order2(dc)
    okc = (nh in (1, 2) and len(sup) == nh and dc["crossfit"] == (nh == 2) and isinstance(nb, int) and nb >= 2
           and dc["L_bound"] == Lb and fam["lattice"]["n_candidates"] == dc["n_candidates"]
           and fam["order1"]["n_features"] == F1 and fam["order2"]["n_features"] == F2)
    R.check("configuration", okc, f"halves {nh} (supports {len(sup)}, cross-fitting {dc['crossfit']}); L_bound {Lb} ({dc['L_bound']}); "
            f"order-1 features {F1} ({fam['order1']['n_features']}); order-2 features {F2} ({fam['order2']['n_features']})",
            fields=("halves", "crossfit", "L_bound", "families.order1.n_features", "families.order2.n_features",
                    "families.lattice.n_candidates", "diag_observed", "order2", "Kmax", "projection_pairs", "n", "support"))
    # ---- reason
    if st == "distinguishable":
        R.check("reason", dc.get("reason") == "", "no reason is given for a distinguishable pair", fields=("reason",))
    else:
        parts = dc.get("reason", "").split("; ")
        okr = (len(parts) > 0 and all(x in REASONS for x in parts)
               and ((REASONS[0] in parts) == any(len(x) < 2 for x in sup))
               and ((REASONS[1] in parts) == (len(set(tuple(x) for x in sup)) > 1))
               and ((REASONS[3] in parts) == (len(parts) == 1 and parts[0] == REASONS[3])))
        R.check("unresolved reason", okr, dc.get("reason", ""), fields=("reason",))
    if dc.get("test") != "welch":
        R.skip("family tests", f"test '{dc.get('test')}' is not re-derived by this verifier",
               fields=("families", "status", "Dhat", "p_family_adjusted", "evidence", "n_candidates", "test", "nb", "alpha", "weights"))
        return
    R.covered.add("test")
    sig = {}
    if ab is not None:
        dg = digest(ab)
        R.check("evidence digest", dg == dc.get("evidence_sha256"), f"SHA-256 of all block means {dg[:16]}...", fields=("evidence_sha256",))
        rows_ok = (len(ab["order1"]["A"]) == nb == len(ab["order1"]["B"]) and len(ab["order2"]["A"]) == nb == len(ab["order2"]["B"])
                   and all(len(blk["A"]) == nb == len(blk["B"]) for blk in ab["lattice"]))
        p1, _ = _family_p(ab["order1"]["A"], ab["order1"]["B"]); p2, _ = _family_p(ab["order2"]["A"], ab["order2"]["B"])
        plat = []; okdesc = True; halves_ok = True
        level = alpha * w[2] if w is not None else None
        for blk in ab["lattice"]:
            C = len(blk["desc"]); pf, praw = _family_p(blk["A"], blk["B"]); plat.append(pf)
            halves_ok &= blk["half"] in range(nh) and len(blk["A"][0]) == C
            S = sup[blk["half"]]
            for dsc, pr in zip(blk["desc"], praw):
                okdesc &= _valid_desc(dsc, S, n)
                if level is not None and nh * min(1.0, pr * C) < level: sig[dsc["order"]] = True
        p3 = min(1.0, nh * min(plat)) if plat else 1.0
        ncand = max((len(blk["desc"]) for blk in ab["lattice"]), default=0)
        okp = (_rel_close(p1, fam["order1"]["p"], 1e-6) and _rel_close(p2, fam["order2"]["p"], 1e-6) and _rel_close(p3, fam["lattice"]["p"], 1e-6)
               and len(ab["order1"]["A"][0]) == F1 and len(ab["order2"]["A"][0]) == F2 and rows_ok and halves_ok)
        R.check("family p values", okp, f"order 1 {p1:.4g} ({fam['order1']['p']:.4g}), order 2 {p2:.4g} ({fam['order2']['p']:.4g}), "
                f"lattice {p3:.4g} ({fam['lattice']['p']:.4g}); {nb} blocks in every family", fields=("families", "all_block_means", "nb"))
        R.check("candidate motifs", okdesc and ncand == dc["n_candidates"],
                f"every candidate is a closed walk realising a relation-lattice vector of the stated support, its order follows the "
                f"observation model; {ncand} candidates ({dc['n_candidates']})", fields=("n_candidates",))
    else:
        p1, p2, p3 = fam["order1"]["p"], fam["order2"]["p"], fam["lattice"]["p"]
        R.skip("family p values", "compact certificate: the block means of the families are not stored, so their p values and the "
               "candidate list are taken as stated", fields=("families", "n_candidates", "nb"))
    # ---- decision rule (from the re-derived family p values, or from the stated ones in a compact certificate)
    if w is not None:
        adj = [min(1.0, p / wi) for p, wi in zip((p1, p2, p3), w)]
        if adj[0] < alpha: st2, D2 = "distinguishable", 1
        elif adj[1] < alpha: st2, D2 = "distinguishable", 2
        elif adj[2] < alpha:
            st2 = "distinguishable"
            D2 = (min(sig) if sig else None) if ab is not None else (ev["feature"].get("order") if ev and isinstance(ev.get("feature"), dict) else None)
        else: st2, D2 = "unresolved", None
        okdec = (st2 == st and D2 == dc.get("Dhat") and abs(sum(w) - 1.0) < 1e-12
                 and all(_rel_close(a, b_, 1e-6) for a, b_ in zip(adj, dc["p_family_adjusted"])))
        R.check("decision rule", okdec, f"weighted Bonferroni {list(w)}: status {st2}, order {D2} (certificate {st}, {dc.get('Dhat')})",
                fields=("status", "Dhat", "p_family_adjusted", "weights", "alpha"))
    else:
        R.skip("decision rule", "Holm across families: not re-derived", fields=("status", "Dhat", "p_family_adjusted", "weights", "alpha"))
    # ---- separating evidence
    if st == "distinguishable":
        if ev is None: R.check("separating evidence", False, "a distinguishable decision without separating evidence"); return
        A, B = ev["block_means_A"], ev["block_means_B"]
        t, df, p, d = _welch(A, B); k = ev["bonferroni_factor"]; fi = {"order1": 0, "order2": 1, "lattice": 2}.get(ev.get("family"))
        ok = (fi is not None and len(A) == nb == len(B) and _rel_close(t, ev["welch_t"], 1e-9) and _rel_close(df, ev["welch_df"], 1e-9)
              and _rel_close(p, ev["p_raw"], 1e-6) and _rel_close(min(1.0, p * k), ev["p_adjusted"], 1e-6) and _rel_close(d, ev["effect_d"], 1e-9)
              and _rel_close(ev["threshold"], ev["family_share"] * alpha, 1e-12) and ev.get("test") == "welch"
              and ev["p_adjusted"] < ev["threshold"])
        if ok and w is not None: ok = ev["family_share"] == w[fi]
        lab = ev.get("feature"); col = None
        if ok and fi == 0:
            e_ = _edges(n, dc["diag_observed"])
            ok = (isinstance(lab, list) and len(lab) == 3 and lab[0] == "edge" and (lab[1], lab[2]) in e_ and k == F1 and dc.get("Dhat") == 1)
            col = ("order1", e_.index((lab[1], lab[2]))) if ok else None
        elif ok and fi == 1:
            j = _order2_index(dc, lab) if isinstance(lab, list) and lab else None
            ok = (j is not None and 0 <= j < F2 and k == F2 and dc.get("Dhat") == 2 and (lab[0] == "partial" or (0 if dc["order2"]=="extended" else 1) <= lab[1] <= dc["Kmax"]))
            col = ("order2", j) if ok else None
        elif ok and fi == 2:
            hf = ev.get("half")
            ok = (isinstance(lab, dict) and hf in range(nh) and _valid_desc(lab, sup[hf], n) and lab["order"] == dc.get("Dhat")
                  and (k == dc["n_candidates"] * nh if nh == 1 else (k % nh == 0 and k <= dc["n_candidates"] * nh)))
            if ok and ab is not None:
                blk = [b_ for b_ in ab["lattice"] if b_["half"] == hf]
                jj = [j for j, dsc in enumerate(blk[0]["desc"]) if dsc == lab] if blk else []
                ok = len(jj) == 1 and k == len(blk[0]["desc"]) * nh
                col = ("lattice", hf, jj[0]) if ok else None
        if ok and ab is not None and col is not None:
            if col[0] == "lattice":
                blk = [b_ for b_ in ab["lattice"] if b_["half"] == col[1]][0]; cA = [r[col[2]] for r in blk["A"]]; cB = [r[col[2]] for r in blk["B"]]
            else:
                cA = [r[col[1]] for r in ab[col[0]]["A"]]; cB = [r[col[1]] for r in ab[col[0]]["B"]]
            ok = cA == A and cB == B
        R.check("separating evidence", ok, f"{ev.get('family')} feature {lab}: Welch t {t:.4g}, df {df:.4g}, p {p:.3g} x {k} = {min(1.0, p * k):.3g}, "
                f"d {d:.3g}" + ("; block means equal the stored column" if ab is not None else ""), fields=("evidence",))
        if ab is None and fi == 2 and nh == 2:
            R.skip("Bonferroni factor", "cross-fitted compact certificate: the candidate count of the separating half is not stored",
                   fields=("evidence.bonferroni_factor",))
    else:
        R.check("separating evidence", ev is None, "no separating evidence for an unresolved pair", fields=("evidence",))

def check_manifest(path, c, R):
    """Compare the evidence digests with the archived manifest (certificates/MANIFEST.json), when it lists the file."""
    import os
    has_digest = bool(c.get("estimation", {}).get("evidence_sha256") or c.get("evidence_sha256"))
    if not has_digest: return
    man = os.path.join(os.path.dirname(os.path.abspath(path)), "MANIFEST.json")
    entry = json.load(open(man)).get(os.path.basename(path)) if os.path.exists(man) else None
    if entry is None:
        R.skip("archived digest", "no MANIFEST.json beside the certificate lists it: the block means are not anchored to an archived record",
               fields=("archived digest",)); return
    got = dict(estimation=c.get("estimation", {}).get("evidence_sha256"),
               decision=(c.get("estimation", {}).get("decision") or c).get("evidence_sha256") if c.get("type") == "decision" or "estimation" in c else None)
    ok = all(entry.get(k) == v for k, v in got.items() if entry.get(k) is not None)
    R.check("archived digest", ok, "evidence digests agree with certificates/MANIFEST.json")

# ----------------------------------------------------------------------------------- driver
def _fields(c, prefix=""):
    """Dotted names of every field, descending into nested objects (lists are single fields)."""
    out = []
    for k, v in c.items():
        key = prefix + k
        if isinstance(v, dict) and v: out += _fields(v, key + ".")
        else: out.append(key)
    return out

def _uncovered(c, covered):
    return [f for f in _fields(c) if not any(f == cv or f.startswith(cv + ".") for cv in covered)]

def verify(c):
    R = Report()
    if c.get("version") != 1:
        R.check("format", False, f"certificate format {c.get('version')} (expected 1)"); return R.state(), R
    try:
        if c.get("type") == "decision":
            verify_decision(c, R)
        else:
            check_gauge(c, R)
            if not c["gauge"]:
                check_walk(c, R); check_lower_bound(c, R); check_moments(c, R); check_exact_difference(c, R); check_estimation(c, R)
    except (KeyError, TypeError, ValueError, IndexError) as exc:
        R.check("structure", False, f"missing or malformed field: {exc!r}")
    for f in _uncovered(c, R.covered): R.skip("uncovered field", f"field '{f}' is not checked by any rule", fields=(f,))
    return R.state(), R

def load(f):
    op = gzip.open if f.endswith(".gz") else open
    with op(f, "rt") as fh: return json.load(fh)

if __name__ == "__main__":
    states = []
    for f in sys.argv[1:]:
        try:
            c = load(f); state, R = verify(c); check_manifest(f, c, R); state = R.state()
        except Exception as exc:            # unreadable or structurally broken certificate
            state, R = FAILED, Report(); R.check("read", False, repr(exc))
        states.append(state); print(f"{f}: {state}")
        for name, s, msg in R.items: print(f"   [{s}] {name}: {msg}")
    sys.exit(1 if FAILED in states else (2 if PARTIAL in states else 0))
