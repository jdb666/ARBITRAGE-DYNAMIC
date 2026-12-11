#!/usr/bin/env python3
"""Numerical verification for the note
"Recalibration des probabilites de prix sur un arbre trinomial et absence d'arbitrage dynamique".

Every number quoted in the note is written to verification-numbers.tex as a LaTeX macro.

Conventions
-----------
* Prices are counted in ticks; a step is +1, 0 or -1.  A node is the tuple of the steps
  taken so far (the root is the empty tuple); a path is a tuple of N steps.
* A dynamic model is a finite tree of information states h = (prefix, labels): prefix is
  a node of depth t, labels = (c_1, ..., c_t) are the labels of the pricing measures
  quoted at dates 1..t.  P[h] is a probability on the paths that extend prefix.
  succ[h] lists the successors (step, label, next state).  At date N-1 the successors
  are the final steps; the pricing measure at date N is the Dirac mass on the path.
* local_criterion        : Algorithm 1 of the note (mixture test on path measures).
* local_criterion_rnd    : the same test on the marginal laws (risk-neutral densities).
* arbitrage_search       : Algorithm 3 (direct search for a dynamic arbitrage), with all
                           path payoffs or with the payoffs 1{S_T = x} only.
"""
from fractions import Fraction as Fr
import itertools
import random
import sys

import numpy as np
from scipy.optimize import linprog, minimize_scalar

STEPS = (1, 0, -1)
TOL = 1e-7          # decision threshold for the linear programs
SEED = 20261211


# ----------------------------------------------------------------------------- tree
def extensions(prefix, n_steps):
    """All paths of length n_steps that extend the node `prefix`."""
    return [prefix + tail for tail in itertools.product(STEPS, repeat=n_steps - len(prefix))]


def measure_from_alpha(prefix, n_steps, alpha):
    """Path probabilities on the subtree of `prefix` for the parameters alpha(node)."""
    out = {}
    for w in extensions(prefix, n_steps):
        p = Fr(1) if isinstance(alpha(prefix), Fr) else 1.0
        for k in range(len(prefix), n_steps):
            a = alpha(w[:k])
            p = p * (a if w[k] != 0 else 1 - 2 * a)
        out[w] = p
    return out


def node_mass(mu, node):
    k = len(node)
    return sum(p for w, p in mu.items() if w[:k] == node)


def alpha_at(mu, node):
    """(mu(node+)/mu(node), mu(node-)/mu(node))."""
    m = node_mass(mu, node)
    return node_mass(mu, node + (1,)) / m, node_mass(mu, node + (-1,)) / m


def conditional(mu, node):
    k = len(node)
    sub = {w: p for w, p in mu.items() if w[:k] == node}
    mass = sum(sub.values())
    return {w: p / mass for w, p in sub.items()}


def mix(weights_measures):
    out = {}
    for lam, mu in weights_measures:
        for w, p in mu.items():
            out[w] = out.get(w, 0) + lam * p
    return out


def level(w, T):
    """Price level (relative to s_0) of the path w at date T."""
    return sum(w[:T])


def marginal(mu, T):
    """Law of S_T - s_0 under mu."""
    out = {}
    for w, p in mu.items():
        x = level(w, T)
        out[x] = out.get(x, 0) + p
    return out


# ---------------------------------------------------------------------- dynamic model
class Model:
    def __init__(self, n_steps):
        self.N = n_steps
        self.P = {}
        self.succ = {}
        self.weights = {}

    def states(self, t):
        return [h for h in self.P if len(h[0]) == t]

    def outcomes(self):
        out = []
        for h in self.states(self.N - 1):
            for e in STEPS:
                out.append((h[0] + (e,), h[1]))
        return out

    def next_measure(self, h, e, label):
        if len(h[0]) == self.N - 1:
            return {h[0] + (e,): 1}
        return self.P[(h[0] + (e,), h[1] + (label,))]

    def next_list(self, h):
        """[(step, label, measure at the next date)] for the state h."""
        t = len(h[0])
        if t == self.N - 1:
            return [(e, None, {h[0] + (e,): 1}) for e in STEPS]
        return [(e, lab, self.P[h2]) for (e, lab, h2) in self.succ[h]]


def add_compatible_continuation(m, h):
    """From state h (date t), continue with the compatible dynamics (one label 0)."""
    prefix, labels = h
    t = len(prefix)
    if t == m.N - 1:
        m.succ[h] = [(e, None, None) for e in STEPS]
        return
    m.succ[h] = []
    for e in STEPS:
        h2 = (prefix + (e,), labels + (0,))
        m.P[h2] = conditional(m.P[h], prefix + (e,))
        m.succ[h].append((e, 0, h2))
        add_compatible_continuation(m, h2)


def model_root_choices(n_steps, p0, choices):
    """Recalibration at date 1 only.  choices: dict step -> list of (label, measure on the
    subtree of (step,)).  After date 1 the dynamics is compatible."""
    m = Model(n_steps)
    root = ((), ())
    m.P[root] = p0
    m.succ[root] = []
    for e in STEPS:
        for label, mu in choices[e]:
            h1 = ((e,), (label,))
            m.P[h1] = mu
            m.succ[root].append((e, label, h1))
            add_compatible_continuation(m, h1)
    return m


# ------------------------------------------------------------------- Algorithm 1
def _mixture_lp(columns, target):
    """max eta  s.t.  sum_j lam_j col_j = target,  lam_j >= eta.  Returns (status, eta, lam)."""
    keys = sorted(target)
    J = len(columns)
    c = np.zeros(J + 1)
    c[-1] = -1.0
    A_eq = np.array([[float(col.get(k, 0)) for col in columns] + [0.0] for k in keys])
    b_eq = np.array([float(target[k]) for k in keys])
    A_ub = np.hstack([-np.eye(J), np.ones((J, 1))])
    res = linprog(c, A_ub=A_ub, b_ub=np.zeros(J), A_eq=A_eq, b_eq=b_eq,
                  bounds=[(-10, 10)] * (J + 1), method="highs")
    if res.status == 2:
        return "infeasible", None, None
    return "ok", -res.fun, res.x[:J]


def local_criterion(m, h):
    cols = [mu for (_, _, mu) in m.next_list(h)]
    return _mixture_lp(cols, m.P[h])


def rnd_vector(mu, t, n_steps):
    """{(T, x): mu(S_T - s_0 = x)} for T = t+1..N."""
    out = {}
    for T in range(t + 1, n_steps + 1):
        for x, p in marginal(mu, T).items():
            out[(T, x)] = out.get((T, x), 0) + p
    return out


def local_criterion_rnd(m, h):
    t = len(h[0])
    cols = [rnd_vector(mu, t, m.N) for (_, _, mu) in m.next_list(h)]
    target = rnd_vector(m.P[h], t, m.N)
    for col in cols:
        for k in col:
            target.setdefault(k, 0)
    return _mixture_lp(cols, target)


def criterion_holds(m, rnd=False):
    worst = None
    for t in range(m.N):
        for h in m.states(t):
            status, eta, _ = (local_criterion_rnd if rnd else local_criterion)(m, h)
            if status == "infeasible":
                return False, None
            worst = eta if worst is None else min(worst, eta)
    return worst > TOL, worst


# ------------------------------------------------------------------- Algorithm 3
def price_vector(mu, t, n_steps, vanilla_only):
    """Prices at a date >= t of the traded payoffs, read from the pricing measure mu:
    path indicators 1_w (key w), or digital payoffs 1{S_T - s_0 = x} (key (T, x))."""
    return rnd_vector(mu, t, n_steps) if vanilla_only else dict(mu)


def arbitrage_search(m, vanilla_only=False):
    """max sum(G) over G = M y, 0 <= G <= 1.  Columns of M: gains of one unit of a payoff
    bought in state h at date t and sold at date t+1.  Payoffs: the indicators 1_w of the
    paths, or (vanilla_only) the indicators 1{S_T = x}."""
    outs = m.outcomes()
    index = {o: i for i, o in enumerate(outs)}
    columns = []
    for t in range(m.N):
        for h in m.states(t):
            prefix, labels = h
            now = price_vector(m.P[h], t, m.N, vanilla_only)
            nxt = {(e, lab): price_vector(mu, t, m.N, vanilla_only)
                   for (e, lab, mu) in m.next_list(h)}
            through = [o for o in outs if o[0][:t] == prefix and o[1][:t] == labels]
            for key in sorted(now):
                col = np.zeros(len(outs))
                for o in through:
                    lab = o[1][t] if t < m.N - 1 else None
                    col[index[o]] = float(nxt[(o[0][t], lab)].get(key, 0)) - float(now[key])
                columns.append(col)
    M = np.array(columns).T
    res = linprog(-M.sum(axis=0), A_ub=np.vstack([M, -M]),
                  b_ub=np.concatenate([np.ones(len(outs)), np.zeros(len(outs))]),
                  bounds=[(-1e4, 1e4)] * M.shape[1], method="highs")
    return -res.fun


# ------------------------------------------------------------ random instances
def random_alpha(rng):
    return rng.uniform(0.05, 0.45)


def random_emm(prefix, n_steps, rng):
    cache = {}

    def a(v):
        if v not in cache:
            cache[v] = random_alpha(rng)
        return cache[v]
    return measure_from_alpha(prefix, n_steps, a)


def random_model(n_steps, rng, max_labels=3):
    """Barycentric construction: random martingale measures at date N-1; at earlier dates
    P[h] is a mixture, with random positive weights and a martingale first step, of the
    measures of the successors of h."""
    m = Model(n_steps)
    frontier = [((), ())]
    m.P[((), ())] = None
    for t in range(n_steps - 1):
        new = []
        for h in frontier:
            m.succ[h] = []
            for e in STEPS:
                for j in range(rng.randint(1, max_labels)):
                    h2 = (h[0] + (e,), h[1] + (j,))
                    m.succ[h].append((e, j, h2))
                    m.P[h2] = None
                    new.append(h2)
        frontier = new
    for h in frontier:
        m.P[h] = random_emm(h[0], n_steps, rng)
        m.succ[h] = [(e, None, None) for e in STEPS]
    for t in range(n_steps - 2, -1, -1):
        for h in m.states(t):
            a = random_alpha(rng)
            totals = {1: a, 0: 1 - 2 * a, -1: a}
            pairs = []
            for e in STEPS:
                kids = [h2 for (e2, _, h2) in m.succ[h] if e2 == e]
                raw = [rng.uniform(0.2, 1.0) for _ in kids]
                s = sum(raw)
                for r, h2 in zip(raw, kids):
                    pairs.append((totals[e] * r / s, h2))
            m.P[h] = mix([(lam, m.P[h2]) for (lam, h2) in pairs])
            m.weights[h] = pairs
    return m


def perturb(m, rng):
    candidates = [h for t in range(m.N - 1) for h in m.states(t)]
    h = rng.choice(candidates)
    m.P[h] = random_emm(h[0], m.N, rng)
    m.weights.pop(h, None)


def mvm_residual(m):
    worst = 0.0
    for h, pairs in m.weights.items():
        rebuilt = mix([(lam, m.P[h2]) for (lam, h2) in pairs])
        for w, p in m.P[h].items():
            worst = max(worst, abs(float(p) - float(rebuilt.get(w, 0))))
    return worst


# --------------------------------------------------------------------- macros
MACROS = []


def macro(name, value):
    assert name.isalpha(), name
    MACROS.append((name, value))


def frac(q):
    q = Fr(q)
    if q.denominator == 1:
        return f"{q.numerator}"
    sign = "-" if q < 0 else ""
    return f"{sign}\\tfrac{{{abs(q.numerator)}}}{{{q.denominator}}}"


def dec(x, digits=2):
    x = float(x)
    if abs(x) < 0.5 * 10 ** (-digits):
        x = 0.0
    s = f"{x:.{digits}f}"
    return s.replace(".", "{,}")


def sci(x):
    if x != x:
        return "\\text{--}"
    if x == 0:
        return "0"
    mant, e = f"{x:.1e}".split("e")
    return f"{mant.replace('.', '{,}')}\\times 10^{{{int(e)}}}"


# ------------------------------------------------------------------- examples
def example_one():
    """N = 1: alpha(r) = 1/2 is a martingale measure that gives mass 0 to the flat path."""
    a = Fr(1, 2)
    mu = measure_from_alpha((), 1, lambda v: a)
    macro("ExOneAlpha", frac(a))
    macro("ExOnePrice", frac(mu[(0,)]))
    # largest minimal path mass among martingale measures pricing 1{S_1 = s_0} at 0
    c = np.array([0, 0, 0, -1.0])
    A_eq = np.array([[1, 0, -1, 0], [0, 1, 0, 0], [1, 1, 1, 0]], dtype=float)
    A_ub = np.array([[-1, 0, 0, 1], [0, -1, 0, 1], [0, 0, -1, 1]], dtype=float)
    res = linprog(c, A_ub=A_ub, b_ub=np.zeros(3), A_eq=A_eq, b_eq=np.array([0, 0, 1.0]),
                  bounds=[(0, 1)] * 3 + [(-1, 1)], method="highs")
    macro("ExOneEta", dec(abs(-res.fun), 2))


def example_two():
    """Butterfly on the grid and equal-marginal calendar spread."""
    calls = lambda x, K: max(x - K, 0)
    bfly = {x: calls(x, -1) - 2 * calls(x, 0) + calls(x, 1) for x in (-1, 0, 1)}
    assert bfly == {-1: 0, 0: 1, 1: 0}
    mu1 = {-1: Fr(1, 2), 0: Fr(0), 1: Fr(1, 2)}
    macro("ExTwoButterflyPrice", frac(sum(mu1[x] * bfly[x] for x in mu1)))
    mu = {-1: Fr(1, 4), 0: Fr(1, 2), 1: Fr(1, 4)}
    pay = {}
    for e1, e2 in itertools.product(STEPS, repeat=2):
        x1, x2 = e1, e1 + e2
        pay[(e1, e2)] = calls(x2, 0) - calls(x1, 0) - (1 if x1 > 0 else 0) * (x2 - x1)
    assert [k for k, v in pay.items() if v > 0] == [(0, 1)]
    c1 = sum(p * calls(x, 0) for x, p in mu.items())
    macro("ExTwoCalendarMin", frac(min(pay.values())))
    macro("ExTwoCalendarMax", frac(max(pay.values())))
    macro("ExTwoCallPrice", frac(c1))
    # martingale measures on the N = 2 tree with both marginals equal to mu
    paths = list(itertools.product(STEPS, repeat=2))
    n = len(paths)
    rows, rhs = [], []
    for x in mu:
        rows.append([1.0 if w[0] == x else 0.0 for w in paths] + [0.0]); rhs.append(float(mu[x]))
        rows.append([1.0 if w[0] + w[1] == x else 0.0 for w in paths] + [0.0]); rhs.append(float(mu[x]))
    rows.append([float(w[0]) for w in paths] + [0.0]); rhs.append(0.0)
    for e1 in STEPS:
        rows.append([float(w[1]) if w[0] == e1 else 0.0 for w in paths] + [0.0]); rhs.append(0.0)
    res = linprog(np.r_[np.zeros(n), -1.0], A_ub=np.hstack([-np.eye(n), np.ones((n, 1))]),
                  b_ub=np.zeros(n), A_eq=np.array(rows), b_eq=np.array(rhs),
                  bounds=[(0, 1)] * n + [(-1, 1)], method="highs")
    macro("ExTwoCalendarEta", dec(abs(-res.fun), 2))


def example_three():
    """N = 2, alpha_0 = 1/4; at u the new value alpha_1(u) ranges over a set."""
    a = Fr(1, 4)
    p0 = measure_from_alpha((), 2, lambda v: a)
    u = (1,)
    price_uu = p0[(1, 1)]
    price_dig = node_mass(p0, u)
    macro("ExThreeAlpha", frac(a))
    macro("ExThreePriceUU", frac(price_uu))
    macro("ExThreePriceDigital", frac(price_dig))
    macro("ExThreeReceived", frac(a * price_dig))
    macro("ExThreeCost", frac(price_uu - a * price_dig))
    cases = {"Det": [Fr(3, 8)], "Mix": [Fr(1, 8), Fr(3, 8)],
             "Zero": [Fr(1, 4), Fr(3, 8)], "Comp": [Fr(1, 4)]}
    for name, values in cases.items():
        choices = {e: [(0, conditional(p0, (e,)))] for e in STEPS}
        choices[1] = [(j, measure_from_alpha(u, 2, (lambda b: (lambda v: b))(b)))
                      for j, b in enumerate(values)]
        m = model_root_choices(2, p0, choices)
        ok, eta = criterion_holds(m)
        value = arbitrage_search(m)
        assert ok == (not value > TOL), (name, ok, value)
        macro(f"ExThree{name}Outcomes", str(len(m.outcomes())))
        macro(f"ExThree{name}Eta", "\\text{---}" if eta is None else dec(eta, 3))
        macro(f"ExThree{name}Value", dec(value, 3))
        macro(f"ExThree{name}Verdict", "non" if not value > TOL else "oui")
        gains = [b - a for b in values]
        macro(f"ExThree{name}GainLow", frac(min(gains)))
        macro(f"ExThree{name}GainHigh", frac(max(gains)))
    b1, b2 = cases["Mix"]
    w1 = price_dig * (b2 - a) / (b2 - b1)
    w2 = price_dig * (a - b1) / (b2 - b1)
    macro("ExThreeWeightLow", frac(w1))
    macro("ExThreeWeightHigh", frac(w2))
    macro("ExThreeWeightMid", frac(1 - 2 * a))
    macro("ExThreeWeightDown", frac(a))
    for nm, b, w in (("Low", b1, w1), ("High", b2, w2)):
        cw = w / price_dig
        macro(f"ExFourUp{nm}", frac(cw * b))
        macro(f"ExFourFlat{nm}", frac(cw * (1 - 2 * b)))
    macro("ExFourUpSum", frac((w1 * b1 + w2 * b2) / price_dig))
    macro("ExFourFlatSum", frac((w1 * (1 - 2 * b1) + w2 * (1 - 2 * b2)) / price_dig))
    macro("ExFourCondWeight", frac(w1 / price_dig))
    # the two price processes that need incompatible values of Q(S_1 = u) in case Det
    macro("ExFourQDigital", frac(price_dig))
    macro("ExFourQTwoUps", frac(price_uu / cases["Det"][0]))
    # Q-average of the date-1 prices of 1_w for w = (+,+) in case Mix
    macro("ExFourMeanCheck", frac(w1 * b1 + w2 * b2))


def example_five():
    """N = 2, alpha_0 = 1/4.  At u the date-1 value alpha_1(u) takes three values
    c in {1/8, 1/4, 3/8}.  The mixture condition leaves one free parameter p_1 =
    Q(C = 1/8 | S_1 = u) = Q(C = 3/8 | S_1 = u).  An instrument written on the date-1 price
    of H_{++} identifies p_1; an entropic selection fixes p_1 without that instrument."""
    a = Fr(1, 4)
    vals = [Fr(1, 8), Fr(1, 4), Fr(3, 8)]
    p0 = measure_from_alpha((), 2, lambda v: a)
    pu = node_mass(p0, (1,))                  # Q(S_1 = u) = P_0(S_1 = u)
    target = conditional(p0, (1,))
    for p1 in (Fr(1, 10), Fr(1, 5), Fr(2, 5)):
        weights = [p1, 1 - 2 * p1, p1]
        mixture = mix([(wc, measure_from_alpha((1,), 2, (lambda b: (lambda v: b))(c)))
                       for wc, c in zip(weights, vals)])
        assert mixture == target
    # solve the two linear equations for (p_1, p_2, p_3) symbolically: p_3 = p_1
    # instrument: pays (pi_1(H_{++}) - alpha_0)^+ at date 1, i.e. (alpha_1(u) - 1/4)^+ 1{S_1 = u}
    factor = pu * (vals[2] - a)               # price at date 0 = factor * p_1
    p1_true = Fr(1, 5)
    price = factor * p1_true
    macro("ExFiveFactor", frac(factor))
    macro("ExFivePOne", frac(p1_true))
    macro("ExFivePrice", frac(price))
    macro("ExFiveRecovered", frac(price / factor))
    # entropic selection without the instrument: minimise KL((p1,1-2p1,p1) || uniform)
    f = lambda x: 2 * x * np.log(3 * x) + (1 - 2 * x) * np.log(3 * (1 - 2 * x))
    r = minimize_scalar(f, bounds=(1e-9, 0.5 - 1e-9), method="bounded",
                        options={"xatol": 1e-12})
    assert abs(r.x - 1 / 3) < 1e-6
    macro("ExFiveEntropicPOne", frac(Fr(1, 3)))
    macro("ExFiveEntropicNumeric", dec(r.x, 4))
    macro("ExFiveEntropicPrice", frac(factor * Fr(1, 3)))


def example_six():
    """N = 3: averaging the alpha parameters is not sufficient; discrete drift condition."""
    a, g = Fr(1, 4), Fr(1, 10)
    p0 = measure_from_alpha((), 3, lambda v: a)
    u = (1,)
    values = [a + g, a - g]
    macro("ExSixA", frac(a))
    macro("ExSixGamma", frac(g))
    macro("ExSixHigh", frac(values[0]))
    macro("ExSixLow", frac(values[1]))
    D = node_mass(p0, u)
    H1 = node_mass(p0, (1, 1))
    H = p0[(1, 1, 1)]
    assert H - 2 * a * H1 + a * a * D == 0
    gains = [b * b - 2 * a * b + a * a for b in values]
    assert gains[0] == gains[1] == g * g
    macro("ExSixGain", frac(gains[0]))
    m1 = measure_from_alpha(u, 3, lambda v: values[0])
    m2 = measure_from_alpha(u, 3, lambda v: values[1])
    bary = mix([(Fr(1, 2), m1), (Fr(1, 2), m2)])
    aup, _ = alpha_at(bary, u + (1,))
    a0, _ = alpha_at(bary, u + (0,))
    assert aup == (a * a + g * g) / a and a0 == a - 2 * g * g / (1 - 2 * a)
    macro("ExSixAlphaUp", frac(aup))
    macro("ExSixAlphaUpDec", dec(aup))
    macro("ExSixAlphaZero", frac(a0))
    macro("ExSixAlphaZeroDec", dec(a0))
    var = a * aup - a * a
    assert var == g * g
    macro("ExSixVariance", frac(var))
    drift = a - aup
    assert drift == -var / a
    macro("ExSixDrift", frac(drift))
    macro("ExSixDriftDec", dec(drift))
    # RND view: q_0(3, s_0+3) and the Q-average of q_1(3, s_0+3)
    macro("ExSixRndToday", frac(p0[(1, 1, 1)]))
    macro("ExSixRndMean", frac(D * (a * a + g * g)))
    p_bary = {w: (D * bary[w] if w[0] == 1 else p) for w, p in p0.items()}
    for name, p_start in (("Const", p0), ("Bary", p_bary)):
        choices = {e: [(0, conditional(p_start, (e,)))] for e in STEPS}
        choices[1] = [(0, m1), (1, m2)]
        m = model_root_choices(3, p_start, choices)
        ok, eta = criterion_holds(m)
        value = arbitrage_search(m)
        assert ok == (not value > TOL), (name, ok, value)
        macro(f"ExSix{name}Outcomes", str(len(m.outcomes())))
        macro(f"ExSix{name}Eta", "\\text{---}" if eta is None else dec(eta, 3))
        macro(f"ExSix{name}Value", dec(value, 3))
        macro(f"ExSix{name}Verdict", "non" if not value > TOL else "oui")


def example_seven():
    """N = 3: two pricing measures with the same marginals.  The path criterion fails,
    the criterion on the marginals holds; arbitrage with path payoffs, none with
    vanilla payoffs only."""
    a, d = Fr(1, 4), Fr(1, 20)
    p0 = measure_from_alpha((), 3, lambda v: a)
    u = (1,)
    r1 = measure_from_alpha(u, 3, lambda v: Fr(1, 8) if v == u else a)
    r2 = measure_from_alpha(u, 3, lambda v: Fr(3, 8) if v == u else a)
    assert mix([(Fr(1, 2), r1), (Fr(1, 2), r2)]) == conditional(p0, u)

    def alpha_mod(v):
        if v == (1, 0):
            return a + d
        if v == (0, 1):
            return a - d
        return a
    p0_mod = measure_from_alpha((), 3, alpha_mod)
    for T in (1, 2, 3):
        assert marginal(p0_mod, T) == marginal(p0, T)
    assert p0_mod != p0
    macro("ExSevenAlphaUZero", frac(a + d))
    macro("ExSevenAlphaMPlus", frac(a - d))
    macro("ExSevenMass", frac(node_mass(p0, (1, 0))))
    rows = {}
    for name, p_start in (("Orig", p0), ("Mod", p0_mod)):
        choices = {1: [(0, r1), (1, r2)],
                   0: [(0, conditional(p0, (0,)))],
                   -1: [(0, conditional(p0, (-1,)))]}
        m = model_root_choices(3, p_start, choices)
        ok_path, eta_path = criterion_holds(m)
        ok_rnd, eta_rnd = criterion_holds(m, rnd=True)
        v_path = arbitrage_search(m)
        v_van = arbitrage_search(m, vanilla_only=True)
        assert ok_path == (not v_path > TOL) and ok_rnd == (not v_van > TOL)
        rows[name] = (ok_path, ok_rnd, v_path, v_van)
        macro(f"ExSeven{name}Outcomes", str(len(m.outcomes())))
        macro(f"ExSeven{name}PathEta", "\\text{---}" if eta_path is None else dec(eta_path, 3))
        macro(f"ExSeven{name}RndEta", "\\text{---}" if eta_rnd is None else dec(eta_rnd, 3))
        macro(f"ExSeven{name}PathValue", dec(v_path, 3))
        macro(f"ExSeven{name}VanValue", dec(v_van, 3))
    assert rows["Mod"][0] is False and rows["Mod"][1] is True
    return rows


# ---------------------------------------------------- static condition on the RNDs
def static_rnd_test(n_steps, trials, rng):
    """Compare (i) existence of a martingale measure on the tree, charging every path,
    with prescribed marginals (linear program) and (ii) the strict two-sided condition
    0 < U(T+1,x) - U(T,x) < q(T,x) on the reachable levels."""
    paths = list(itertools.product(STEPS, repeat=n_steps))
    n = len(paths)
    internal = [v for k in range(n_steps) for v in itertools.product(STEPS, repeat=k)]
    agree = feasible = 0
    for trial in range(trials):
        cache = {}

        def alpha(v):
            key = (len(v), sum(v))
            if key not in cache:
                cache[key] = rng.uniform(0.05, 0.45)
            return cache[key]
        mu = measure_from_alpha((), n_steps, alpha)
        q = {T: marginal(mu, T) for T in range(n_steps + 1)}
        if trial % 2 == 1:                       # perturb one marginal
            T = rng.randint(2, n_steps)
            xs = list(range(-T, T + 1))
            vec = np.array([rng.uniform(-1, 1) for _ in xs])
            A = np.array([np.ones(len(xs)), np.array(xs, dtype=float)])
            vec = vec - A.T @ np.linalg.lstsq(A.T, vec, rcond=None)[0]
            scale = rng.uniform(0.05, 1.0) * min(q[T][x] for x in xs) / max(abs(vec))
            q[T] = {x: q[T][x] + scale * vec[i] for i, x in enumerate(xs)}
        # (ii) potential condition
        def U(T, x):
            return sum(p * abs(y - x) for y, p in q[T].items())
        cond = all(q[T].get(x, 0) > 1e-12 for T in range(n_steps + 1) for x in range(-T, T + 1))
        for T in range(n_steps):
            for x in range(-T, T + 1):
                dU = U(T + 1, x) - U(T, x)
                cond = cond and (1e-10 < dU < q[T][x] - 1e-10)
        # (i) linear program on path masses
        rows, rhs = [], []
        for T in range(1, n_steps + 1):
            for x in range(-T, T + 1):
                rows.append([1.0 if sum(w[:T]) == x else 0.0 for w in paths] + [0.0])
                rhs.append(float(q[T].get(x, 0)))
        for v in internal:
            k = len(v)
            rows.append([(1.0 if w[:k + 1] == v + (1,) else 0.0) -
                         (1.0 if w[:k + 1] == v + (-1,) else 0.0) for w in paths] + [0.0])
            rhs.append(0.0)
        res = linprog(np.r_[np.zeros(n), -1.0], A_ub=np.hstack([-np.eye(n), np.ones((n, 1))]),
                      b_ub=np.zeros(n), A_eq=np.array(rows), b_eq=np.array(rhs),
                      bounds=[(0, 1)] * n + [(-1, 1)], method="highs")
        lp_ok = res.status == 0 and -res.fun > TOL
        feasible += int(lp_ok)
        agree += int(lp_ok == cond)
    return trials, agree, feasible


def random_tests(n_steps, n_bary, n_pert, rng):
    agree = crit = arb = total = 0
    worst_res = 0.0
    margins, values = [], []
    for kind, count in (("bary", n_bary), ("pert", n_pert)):
        for _ in range(count):
            m = random_model(n_steps, rng)
            if kind == "bary":
                worst_res = max(worst_res, mvm_residual(m))
            else:
                perturb(m, rng)
            ok, eta = criterion_holds(m)
            value = arbitrage_search(m)
            is_arb = value > TOL
            total += 1
            agree += int(ok == (not is_arb))
            crit += int(ok)
            arb += int(is_arb)
            if ok:
                margins.append(eta)
            if is_arb:
                values.append(value)
    return dict(total=total, agree=agree, crit=crit, arb=arb, res=worst_res,
                min_margin=min(margins) if margins else float("nan"),
                min_value=min(values) if values else float("nan"))


def random_tests_rnd(n_steps, n_bary, n_pert, rng):
    """Agreement of the mixture criterion on the marginal laws with the direct search for
    an arbitrage that trades the digital payoffs 1{S_T = x} only."""
    agree = crit = arb = total = 0
    for kind, count in (("bary", n_bary), ("pert", n_pert)):
        for _ in range(count):
            m = random_model(n_steps, rng)
            if kind == "pert":
                perturb(m, rng)
            ok, _ = criterion_holds(m, rnd=True)
            is_arb = arbitrage_search(m, vanilla_only=True) > TOL
            total += 1
            agree += int(ok == (not is_arb))
            crit += int(ok)
            arb += int(is_arb)
    return dict(total=total, agree=agree, crit=crit, arb=arb)


def robust_check(rng, trials=200):
    worst_mass, worst_mart = 1.0, 0.0
    for _ in range(trials):
        nu = random_emm((1,), 3, rng)
        rstar = random_emm((1,), 3, rng)
        eps = 0.5 * min(nu[w] / rstar[w] for w in nu)
        r2 = {w: (nu[w] - eps * rstar[w]) / (1 - eps) for w in nu}
        worst_mass = min(worst_mass, min(r2.values()))
        for v in [(1,)] + [(1, e) for e in STEPS]:
            up, dn = alpha_at(r2, v)
            worst_mart = max(worst_mart, abs(up - dn))
        assert abs(sum(r2.values()) - 1) < 1e-12
    # the example of the note: nu = (1/4,1/2,1/4), R* = (3/8,1/4,3/8), eps = 1/2
    nu = {(1, 1): Fr(1, 4), (1, 0): Fr(1, 2), (1, -1): Fr(1, 4)}
    rs = {(1, 1): Fr(3, 8), (1, 0): Fr(1, 4), (1, -1): Fr(3, 8)}
    eps_max = min(nu[w] / rs[w] for w in nu)
    r2 = {w: (nu[w] - Fr(1, 2) * rs[w]) / Fr(1, 2) for w in nu}
    macro("RobustEpsMax", frac(eps_max))
    macro("RobustRTwoAlpha", frac(r2[(1, 1)]))
    macro("RobustRTwoFlat", frac(r2[(1, 0)]))
    return worst_mass, worst_mart


def main(out_path):
    rng = random.Random(SEED)
    example_one()
    example_two()
    example_three()
    example_five()
    example_six()
    rows7 = example_seven()
    macro("Tol", sci(TOL))
    macro("Seed", str(SEED))
    r2 = random_tests(2, 100, 100, rng)
    r3 = random_tests(3, 40, 40, rng)
    for tag, r in (("Two", r2), ("Three", r3)):
        macro(f"Rand{tag}Total", str(r["total"]))
        macro(f"Rand{tag}Agree", str(r["agree"]))
        macro(f"Rand{tag}Crit", str(r["crit"]))
        macro(f"Rand{tag}Arb", str(r["arb"]))
        macro(f"Rand{tag}Res", sci(r["res"]))
        macro(f"Rand{tag}MinMargin", sci(r["min_margin"]))
        macro(f"Rand{tag}MinValue", sci(r["min_value"]))
    v2 = random_tests_rnd(2, 50, 50, rng)
    v3 = random_tests_rnd(3, 20, 20, rng)
    for tag, r in (("Two", v2), ("Three", v3)):
        macro(f"Van{tag}Total", str(r["total"]))
        macro(f"Van{tag}Agree", str(r["agree"]))
        macro(f"Van{tag}Crit", str(r["crit"]))
        macro(f"Van{tag}Arb", str(r["arb"]))
    print("vanilla N=2:", v2, " N=3:", v3)
    s3 = static_rnd_test(3, 200, rng)
    s4 = static_rnd_test(4, 100, rng)
    for tag, (tot, agr, fea) in (("Three", s3), ("Four", s4)):
        macro(f"Static{tag}Total", str(tot))
        macro(f"Static{tag}Agree", str(agr))
        macro(f"Static{tag}Feasible", str(fea))
    wm, wmart = robust_check(rng)
    macro("RobustTrials", "200")
    macro("RobustMinMass", sci(wm))
    macro("RobustMartErr", sci(wmart))
    with open(out_path, "w") as f:
        f.write("% Generated by verification.py -- do not edit by hand.\n")
        for name, value in MACROS:
            f.write(f"\\newcommand{{\\Num{name}}}{{{value}}}\n")
    print("example 7:", rows7)
    print("random N=2:", r2)
    print("random N=3:", r3)
    print("static RND N=3:", s3, " N=4:", s4)
    print("robust:", wm, wmart)
    print(f"{len(MACROS)} macros written to {out_path}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "verification-numbers.tex")
