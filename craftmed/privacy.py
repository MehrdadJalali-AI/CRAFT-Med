"""Small-cell suppression and audit for everything that may leave the server (v3).

Every exported table has an EXPLICIT schema (craftmed/export_schema.py) that gives each column one role.
Column names are never used to guess a role, and a column without a declared role makes its table
unexportable.

Roles
  Key    identifier (method, action, split, ...); released as is.
  Meta   a value that cannot reveal a count of stays (a label, a config constant); the schema says why.
  Count  a count of units. `per_stay` is the most units one stay can contribute (1 for stays, top_k for
         stay x test pairs, ...). `total` names the total the count is part of, so the complement
         (total - count) is checked as well.
  Rate   the mean of a per-unit value bounded in [lo, hi] over `denom` units; a share when lo=0, hi=1.
         u = (value - lo) / (hi - lo) and u x denom is a count of units (exact for a share, a lower
         bound on the number of units that differ from `lo` for any other bounded mean). Both u x denom
         and (1 - u) x denom are checked, so `validity x explanations` and its complement are covered.
  Stat   any other statistic (mean, median, AUROC, percentile, CI, paired difference) over `denom`
         units; released only if `denom` and every count in `need` are known and not small.
  When   a row-dependent role (e.g. `mean` is a share for hit@1 rows and a plain Stat for ndcg rows).

A count c of units with at most m units per stay is SMALL if 1 <= ceil(c / m) <= min_cell - 1, i.e. it
may describe 1..min_cell-1 stays. Zeros are released (they disclose no individual).

Suppression (sanitize mode, raw values)
  1. primary:     a Count/Rate/Stat cell that is small, has a small complement, or whose denominator is
                  small or unknown is replaced by "suppressed"; its `deps` (CIs, differences) follow.
  2. linked:      cells that carry the same quantity (same `qid`, e.g. `n` of one action that every
                  method shares) are suppressed together.
  3. additive:    for every group of quantities that add up to a known total (actions -> all
                  explanations, quintiles -> all ranked stays, edge types -> all edges, ...) the
                  suppressed members may not be a single cell and their sum (and the sum of their
                  complements) may not be small; otherwise the next-smallest member's row is suppressed
                  (complementary suppression). A suppressed total needs at least one suppressed member.
  4. custom:      table-specific rules (E1: paired differences vs the CRAFT row).
  Steps 2-4 are repeated until nothing changes.

Audit (audit mode, released values only)
  The same rules are re-checked on the released files as an attacker would: every released Count, Rate
  and Stat must pass with the released denominators, linked cells must be all released or all
  suppressed, no additive group may leave a single suppressed member or a small suppressed sum, and a
  released rate must not lack a denominator altogether.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import Any, Callable

import numpy as np
import pandas as pd

SUPPRESSED = "suppressed"
EPS = 1e-6


class _Marker:
    def __init__(self, name):
        self.name = name

    def __repr__(self):
        return self.name


MISSING = _Marker("MISSING")   # the value does not exist anywhere (column / context absent, or NaN)
HIDDEN = _Marker("HIDDEN")     # the value exists but is suppressed in the released files (audit mode)


# ----------------------------------------------------------------------------- column roles
@dataclass(frozen=True)
class Key:
    """Identifier column; never a count."""


@dataclass(frozen=True)
class Meta:
    why: str


@dataclass(frozen=True)
class Count:
    total: str | None = None
    per_stay: Any = 1
    qid: tuple | None = None
    deps: tuple = ()


@dataclass(frozen=True)
class Rate:
    denom: str
    lo: Any = 0.0
    hi: Any = 1.0
    per_stay: Any = 1
    qid: tuple | None = None
    deps: tuple = ()


@dataclass(frozen=True)
class Stat:
    denom: str
    need: tuple = ()
    deps: tuple = ()


@dataclass(frozen=True)
class When:
    column: str
    predicate: Callable[[Any], bool]
    then: Any
    other: Any


@dataclass
class TableSchema:
    name: str
    columns: dict
    patterns: dict = field(default_factory=dict)      # column-name regex -> role

    def role(self, col: str):
        if col in self.columns:
            return self.columns[col]
        for p, r in self.patterns.items():
            if re.fullmatch(p, str(col)):
                return r
        return None

    def undeclared(self, columns) -> list[str]:
        return [str(c) for c in columns if self.role(str(c)) is None]


@dataclass
class Table:
    id: str                    # relative path, plus '#part' for a table inside a JSON file
    schema: TableSchema
    vars: dict                 # path variables (D, split)
    df: pd.DataFrame
    mask: pd.DataFrame = None  # True = suppressed
    reasons: dict = field(default_factory=dict)

    def __post_init__(self):
        self.df = self.df.reset_index(drop=True)
        if self.mask is None:
            self.mask = pd.DataFrame({c: self.df[c].astype(str).eq(SUPPRESSED) for c in self.df.columns},
                                     index=self.df.index)
        self.mask = self.mask.astype(bool)


@dataclass
class Member:
    cells: list                 # carriers (table id, row, column); [] = a virtual remainder never released
    value: Any                  # float, or None if unknown (audit: hidden)
    comp: Any = None            # complement (float), None if not applicable / unknown
    per_stay: int = 1


@dataclass
class Group:
    name: str
    members: list
    total_cells: list = field(default_factory=list)   # cells that release the total (may be empty)
    assumed_known: bool = False                        # the total is public or derivable elsewhere
    total_value: Any = None                            # numeric total if computable (audit uses it)
    total_comp: Any = None


def _float(v):
    if v is None or isinstance(v, _Marker):
        return None
    if isinstance(v, (bool, np.bool_)):
        return float(v)
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return None if math.isnan(f) else f


# ----------------------------------------------------------------------------- engine
class Engine:
    """Applies (mode='sanitize') or re-checks (mode='audit') the rules on a bundle of tables."""

    def __init__(self, tables: dict, cfg: dict, k: int, mode: str, context_fn=None, relations=(), customs=()):
        assert mode in ("sanitize", "audit")
        self.tables, self.cfg, self.k, self.mode = tables, cfg, int(k), mode
        self.relations, self.customs = list(relations), list(customs)
        self.violations: list[str] = []
        self.notes: list[str] = []
        self._qidx: dict = {}
        self.ctx = context_fn(self) if context_fn else {}

    # ------------------------------------------------------------------ helpers
    def cfgval(self, path: str):
        node = self.cfg
        for p in path.split("."):
            node = node[p]
        return node

    def per_stay(self, spec) -> int:
        if isinstance(spec, str) and spec.startswith("cfg:"):
            spec = self.cfgval(spec[4:])
        return max(1, int(spec))

    def small(self, c, m: int = 1) -> bool:
        """c units (at most m per stay) may describe 1..k-1 stays."""
        c = _float(c)
        if c is None or c <= EPS:
            return False
        return math.ceil(c / m - EPS) <= self.k - 1

    def role(self, t: Table, r: int, c: str):
        role = t.schema.role(c)
        while isinstance(role, When):
            role = role.then if role.predicate(t.df.at[r, role.column]) else role.other
        return role

    def masked(self, t: Table, r: int, c: str) -> bool:
        return bool(t.mask.at[r, c]) if c in t.mask.columns else False

    def value(self, t: Table, r: int, c: str):
        if c not in t.df.columns:
            return MISSING
        if self.mode == "audit" and self.masked(t, r, c):
            return HIDDEN
        f = _float(t.df.at[r, c])
        return MISSING if f is None else f

    def ctxval(self, t: Table, name: str, split: str | None = None):
        key = (t.vars.get("D"), split or t.vars.get("split"))
        return self.ctx.get(key, {}).get(name, MISSING)

    def eval(self, expr: str, t: Table, r: int):
        """'a|b' = first known alternative; 'a-b'; 'a*b'; atoms: number, column, cfg:x.y, ctx:name,
        ctx[split]:name. Returns a float, MISSING or HIDDEN."""
        out = MISSING
        for alt in str(expr).split("|"):
            v = self._eval_sum(alt.strip(), t, r)
            if v is HIDDEN:
                out = HIDDEN
            elif v is not MISSING:
                return v
        return out

    @staticmethod
    def _combine(vals, op):
        if any(v is MISSING for v in vals):
            return MISSING
        if any(v is HIDDEN for v in vals):
            return HIDDEN
        return op(vals)

    def _eval_sum(self, expr, t, r):
        vals = [self._eval_prod(p.strip(), t, r) for p in expr.split("-")]
        return self._combine(vals, lambda v: v[0] - sum(v[1:]))

    def _eval_prod(self, expr, t, r):
        vals = [self._atom(p.strip(), t, r) for p in expr.split("*")]
        return self._combine(vals, lambda v: float(np.prod(v)))

    def _atom(self, tok, t, r):
        if re.fullmatch(r"\d+(\.\d*)?", tok):
            return float(tok)
        if tok.startswith("cfg:"):
            return float(self.cfgval(tok[4:]))
        m = re.fullmatch(r"ctx(?:\[(\w+)\])?:(.+)", tok)
        if m:
            v = self.ctxval(t, m.group(2), m.group(1))
            if isinstance(v, _Marker):
                return v
            f = _float(v)
            return MISSING if f is None else f
        return self.value(t, r, tok)

    def bound(self, spec, t, r):
        if spec is None:
            return None
        if isinstance(spec, (int, float)):
            return float(spec)
        v = self.eval(spec, t, r)
        return None if isinstance(v, _Marker) else v

    # ------------------------------------------------------------------ primary rule of one cell
    def check_cell(self, t: Table, r: int, c: str, role) -> str | None:
        """Reason why this released cell may reveal a small count (None = fine). No values in reasons."""
        v = _float(t.df.at[r, c])
        if v is None:
            return None
        if isinstance(role, Count):
            m = self.per_stay(role.per_stay)
            if self.small(v, m):
                return "count in 1..k-1"
            if role.total:
                tot = self.eval(role.total, t, r)
                if not isinstance(tot, _Marker) and self.small(tot - v, m):
                    return "complement of count in 1..k-1"
            return None
        if isinstance(role, Rate):
            m = self.per_stay(role.per_stay)
            n = self.eval(role.denom, t, r)
            if n is MISSING:
                return "denominator unknown"
            if n is HIDDEN:
                return None
            if self.small(n, m):
                return "denominator in 1..k-1"
            lo, hi = self.bound(role.lo, t, r), self.bound(role.hi, t, r)
            if lo is None or hi is None:
                return "bounds unknown"
            u = (v - lo) / (hi - lo) if hi > lo else 0.0
            if u < -EPS or u > 1 + EPS:
                return "value outside declared bounds"
            x = round(u * n, 6)
            if self.small(x, m) or self.small(n - x, m):
                return "rate x denominator reveals a count in 1..k-1"
            return None
        if isinstance(role, Stat):
            for expr in (role.denom,) + tuple(role.need):
                n = self.eval(expr, t, r)
                if n is MISSING:
                    return "denominator unknown"
                if n is HIDDEN:
                    continue
                if self.small(n, 1):
                    return "statistic over 1..k-1 stays"
            return None
        return None

    # ------------------------------------------------------------------ suppression primitives
    def suppress(self, t: Table, r: int, cols, reason: str) -> bool:
        changed = False
        stack = list(cols)
        while stack:
            c = stack.pop()
            if c not in t.df.columns or self.masked(t, r, c):
                continue
            role = self.role(t, r, c)
            if isinstance(role, (Key, Meta)):
                continue
            t.mask.at[r, c] = True
            t.reasons[(r, c)] = reason
            changed = True
            stack += [d for d in getattr(role, "deps", ()) if d in t.df.columns]
        return changed

    def suppress_row(self, t: Table, r: int, reason: str) -> bool:
        return self.suppress(t, r, list(t.df.columns), reason)

    def enforce(self, cells, reason: str) -> bool:
        """Cells that must be suppressed: sanitize suppresses them; audit reports released ones."""
        changed = False
        for tid, r, c in cells:
            t = self.tables[tid]
            if self.mode == "sanitize":
                changed |= self.suppress(t, r, [c], reason)
            elif c in t.df.columns and not self.masked(t, r, c) and _float(t.df.at[r, c]) is not None:
                self.violations.append(f"{tid}: column {c} row {r + 1}: {reason}")
        return changed

    def cell_masked(self, cell) -> bool:
        tid, r, c = cell
        return self.masked(self.tables[tid], r, c)

    # ------------------------------------------------------------------ quantity ids
    def qid_index(self) -> dict:
        idx: dict = {}
        for tid, t in self.tables.items():
            for r in range(len(t.df)):
                rowvars = {**{str(k): v for k, v in t.df.iloc[r].items()}, **t.vars}
                for c in t.df.columns:
                    role = self.role(t, r, c)
                    q = getattr(role, "qid", None)
                    if q:
                        key = tuple(str(p).format(**rowvars) for p in q)
                        idx.setdefault(key, []).append((tid, r, c))
        return idx

    def cells_of(self, qid: tuple) -> list:
        return self._qidx.get(tuple(str(p) for p in qid), [])

    def carried(self, tid: str, r: int, c: str):
        """(count, complement) carried by a Count or Rate cell; None where unknown (or hidden in audit)."""
        t = self.tables[tid]
        role = self.role(t, r, c)
        v = self.value(t, r, c)
        if isinstance(v, _Marker):
            return None, None
        if isinstance(role, Count):
            tot = self.eval(role.total, t, r) if role.total else MISSING
            return v, (tot - v if not isinstance(tot, _Marker) else None)
        if isinstance(role, Rate):
            n = self.eval(role.denom, t, r)
            lo, hi = self.bound(role.lo, t, r), self.bound(role.hi, t, r)
            if isinstance(n, _Marker) or lo is None or hi is None:
                return None, None
            u = (v - lo) / (hi - lo) if hi > lo else 0.0
            return round(u * n, 6), round((1 - u) * n, 6)
        return v, None

    # ------------------------------------------------------------------ passes
    def _primary(self):
        for tid, t in self.tables.items():
            bad = t.schema.undeclared(t.df.columns)
            if bad:
                self.violations.append(f"{tid}: undeclared column(s) {bad}")
            for r in range(len(t.df)):
                for c in t.df.columns:
                    if self.masked(t, r, c):
                        continue
                    role = self.role(t, r, c)
                    if role is None or isinstance(role, (Key, Meta)):
                        continue
                    reason = self.check_cell(t, r, c, role)
                    if reason:
                        if self.mode == "sanitize":
                            self.suppress(t, r, [c], reason)
                        else:
                            self.violations.append(f"{tid}: column {c} row {r + 1}: {reason}")

    def _links(self) -> bool:
        changed = False
        for qid, cells in self._qidx.items():
            ms = [self.cell_masked(x) for x in cells]
            if any(ms) and not all(ms):
                changed |= self.enforce(cells, f"linked to a suppressed cell ({qid[0]})")
        return changed

    def _member_masked(self, m: Member) -> bool:
        return (not m.cells) or any(self.cell_masked(x) for x in m.cells)

    @staticmethod
    def refs(role) -> set:
        """Column names used in the denominator / need / total expressions of a role."""
        exprs = [getattr(role, a, None) for a in ("denom", "total", "lo", "hi")] + list(getattr(role, "need", ()))
        out = set()
        for e in exprs:
            if isinstance(e, str):
                out |= {tok.strip() for tok in re.split(r"[|*-]", e) if tok.strip()}
        return out

    def _suppress_member(self, m: Member, reason: str) -> bool:
        """Secondary suppression of a member: its carrier cells, their deps, and every statistic of the
        same row computed over the hidden quantity (e.g. edits_mean over validity x n)."""
        changed = False
        for tid, r, c in m.cells:
            t = self.tables[tid]
            todo, done = [c], set()
            while todo:
                x = todo.pop()
                if x in done:
                    continue
                done.add(x)
                changed |= self.suppress(t, r, [x], reason)
                todo += [y for y in t.df.columns if y not in done and x in self.refs(self.role(t, r, y))]
        return changed

    def _groups(self) -> bool:
        changed = False
        for rel in self.relations:
            for g in rel(self):
                changed |= self._group(g)
        return changed

    @staticmethod
    def _smallest(members):
        pos = [m for m in members if (_float(m.value) or 0) > EPS] or list(members)
        return min(pos, key=lambda m: _float(m.value) if _float(m.value) is not None else math.inf)

    def _group(self, g: Group) -> bool:
        if not g.members:
            return False
        tot_masked = bool(g.total_cells) and any(self.cell_masked(x) for x in g.total_cells)
        known = g.assumed_known or (bool(g.total_cells) and not tot_masked)
        # a virtual remainder hides something unless it is known to be 0
        S = [m for m in g.members if self._member_masked(m)
             and (m.cells or _float(m.value) is None or _float(m.value) > EPS)]
        U = [m for m in g.members if not self._member_masked(m)]
        ps = max([m.per_stay for m in g.members] + [1])
        if self.mode == "audit":
            if known:
                if len(g.members) > 1 and len(S) == 1 and S[0].cells:
                    self.violations.append(f"{g.name}: one suppressed cell is recoverable by subtraction")
                tv = _float(g.total_value)
                if tv is not None and any(self._member_masked(m) for m in g.members) and \
                        all(_float(m.value) is not None for m in U):
                    if self.small(tv - sum(m.value for m in U), ps):
                        self.violations.append(f"{g.name}: suppressed cells sum to a count in 1..k-1")
                    tc = _float(g.total_comp)
                    if tc is not None and all(_float(m.comp) is not None for m in U):
                        if self.small(tc - sum(m.comp for m in U), ps):
                            self.violations.append(f"{g.name}: complements of suppressed cells sum to 1..k-1")
            elif tot_masked and not S and U:
                self.violations.append(f"{g.name}: suppressed total is recoverable as the sum of its members")
            return False
        # sanitize
        if known:
            sv = sum(_float(m.value) or 0.0 for m in S)
            comps = [_float(m.comp) for m in S]
            sc = sum(comps) if all(c is not None for c in comps) else None
            bad = (len(g.members) > 1 and len(S) == 1) or self.small(sv, ps) or (sc is not None and self.small(sc, ps))
            if not bad:
                return False
            if U:
                return self._suppress_member(self._smallest(U), f"complementary suppression ({g.name})")
            if g.total_cells and not g.assumed_known and not tot_masked:
                return self.enforce(g.total_cells, f"complementary suppression of total ({g.name})")
            self.notes.append(f"{g.name}: every member suppressed; the total is public or released elsewhere")
            return False
        if tot_masked and not S and U:
            return self._suppress_member(self._smallest(U), f"total suppressed ({g.name})")
        return False

    def run(self, max_iter: int = 500):
        self._qidx = self.qid_index()
        self._primary()
        if self.mode == "audit":
            self._links()
            self._groups()
            for f in self.customs:
                f(self)
            return self
        for _ in range(max_iter):
            changed = self._links()
            changed |= self._groups()
            for f in self.customs:
                changed |= bool(f(self))
            if not changed:
                self._mask_empty_cells_of_suppressed_rows()
                return self
        raise RuntimeError("suppression did not converge")

    def _mask_empty_cells_of_suppressed_rows(self):
        """An empty statistic next to a suppressed count reveals that the count is 0 (e.g. no valid
        explanation -> no mean); in rows with any suppressed cell, empty cells are marked suppressed too."""
        for t in self.tables.values():
            for r in range(len(t.df)):
                if not t.mask.iloc[r].any():
                    continue
                for c in t.df.columns:
                    role = self.role(t, r, c)
                    if not isinstance(role, (Key, Meta)) and _float(t.df.at[r, c]) is None and not self.masked(t, r, c):
                        t.mask.at[r, c] = True
                        t.reasons[(r, c)] = "empty cell in a suppressed row"

    def suppressed_cells(self) -> dict:
        return {tid: int(t.mask.values.sum()) for tid, t in self.tables.items()}


def released_frame(t: Table) -> pd.DataFrame:
    """The table as it may be released: suppressed cells replaced by the SUPPRESSED marker; integral
    values of Count columns written as integers."""
    out = t.df.astype(object).copy()
    for c in out.columns:
        if isinstance(t.schema.role(c), Count):
            out[c] = pd.Series([int(v) if _float(v) is not None and float(v).is_integer() else v
                                for v in out[c]], index=out.index, dtype=object)
        out.loc[t.mask[c].to_numpy(), c] = SUPPRESSED
    return out
