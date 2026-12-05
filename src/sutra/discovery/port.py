"""Porting a composition from one edition to another through their reference alignment.

A composition found in a translation (a participant thread, for instance) becomes a composition
of the original edition: the original units aligned with its members, in the original's own
order. Original units between two ported members join the span when no translation unit is
aligned with them and the translation members on either side belong to one continuous run, as
when the translation merges verses or omits one. Otherwise the original skips them, with the
reason as gap evidence: the gap the translation composition already had, or original units whose
translation counterparts lie outside the composition. The ported span is then vectorized in the
original's own embedding space by pooling its units' vectors.
"""

import bisect


def port(members, gaps, mapping, aligned, texted, min_coverage):
    """members: translation unit ids in order; gaps: {index i: evidence} for the gap between
    members[i] and members[i + 1]; mapping: translation unit -> original unit ids; aligned: the
    original units with any translation counterpart; texted: (position, unit id) of the original's
    units with text, sorted by position; min_coverage: share of members that must map.

    Returns None below min_coverage, else {"units": original ids in order, "gap_evidence": one
    per place the original span skips text, "coverage", "unmapped", "filled", "inversions"}."""
    positions = {u: p for p, u in texted}
    run_of, run = [], 0
    for i in range(len(members)):
        run_of.append(run)
        if i in gaps:
            run += 1
    placed, unmapped = {}, []
    for k, unit in enumerate(members):
        targets = [t for t in mapping.get(unit, ()) if t in positions]
        if not targets:
            unmapped.append(unit)
        for t in targets:
            placed.setdefault(t, []).append(k)
    coverage = 1 - len(unmapped) / len(members) if members else 0.0
    if not placed or coverage < min_coverage:
        return None
    order = sorted(placed, key=positions.get)
    # Translation order against original order: how often a later original unit comes from an earlier member.
    firsts = [min(placed[u]) for u in order]
    inversions = sum(1 for a, b in zip(firsts, firsts[1:]) if b < a)
    pos_list = [p for p, _ in texted]
    units, evidence, filled = [order[0]], [], []
    for a, b in zip(order, order[1:]):
        lo, hi = bisect.bisect_right(pos_list, positions[a]), bisect.bisect_left(pos_list, positions[b])
        between = [texted[i][1] for i in range(lo, hi)]
        if between:
            ka, kb = max(placed[a]), min(placed[b])
            same_run = run_of[min(ka, kb)] == run_of[max(ka, kb)]
            if same_run and not any(u in aligned for u in between):
                units += between
                filled += between
            else:
                crossed = [gaps[i] for i in range(min(ka, kb), max(ka, kb)) if i in gaps]
                evidence.append({"ported_gap": crossed[0], "omitted": len(between)} if crossed else
                                {"outside": "the translation counterparts of these units are not in the composition",
                                 "omitted": len(between)})
        units.append(b)
    return {"units": units, "gap_evidence": evidence, "coverage": round(coverage, 6), "unmapped": unmapped,
            "filled": filled, "inversions": inversions}
