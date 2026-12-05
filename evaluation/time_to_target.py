def quality(cost,initial,reference=None):
    return 100*(cost/(initial if reference is None else reference)-1)


def budget_rows(trace,kind,caps,targets,reference=None,*,candidate_axis="issued"):
    events = [r for r in trace["events"] if r["kind"] in ("initial","nearest_neighbor","candidate")]
    initial = next((r["cost"] for r in events if r["kind"]=="initial"),None)
    fixed,hits = [],[]
    axis = candidate_axis if kind=="candidate" else "seconds"
    for cap in caps:
        available = [r for r in events if r[axis]<=cap]
        last = available[-1] if available else None
        best = last["best"] if last else None
        value = quality(best,initial,reference) if best is not None and (initial or reference) else None
        fixed.append(dict(budget_kind=kind,cap=cap,best_cost=best,initial_cost=initial,
                          quality_pct=value,quality_basis="reference_gap" if reference else "relative_to_initial",
                          completed=last["completed"] if last else 0))
    cap = max(caps)
    for target in targets:
        threshold = reference*(1+target/100) if reference is not None else (
                    initial*(1-target/100) if initial is not None else None)
        hit = next((r for r in events if threshold is not None and r["best"]<=threshold and r[axis]<=cap),None)
        hits.append(dict(budget_kind=kind,cap=cap,target_pct=target,
            target_basis="reference_gap" if reference else "relative_improvement",
            initial_cost=initial,threshold=threshold,hit=hit is not None,censored=hit is None,
            initial_hit=hit is not None and hit["issued"]==0,
            hit_at=hit[axis] if hit else None,capped_effort=hit[axis] if hit else cap))
    return fixed,hits
