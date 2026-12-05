from contextlib import contextmanager
from dataclasses import dataclass, field
from time import perf_counter, process_time


@dataclass
class BudgetLedger:
    candidate_budget: int | None = None
    time_budget: float | None = None
    started: float = field(default_factory=perf_counter)
    cpu_started: float = field(default_factory=process_time)
    proposals_issued: int = 0
    proposals_started: int = 0
    proposals_completed: int = 0
    initial_tours: int = 0
    objective_calls: int = 0
    delta_checks: int = 0
    accepted_2opt_moves: int = 0
    edge_queries: int = 0
    unique_edge_scores: int = 0
    instance_encodes: int = 0
    solution_encodes: int = 0
    metric_calls: int = 0
    accepted_states: int = 0
    same_as_parent: int = 0
    stages: dict = field(default_factory=dict)
    _active_stages: list = field(default_factory=list)
    events: list = field(default_factory=list)
    seen: set = field(default_factory=set)
    best_cost: float | None = None
    best_tour: object = None

    @property
    def deadline(self):
        return self.started+self.time_budget if self.time_budget is not None else float("inf")

    def expired(self):
        return perf_counter()>=self.deadline

    @contextmanager
    def stage(self,key):
        t = perf_counter()
        self._active_stages.append([key,0.])
        try:
            yield
        finally:
            elapsed = perf_counter()-t
            _,nested = self._active_stages.pop()
            self.stages[key] = self.stages.get(key,0.)+elapsed-nested
            if self._active_stages:
                self._active_stages[-1][1] += elapsed

    def record(self,kind,tour,cost):
        t = perf_counter()
        if t>self.deadline:
            return False
        if kind=="candidate":
            self.proposals_completed += 1
            self.seen.add(tuple(tour))
        if self.best_cost is None or cost<self.best_cost-1e-10:
            self.best_tour,self.best_cost = tour.copy(),cost
        self.events.append(dict(kind=kind,seconds=t-self.started,issued=self.proposals_issued,
                                completed=self.proposals_completed,started=self.proposals_started,cost=cost,best=self.best_cost))
        return True

    def finish(self):
        elapsed = perf_counter()-self.started
        counts = {k:v for k,v in vars(self).items() if type(v) is int}
        return dict(**counts,unique_tours=len(self.seen),elapsed=elapsed,cpu_time=process_time()-self.cpu_started,
                    deadline_overrun=max(0.,elapsed-self.time_budget) if self.time_budget is not None else 0.,
                    stopped_reason="wall_clock" if self.expired() else "candidate_budget",
                    stages=dict(self.stages,other=max(0.,elapsed-sum(self.stages.values()))),
                    events=self.events,best_cost=self.best_cost,
                    best_tour=self.best_tour.tolist() if self.best_tour is not None else None)
