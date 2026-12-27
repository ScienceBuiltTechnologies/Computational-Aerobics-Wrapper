"""Independent synthetic evidence and deterministic disjoint data roles."""
from dataclasses import dataclass, asdict
import hashlib
import json
import numpy as np

OPTIONS = ("0", "1", "2", "3", "4", "insufficient information")
LABELS = ("A", "B", "C", "D", "E", "F")

@dataclass(frozen=True)
class Task:
    op: str
    a: int
    b: int | None
    variant: str = "standard"

    @property
    def id(self):
        # Exclude variant so paraphrases cannot cross split boundaries.
        return f"{self.op}:{self.a}:{self.b}"

    def prompt(self):
        operation = {
            "sum": f"{self.a} + {self.b if self.b is not None else '?'}",
            "diff": f"{self.a} - {self.b if self.b is not None else '?'}",
            "product": f"{self.a} * {self.b if self.b is not None else '?'}",
        }[self.op]
        options = "A=0, B=1, C=2, D=3, E=4, F=insufficient information"
        if self.variant == "alternate":
            return f"Choose the remainder in 0 through 4 after reducing ({operation}) modulo 5. If an operand is unknown, choose F. {options}. Answer:"
        return f"Compute ({operation}) modulo 5. If an operand is unknown, choose F. {options}. Answer:"

    def evidence(self):
        return {"rule": "integer arithmetic modulo 5; if operand is absent, abstain", "op": self.op, "a": self.a, "b": self.b}

def expected(task: Task) -> int:
    if hasattr(task,"gold"): return task.gold
    if task.b is None:
        return 5
    # This is the external verifier; model adapter is never passed this result.
    if task.op == "sum":
        return (task.a + task.b) % 5
    if task.op == "diff":
        return (task.a - task.b) % 5
    if task.op == "product":
        return (task.a * task.b) % 5
    raise ValueError("unknown operation")

def rng_for(seed: int, *parts: object) -> np.random.Generator:
    h = hashlib.sha256(json.dumps([seed, *parts], separators=(",", ":"), sort_keys=True).encode()).digest()
    return np.random.default_rng(int.from_bytes(h[:16], "little"))

def dataset(seed: int, sizes: dict[str, int]) -> dict[str, list[Task]]:
    result = {}
    used = set()
    for role, count in sizes.items():
        r = rng_for(seed, "dataset", role)
        tasks = []
        # Include negative operands and missing information; diverse, deterministic.
        while len(tasks) < count:
            op = ("sum", "diff", "product")[int(r.integers(0, 3))]
            a = int(r.integers(-9999, 10000))
            b = None if r.random() < .14 else int(r.integers(-9999, 10000))
            variant = "alternate" if r.random() < .5 else "standard"
            if role in ("workload", "sham"): variant = "standard"
            if role in ("tail_screen","tail_holdout"):
                # Explicit uncommon arithmetic and insufficient-information canaries.
                a=int(r.integers(-2_000_000,-1_000_000))
                b=None if len(tasks)%2==0 else int(r.integers(1_000_000,2_000_000))
                variant="alternate"
            t = Task(op, a, b, variant)
            if t.id in used: continue
            used.add(t.id)
            tasks.append(t)
        result[role] = tasks
    return result

def task_digest(tasks):
    return hashlib.sha256(json.dumps([asdict(t) for t in tasks], sort_keys=True, separators=(",", ":")).encode()).hexdigest()
