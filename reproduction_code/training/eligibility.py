"""Choose mature TRAIN labels for the pooled fitting stage only."""

import hashlib
import json
from tools.release_runtime import ROOT, read


def apply_fit_cutoff(cohort, horizon):
    """Adjust the private training plan in memory. Never modify the original query plan."""
    key = horizon + "/" + cohort["cohort_id"]
    rule = read(ROOT / "configs/release.json")["training"][key]
    original = cohort["TRAIN_indices"]
    pending = set(map(tuple, rule["pending"]))
    if len(pending) != len(rule["pending"]) or any(i not in original[a] for a, i in pending):
        raise ValueError("Maturity mask does not match the registered TRAIN split")
    eligible = {a: [i for i in ix if (a, i) not in pending] for a, ix in original.items()}
    digest = hashlib.sha256(
        json.dumps(eligible, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    if (
        digest != rule["eligible_indices_sha256"]
        or sum(map(len, eligible.values())) != rule["eligible_count"]
    ):
        raise ValueError("Effective TRAIN sample identity differs")
    cohort["TRAIN_indices"] = eligible
    return dict(
        fit_cutoff_utc=rule["fit_cutoff_utc"],
        excluded=len(pending),
        pooled_train_count=rule["eligible_count"],
    )
