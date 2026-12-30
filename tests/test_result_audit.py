"""The completion audit must reject logs that overstate protocol completion."""
import copy

import pytest

from scripts.audit_completed_run import check_trials


def test_trial_audit_accepts_success_and_full_length_failure():
    rows = [dict(id="a", success=True, steps=23), dict(id="b", success=False, steps=600)]
    assert check_trials(rows, {"a", "b"}, 600, lambda row: row["id"]) == 1


@pytest.mark.parametrize("fault", ["duplicate", "missing", "unexpected", "early_failure", "bad_success"])
def test_trial_audit_rejects_invalid_completion(fault):
    rows = [dict(id="a", success=True, steps=23), dict(id="b", success=False, steps=600)]
    if fault == "duplicate":
        rows.append(copy.deepcopy(rows[0]))
    elif fault == "missing":
        rows.pop()
    elif fault == "unexpected":
        rows[1]["id"] = "c"
    elif fault == "early_failure":
        rows[1]["steps"] = 599
    else:
        rows[0]["success"] = "false"
    with pytest.raises(ValueError):
        check_trials(rows, {"a", "b"}, 600, lambda row: row["id"])
