from check_v1 import compare

STEPS = list(range(0, 1000, 100))


def hist(val_start=5, final_val=1.0):
    """train_acc reaches 1.0 at step 200; val_acc is 0.5, 0.9, 0.99 at three consecutive logged steps
    from index val_start, then final_val (val_start=None: validation never rises)."""
    val = [0.01] * 10
    if val_start is not None:
        val[val_start:val_start + 3] = [0.5, 0.9, 0.99]
        val[val_start + 3:] = [final_val] * (7 - val_start)
    return {"step": STEPS, "train_acc": [0.1, 0.5] + [1.0] * 8, "val_acc": val}


def test_identical_run_passes():
    assert compare("t", "v1", hist(), hist())


def test_events_may_move_by_one_eval_but_not_two():
    assert compare("t", "v1", hist(val_start=6), hist(val_start=5))  # +100 steps
    assert not compare("t", "v1", hist(val_start=7), hist(val_start=5))  # +200 steps


def test_never_reached_must_match():
    assert compare("t", "v1", hist(val_start=None), hist(val_start=None))
    assert not compare("t", "v1", hist(val_start=None), hist(val_start=5))
    assert not compare("t", "v1", hist(val_start=5), hist(val_start=None))


def test_final_accuracy_must_agree_within_001():
    assert compare("t", "v1", hist(final_val=0.995), hist(final_val=1.0))
    assert not compare("t", "v1", hist(final_val=0.98), hist(final_val=1.0))


def test_different_logged_steps_fail():
    other = hist()
    other["step"] = [s + 1 for s in STEPS]
    assert not compare("t", "v1", other, hist())


def test_non_converged_v1_skips_final_accuracy():
    ref = {"step": STEPS, "train_acc": [0.15] * 10, "val_acc": [0.10] * 10}
    new = {"step": STEPS, "train_acc": [0.22] * 10, "val_acc": [0.16] * 10}
    assert compare("t", "v1", new, ref)


def test_non_converged_v1_still_checks_events():
    ref = {"step": STEPS, "train_acc": [0.15] * 10, "val_acc": [0.10] * 10}
    new_train = {"step": STEPS, "train_acc": [0.15] * 9 + [0.99], "val_acc": [0.10] * 10}
    new_val = {"step": STEPS, "train_acc": [0.15] * 10, "val_acc": [0.10] * 9 + [0.50]}
    assert not compare("t", "v1", new_train, ref)
    assert not compare("t", "v1", new_val, ref)
