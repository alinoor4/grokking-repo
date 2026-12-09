import pytest
import torch

from grok import (GrokTransformer, decay_factor, group_norms, group_of, make_dataset,
                  project_total_norm_, run_experiment, update_streak)

TINY = dict(op="div", p=11, d_model=16, steps=60, eval_every=20, verbose=False)


def tiny_model():
    return GrokTransformer(13, d_model=16, n_layers=2, n_heads=4)


def test_dataset_div():
    p = 11
    seqs, vocab, OP, EQ = make_dataset("div", p)
    assert seqs.shape == (p * (p - 1), 5)
    a, b, c = seqs[:, 0], seqs[:, 2], seqs[:, 4]
    assert ((c * b) % p == a).all()
    assert (OP, EQ, vocab) == (p, p + 1, p + 2)
    assert (seqs[:, 1] == OP).all() and (seqs[:, 3] == EQ).all()


def test_every_parameter_has_a_group():
    groups = {group_of(name) for name, _ in tiny_model().named_parameters()}
    assert groups == {"embedding", "positional", "layernorm", "attention", "mlp", "head"}
    with pytest.raises(KeyError):
        group_of("mystery.weight")


def test_group_norms_add_up():
    m = tiny_model()
    total, groups = group_norms(m)
    assert sum(v ** 2 for v in groups.values()) == pytest.approx(total ** 2, rel=1e-12)
    direct = sum(float(p.detach().double().pow(2).sum()) for p in m.parameters()) ** 0.5
    assert total == pytest.approx(direct, rel=1e-12)


def test_projection_hits_target():
    m = tiny_model()
    project_total_norm_(m, 7.0)
    assert group_norms(m)[0] == pytest.approx(7.0, rel=1e-5)


def test_decay_factor_matches_adamw():
    # The grad must be a real zero tensor: AdamW skips parameters whose grad is None.
    p = torch.nn.Parameter(torch.ones(1))
    opt = torch.optim.AdamW([p], lr=1e-3, weight_decay=1.0, betas=(0.9, 0.98))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / 10))
    for step in range(300):
        p.grad = torch.zeros_like(p)
        opt.step()
        sched.step()
        if step in (0, 9, 99, 299):  # logged step s is recorded after s+1 optimizer steps
            assert p.item() == pytest.approx(decay_factor(step, 1e-3, 1.0), abs=1e-5)


def test_same_seed_same_history():
    assert run_experiment(seed=3, **TINY)["history"] == run_experiment(seed=3, **TINY)["history"]


def test_logged_steps_and_decay_reference():
    r = run_experiment(**TINY)
    h = r["history"]
    assert h["step"] == [0, 20, 40, 59]
    assert h["decay_factor"] == pytest.approx([decay_factor(s, 1e-3, 1.0) for s in h["step"]], rel=1e-9)
    assert not r["stopped_early"] and r["steps_run"] == 60


def test_norm_projection_pins_total_norm():
    r = run_experiment(norm_alpha=0.5, weight_decay=0.0, **TINY)
    init = r["init"]["weight_norm"]
    assert r["target_norm"] == pytest.approx(0.5 * init)
    assert r["history"]["weight_norm"] == pytest.approx([0.5 * init] * 4, rel=1e-5)


def test_early_stop():
    r = run_experiment(early_stop_patience=2, early_stop_threshold=0.0, **TINY)  # val_acc >= 0 always
    assert r["stopped_early"] and r["steps_run"] == 21 and r["history"]["step"] == [0, 20]


def test_update_streak():
    streak, seen = 0, []
    for acc in (0.5, 0.99, 1.0, 0.98, 0.99, 0.995, 1.0):  # threshold is inclusive
        streak = update_streak(streak, acc, 0.99)
        seen.append(streak)
    assert seen == [0, 1, 2, 0, 1, 2, 3]
