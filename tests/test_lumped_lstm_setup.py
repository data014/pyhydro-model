"""The run table of experiment lumped_lstm_setup builds the settings it promises."""
import numpy as np
import pytest

pytest.importorskip("torch")

from experiments.lumped_lstm_setup import local_seeds, supervise  # noqa: E402
from experiments.lumped_lstm_setup.compare import holm, pairs_of  # noqa: E402
from experiments.lumped_lstm_setup.run import main  # noqa: E402
from experiments.lumped_lstm_setup.runs import (  # noqa: E402
    phase1, phase2, phase3, phase3_lumped_partner, phase4, phase4_regional_partners, phase5,
    phase5_reference, run_config)

FIVE = ["area_km2", "elev_mean", "slope_mean", "drainage_density", "curve_number"]


def _statics(cfg):
    return [c for columns in cfg.static_features.values() for c in columns]


def test_phase1_is_the_full_2x2x2():
    specs = phase1()
    assert len(specs) == 8 and len({s.name for s in specs}) == 8
    assert {(s.init, s.output, s.statics) for s in specs} == {
        (i, o, st) for i in ("kratzert", "pytorch") for o in ("linear", "exp") for st in (True, False)}
    for spec in specs:
        run = run_config(spec)
        cfg = run.gauge_config("LLSTM", "001-X", 1)
        assert run.init == spec.init and cfg.output_activation == spec.output
        assert cfg.dynamic_feature_names == ["prcp(mm/day)", "tmin(C)", "tmax(C)"]
        assert _statics(cfg) == (FIVE if spec.statics else []) and cfg.use_static_features == spec.statics
        assert "longest_flowpath_km" not in _statics(cfg)
        assert (cfg.seq_length, cfg.dropout, cfg.hidden_size, cfg.batch_size, cfg.num_layers) == (365, .3, 256, 256, 1)
        assert cfg.initial_forget_bias == 5 and cfg.gradient_clip_norm == 1 and cfg.outlier_action == "none"
        assert cfg.max_epochs == 30 and cfg.lr_schedule == {1: 1e-3, 11: 5e-4, 21: 1e-4}
        assert cfg.splits == {"train": ("1985-06-01", "1995-05-31"), "test": ("1995-06-01", "2005-05-31")}
        assert run.seeds == (1, 2, 3) and run.loss == "nse_star"
        assert run.run_dir.parts[-3:] == ("lumped_lstm_setup", "phase1", spec.name)
        assert cfg.model_name == ("LSTM-with-statics" if spec.statics else "LSTM") + "-regional-lumped"


def test_phase2_schedules_and_period():
    specs = phase2("pytorch", "exp")
    assert sorted(s.name for s in specs) == sorted(
        f"pytorch_exp_{sc}_{st}" for sc in ("A45", "B50") for st in ("statics", "nostatics"))
    for spec in specs:
        cfg = run_config(spec).gauge_config("LLSTM", "001-X", 1)
        assert cfg.splits == {"train": ("1985-06-01", "2000-05-31"), "test": ("2000-06-01", "2010-05-31")}
        expected = {"A45": (45, {1: 1e-3, 16: 5e-4, 31: 1e-4}),
                    "B50": (50, {1: 1e-3, 16: 5e-4, 31: 2.5e-4, 41: 1.25e-4})}[spec.name.split("_")[2]]
        assert (cfg.max_epochs, cfg.lr_schedule) == expected


def test_smoke_runs_one_epoch_one_seed_elsewhere():
    run = run_config(phase1()[0], smoke=True)
    assert run.epochs == 1 and run.seeds == (1,) and run.run_dir.parent.name == "phase1_smoke"


def test_pairs_change_one_factor():
    pairs = list(pairs_of("1", phase1()))
    assert len(pairs) == 12 and {f for f, _, _ in pairs} == {"init", "output", "statics"}
    for factor, a, b in pairs:
        differs = [k for k in ("init", "output", "statics") if getattr(a, k) != getattr(b, k)]
        assert differs == [factor]
    assert len(list(pairs_of("2", phase2("kratzert", "linear")))) == 4


def test_phase2_needs_the_winner():
    with pytest.raises(SystemExit):
        main(["--phase", "2"])


def test_phase3_discretized_with_the_chosen_setup():
    spec, no_rtt = phase3()
    run = run_config(spec)
    cfg = run.gauge_config("DLSTM", "001-X", 1)
    assert spec.approach == "discretized" and run.approach == "discretized"
    assert run.run_dir.parts[-3:] == ("lumped_lstm_setup", "phase3", "regional-lstm-statics-discretized")
    assert cfg.model_name == "LSTM-with-statics-regional-discretized"
    assert run.init == "kratzert" and cfg.output_activation == "exp"
    assert cfg.dynamic_feature_names == ["prcp(mm/day)", "tmin(C)", "tmax(C)"]
    assert _statics(cfg) == FIVE[:4] + ["relative_travel_time", "curve_number"]
    assert (cfg.seq_length, cfg.dropout, cfg.hidden_size, cfg.batch_size, cfg.num_layers) == (365, .3, 256, 256, 1)
    assert cfg.initial_forget_bias == 5 and cfg.gradient_clip_norm == 1 and cfg.outlier_action == "none"
    assert cfg.max_epochs == 45 and cfg.lr_schedule == {1: 1e-3, 16: 5e-4, 31: 1e-4}
    assert cfg.splits == {"train": ("1985-06-01", "2000-05-31"), "test": ("2000-06-01", "2010-05-31")}
    assert run.seeds == (1, 2, 3) and run.loss == "nse_star"
    partner = phase3_lumped_partner()
    assert (partner.phase, partner.name) == ("phase2", "kratzert_exp_A45_statics")
    assert [(f, a.name, b.name) for f, a, b in pairs_of("3", [partner, spec, no_rtt])] == [
        ("approach", "kratzert_exp_A45_statics", "regional-lstm-statics-discretized-no-rtt"),
        ("travel_time", "regional-lstm-statics-discretized-no-rtt", "regional-lstm-statics-discretized"),
        ("approach+travel_time", "kratzert_exp_A45_statics", "regional-lstm-statics-discretized")]


def test_phase3_no_rtt_differs_only_in_the_static():
    spec, no_rtt = phase3()
    a, b = (run_config(s).gauge_config("DLSTM", "001-X", 1) for s in (spec, no_rtt))
    assert no_rtt.name == "regional-lstm-statics-discretized-no-rtt" and no_rtt.approach == "discretized"
    assert _statics(b) == FIVE and "relative_travel_time" in _statics(a)
    assert run_config(no_rtt).run_dir.parts[-2:] == ("phase3", "regional-lstm-statics-discretized-no-rtt")
    same = ("seq_length", "dropout", "hidden_size", "batch_size", "max_epochs", "lr_schedule", "splits",
            "initial_forget_bias", "gradient_clip_norm", "output_activation", "dynamic_feature_names")
    assert all(getattr(a, k) == getattr(b, k) for k in same)
    ra, rb = run_config(spec), run_config(no_rtt)
    assert (ra.init, ra.seeds, ra.gpu_max_gb, ra.availability_threshold) == (rb.init, rb.seeds, rb.gpu_max_gb,
                                                                              rb.availability_threshold)


# ---------------------------------------------------------------------------------------------------- phase 4
def test_phase4_local_runs_use_the_regional_setup():
    llstm, plain, statics = phase4()
    assert [s.name for s in (llstm, plain, statics)] == ["local-llstm", "local-dlstm-nostatics", "local-dlstm-statics"]
    assert (llstm.seeds, plain.seeds, statics.seeds) == ((1, 2, 3, 4, 5), (1, 2, 3), (1, 2, 3))
    regional = run_config(phase3_lumped_partner()).gauge_config("LLSTM", "001-X", 1)
    same = ("seq_length", "dropout", "hidden_size", "batch_size", "num_layers", "max_epochs", "lr_schedule", "splits",
            "start_date", "end_date", "initial_forget_bias", "gradient_clip_norm", "output_activation", "weight_decay",
            "dynamic_feature_names", "outlier_action")
    for spec in (llstm, plain, statics):
        run = run_config(spec)
        cfg = run.gauge_config(run.models[0], "001-X", 1)
        assert {k: getattr(cfg, k) for k in same} == {k: getattr(regional, k) for k in same}
        assert cfg.max_epochs == 45 and cfg.lr_schedule == {1: 1e-3, 16: 5e-4, 31: 1e-4}
        assert cfg.splits == {"train": ("1985-06-01", "2000-05-31"), "test": ("2000-06-01", "2010-05-31")}
        assert run.init == "kratzert" and cfg.loss_function == "nse" and cfg.model_name == spec.name
        assert run.run_dir.parts[-3:] == ("lumped_lstm_setup", "phase4", spec.name)
        assert cfg.unit_level == ("gauge" if spec is llstm else "mini")
        assert cfg.use_static_features == (spec is statics)
        assert _statics(cfg) == (FIVE[:4] + ["relative_travel_time", "curve_number"] if spec is statics else [])
    for s in [*phase3(), *phase4(), *phase5()]:                           # the limits of CLAUDE.md
        run = run_config(s)
        assert (run.gpu_max_gb, run.gpu_reserve_gb, run.ram_reserve_gb) == (15, 1, 2)
    smoke = run_config(llstm, smoke=True)
    assert (smoke.epochs, smoke.seeds, smoke.run_dir.parent.name) == (1, (1,), "phase4_smoke")


def test_phase4_pairs():
    pairs = [(a.name, b.name) for _, a, b in pairs_of("4", [*phase4_regional_partners(), *phase4()])]
    assert len(pairs) == 7 == len(set(pairs)) and ("local-dlstm-nostatics", "local-dlstm-statics") in pairs


# ---------------------------------------------------------------------------------------------------- phase 5
def test_phase5_changes_only_the_forget_bias():
    reference, specs = phase5_reference(), phase5()
    assert reference == phase4()[0] and [s.name for s in specs] == [f"local-llstm-fgb{b}" for b in range(5)]
    ref_run = run_config(reference)
    ref = vars(ref_run.gauge_config("LLSTM", "001-X", 1))
    assert ref["initial_forget_bias"] == 5
    for bias, spec in enumerate(specs):
        run = run_config(spec)
        cfg = vars(run.gauge_config("LLSTM", "001-X", 1))
        assert {k for k in ref if ref[k] != cfg[k]} == {"initial_forget_bias", "model_name"}
        assert cfg["initial_forget_bias"] == bias and run.seeds == (1, 2, 3)
        assert (run.init, run.models, run.availability_period) == (ref_run.init, ref_run.models,
                                                                    ref_run.availability_period)
        assert run.run_dir.parts[-3:] == ("lumped_lstm_setup", "phase5", spec.name)
    pairs = [(a.name, b.name) for _, a, b in pairs_of("5", [reference, *specs])]
    assert pairs == [("local-llstm", s.name) for s in specs]


@pytest.mark.parametrize("bias", [0.0, 1.0, 2.0, 3.0, 4.0, 5.0])
def test_initial_forget_bias_is_exact(bias, monkeypatch):
    import torch
    from types import SimpleNamespace
    from model import model as model_module
    from model.ealstm import kratzert_init

    def build(*_):
        torch.manual_seed(1)
        return model_module.DiscretizedLSTM(3, 0, 8, [], 0.3, "sum", [1.0], 1.0, bias, "exp")
    monkeypatch.setattr(model_module, "build_model", build)
    base = SimpleNamespace(hidden_size=8, initial_forget_bias=bias)
    model = local_seeds.initial_model(SimpleNamespace(init="kratzert"), None, None, None, base)
    total = model.encoder.bias_ih_l0 + model.encoder.bias_hh_l0
    assert torch.equal(total[8:16], torch.full((8,), bias))
    assert not total[:8].any() and not total[16:].any()
    if bias:                                                              # as before for every bias but 0
        before = kratzert_init(build()).state_dict()
        assert all(torch.equal(v, before[k]) for k, v in model.state_dict().items())


def test_holm():
    assert holm([0.01, 0.04, 0.03]).tolist() == pytest.approx([0.03, 0.06, 0.06])


def test_lock_and_atomic_files(tmp_path):
    with local_seeds.file_lock(tmp_path / "x.lock"):
        with pytest.raises(local_seeds.AlreadyRunning):
            with local_seeds.file_lock(tmp_path / "x.lock"):
                pass
    with local_seeds.file_lock(tmp_path / "x.lock"):                     # free again
        pass
    local_seeds.save_npz(tmp_path / "a.npz", v=np.arange(3))
    assert local_seeds.read_npz(tmp_path / "a.npz")["v"].tolist() == [0, 1, 2]
    (tmp_path / "bad.npz").write_bytes(b"half a file")
    assert local_seeds.read_npz(tmp_path / "bad.npz") is None and local_seeds.read_npz(tmp_path / "no.npz") is None


def test_changed_settings_are_refused(tmp_path):
    class Cfg:
        run_dir = tmp_path
    local_seeds.write_config(tmp_path, {"epochs": 45, "gpu_max_gb": 5.5})
    local_seeds.check_same_settings(Cfg, {"epochs": 45, "gpu_max_gb": 3.0})      # memory limits may change
    with pytest.raises(SystemExit):
        local_seeds.check_same_settings(Cfg, {"epochs": 30, "gpu_max_gb": 5.5})


def test_logon_entry(tmp_path):
    path = supervise.install_logon(folder=tmp_path)
    text = path.read_text(encoding="utf-16")
    assert "experiments.lumped_lstm_setup.supervise" in text and "--smoke" not in text
    assert supervise.remove_logon(tmp_path) and not supervise.remove_logon(tmp_path)


def test_supervisor_gives_up_only_without_progress(tmp_path, monkeypatch):
    run = supervise.Job(phase4()[0], 1, True, tmp_path)
    done = iter([0, 5, 5, 5, 5])                                          # progress before the second crash only
    monkeypatch.setattr(run, "n_done", lambda: next(done))

    class Dead:
        def poll(self):
            return 1
    states = []
    for _ in range(5):
        run.proc = Dead()
        run.poll(lambda text: None)
        states.append(run.over)
    assert states == [False, False, False, False, True]


def test_jobs_alternate_the_discretized_runs(tmp_path):
    jobs = [(j.name, j.n_seeds) for j in supervise.make_jobs(False, tmp_path)]
    plain, statics = "local-dlstm-nostatics", "local-dlstm-statics"
    assert jobs == [("local-llstm", 5), (plain, 1), (statics, 1), (plain, 2), (statics, 2), (plain, 3), (statics, 3)]
    assert [j.n_seeds for j in supervise.make_jobs(True, tmp_path)] == [1, 1, 1]
