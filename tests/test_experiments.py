"""configs/experiments.yaml: one set of settings for the six models, the two learning-rate strategies, the best training
checkpoint, NSE*, the feature check, and no influence of the test years on training."""

import copy
import json
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import yaml

torch = pytest.importorskip("torch")

import model.run as run  # noqa: E402
from model.data import resolve_features  # noqa: E402
from model.eval_report import gauge_row  # noqa: E402
from model.experiment_config import CONFIG_FILE, MODELS, build_run_config, model_settings  # noqa: E402
from model.features import ModelInputs  # noqa: E402
from model.metrics import nse_star, nse_star_factor  # noqa: E402
from model.model import DiscretizedLSTM  # noqa: E402
from model.regional import RegionTarget, fit_region, nse_star_factors, nse_star_weights, region_loss, train_scores  # noqa: E402
from model.schedule import TrainingMonitor, make_schedule  # noqa: E402
from model.settings import Config  # noqa: E402
from model.training import fit_fixed_epochs  # noqa: E402

DYNAMIC = ["prcp(mm/day)", "tmin(C)", "tmax(C)", "pet(mm/day)"]
TOPO = ["area_km2", "elev_mean", "slope_mean", "longest_flowpath_km", "drainage_density", "relative_travel_time"]


def _file(tmp_path, change):
    """The central file after `change(content)`."""
    content = yaml.safe_load(CONFIG_FILE.read_text(encoding="utf-8"))
    change(content)
    path = tmp_path / "experiments.yaml"
    path.write_text(yaml.safe_dump(content, sort_keys=False), encoding="utf-8")
    return path


# ------------------------------------------------------------------------------------------- the configuration

@pytest.mark.parametrize("name", MODELS)
def test_every_model_gets_the_shared_settings(name):
    run_cfg = build_run_config(name, basin="4")
    cfg = run_cfg.gauge_config(run_cfg.models[0], "X", 1)
    assert cfg.splits == {"train": ("1985-06-01", "2000-05-31"), "test": ("2000-06-01", "2010-05-31")}
    assert (cfg.start_date, cfg.end_date) == ("1985-06-01", "2010-05-31")
    assert pd.Timestamp(cfg.splits["train"][1]) < pd.Timestamp(cfg.splits["test"][0])
    assert (run_cfg.epochs, cfg.seq_length, cfg.batch_size, cfg.hidden_size, cfg.num_layers, cfg.dropout) == \
        (45, 365, 256, 256, 1, 0.4)
    assert cfg.lr_strategy == "fixed" and cfg.lr_schedule == {1: 1e-3, 16: 5e-4, 31: 1e-4}
    assert (cfg.plateau_patience, cfg.plateau_delta, cfg.monitor, cfg.checkpoint) == (10, 1e-3, "median_nse", "best_train")
    assert cfg.dynamic_feature_names == DYNAMIC and run_cfg.seeds == (1, 2, 3, 4, 5)
    spec, topo = MODELS[name], TOPO if MODELS[name].unit == "DLSTM" else TOPO[:-1]
    if name == "Local-LLSTM":
        assert not cfg.use_static_features
    else:
        assert cfg.use_static_features and cfg.static_features == {"topo": topo, "land": ["curve_number"]}
    assert cfg.output_activation == ("linear" if spec.ea else "exp")
    assert cfg.unit_level == ("gauge" if spec.lumped else "mini")
    assert run_cfg.run_dir.name == f"{name}_fixed"
    assert replace(run_cfg, lr_strategy="plateau", run_tag="t").run_dir.name == f"{name}_plateau_t"


def test_one_edit_reaches_all_and_a_model_can_override(tmp_path):
    def change(content):
        content["training"]["hidden_size"] = 64
        content["learning_rate"]["strategy"] = "plateau"
        content["monitor"] = "nse_star"
        content["models"]["Local-DLSTM"].update(dynamic_features=["precipitation", "PET"],
                                                static_features={"soil": "all"}, training={"dropout": 0.1})
    path = _file(tmp_path, change)
    for name in MODELS:
        run_cfg = build_run_config(name, path, basin="4")
        cfg = run_cfg.gauge_config(run_cfg.models[0], "X", 1)
        assert (cfg.hidden_size, cfg.lr_strategy, cfg.monitor) == (64, "plateau", "nse_star")
        own = name == "Local-DLSTM"
        assert cfg.dropout == (0.1 if own else 0.4)
        assert cfg.dynamic_feature_names == (["prcp(mm/day)", "pet(mm/day)"] if own else DYNAMIC)
        assert (cfg.static_features == {"soil": "all"}) == own


@pytest.mark.parametrize("change", [
    lambda c: c.update(extra=1), lambda c: c["training"].update(epoch=3), lambda c: c["training"].pop("epochs"),
    lambda c: c["learning_rate"].update(strategy="cosine"), lambda c: c["learning_rate"].update(stages=[1e-3, 5e-4]),
    lambda c: c["learning_rate"].update(stages=[1e-4, 5e-4, 1e-3]), lambda c: c.update(monitor="test_nse"),
    lambda c: c.update(checkpoint="best"), lambda c: c["models"].update({"Local-GRU": {}}),
    lambda c: c["models"]["Regional-LLSTM"].update(loss="nse"),
    lambda c: c["models"]["Regional-LLSTM"].update(output="linear"),
    lambda c: c["models"]["Regional-LLSTM"].pop("exclude_static"),                       # travel time on a lumped model
    lambda c: c["models"]["Regional-LLSTM"].update(static_features={"hydro": ["q_mean"]}),
    lambda c: c["models"]["Regional-LLSTM"].update(dynamic_features=["rain"]),
    lambda c: c["models"]["Regional-EA-LSTM-Lumped"].update(static_features={}),
    lambda c: (c["learning_rate"].update(strategy="plateau"), c["training"].update(eval_every=5)),
    lambda c: c["comparisons"].update(x=["Local-LLSTM", "nothing"])])
def test_a_bad_file_stops_the_run(tmp_path, change):
    path = _file(tmp_path, change)
    with pytest.raises(SystemExit):
        for name in ("Regional-LLSTM", "Regional-EA-LSTM-Lumped"):
            model_settings(name, path)


def test_run_dispatches_every_model_and_goes_on_after_a_failure(monkeypatch):
    seen = []

    def fake(name, config, argv):
        seen.append((name, argv))
        if name == "Local-DLSTM":
            raise RuntimeError("boom")

    monkeypatch.setattr(run, "run_model", fake)
    with pytest.raises(SystemExit, match="Local-DLSTM"):
        run.main(["--basin", "06", "--model", "all", "--lr-strategy", "plateau"])
    assert [name for name, _ in seen] == list(MODELS)
    assert seen[0][1] == ["--basin", "06", "--lr-strategy", "plateau"]


@pytest.mark.parametrize("name", MODELS)
def test_the_real_command_line_reaches_the_trainer(name, monkeypatch):
    from importlib import import_module
    module = import_module(f"model.{MODELS[name].module}")
    shared, trainer = module, {"local": "train_basin", "regional": "train_region",
                               "regional_dlstm": "train_region_dlstm"}.get(MODELS[name].module)
    seen = {}
    if trainer is None:                                     # the EA runners hand their trainer to ealstm.run_main
        trainer = "train_region" if MODELS[name].lumped else "train_region_dlstm"
    monkeypatch.setattr(shared, trainer, lambda cfg: seen.update(cfg=cfg))
    run.main(["--basin", "06", "--model", name, "--phase", "train", "--lr-strategy", "plateau", "--epochs", "3"])
    cfg = seen["cfg"]
    assert (cfg.experiment, cfg.basin, cfg.lr_strategy, cfg.epochs) == (name, "06", "plateau", 3)
    assert cfg.dynamic_feature_names == DYNAMIC and cfg.config_overrides["lr_schedule"] == {1: 1e-3, 16: 5e-4, 31: 1e-4}


# ------------------------------------------------------------------------------------------- learning rate, checkpoint

def _rates(schedule, scores):
    """The rate of every epoch, given the score after each."""
    rates = []
    for epoch, score in enumerate(scores, 1):
        rates.append(schedule.lr(epoch))
        schedule.observe(score)
    return rates


def test_fixed_schedule_ignores_the_scores():
    rates = _rates(make_schedule(Config(lr_strategy="fixed")), [0.5] * 45)
    assert rates == [1e-3] * 15 + [5e-4] * 15 + [1e-4] * 15


def test_plateau_steps_through_the_same_stages_and_stops_at_the_last():
    rates = _rates(make_schedule(Config(lr_strategy="plateau")), [0.5] * 45)
    # epoch 1 sets the reference; epochs 2-11 do not improve -> 5e-4 from 12; 10 more -> 1e-4 from 22, then no lower
    assert rates == [1e-3] * 11 + [5e-4] * 10 + [1e-4] * 24


def test_plateau_counts_only_gains_above_delta_and_resets():
    cfg = Config(lr_strategy="plateau", plateau_patience=3)
    assert _rates(make_schedule(cfg), [0.5, 0.5009, 0.5005, 0.5009, 0.5009]) == [1e-3] * 4 + [5e-4]
    assert _rates(make_schedule(cfg), [0.5, 0.5, 0.5, 0.502, 0.502, 0.502, 0.502, 0.502]) == [1e-3] * 7 + [5e-4]
    assert _rates(make_schedule(cfg), [0.1 * e for e in range(20)]) == [1e-3] * 20              # always improving
    assert _rates(make_schedule(cfg), [0.5, np.nan, np.nan, np.nan, 0.5])[-1] == 5e-4           # NaN: no improvement
    with pytest.raises(AssertionError):
        Config(lr_strategy="plateau", train_eval_every=5)


def test_monitor_keeps_the_best_epoch_whatever_the_learning_rate_does(tmp_path):
    model = torch.nn.Linear(1, 1, bias=False)
    cfg = Config(lr_strategy="plateau", plateau_patience=2)
    scores = [0.5, 0.5004, 0.5002, 0.3, 0.2, 0.1]                # best: epoch 2, a gain below delta
    history, monitor = [], TrainingMonitor(cfg)
    for epoch, score in enumerate(scores, 1):
        monitor.start(epoch)
        model.weight.data.fill_(epoch)
        history.append({"epoch": epoch, **monitor.end(epoch, score, model)})
    monitor.finish(model)
    assert model.weight.item() == 2 == monitor.best_epoch == monitor.scored_epoch
    assert monitor.lr_changes == [{"first_epoch": 4, "from": 1e-3, "to": 5e-4},
                                  {"first_epoch": 6, "from": 5e-4, "to": 1e-4}]
    history = pd.DataFrame(history)
    assert history["lr"].tolist() == [1e-3] * 3 + [5e-4] * 2 + [1e-4]
    assert history.loc[history["lr_reduced"], "epoch"].tolist() == [4, 6]
    summary = monitor.save(tmp_path / "m", history, dynamic_inputs=DYNAMIC)
    assert torch.load(tmp_path / "m_best.pt")["weight"].item() == 2
    assert torch.load(tmp_path / "m_final.pt")["weight"].item() == 6
    saved = json.loads((tmp_path / "m_summary.json").read_text())
    assert saved["best_epoch"] == 2 and saved["lr_changes"] == summary["lr_changes"]
    assert saved["scored_weights"].endswith("m_best.pt") and saved["dynamic_inputs"] == DYNAMIC


# ------------------------------------------------------------------------------------------- training without leakage

N_DAYS, SEQ = 80, 5
SPLIT = np.array(["train"] * 50 + ["test"] * 30)


def _region(test_shift=0.0):
    """Two gauges; `test_shift` changes the discharge of the test days only."""
    rng = np.random.default_rng(0)
    observed = rng.random((2, N_DAYS)) * 10 + 1
    observed[:, SPLIT == "test"] += test_shift
    ready = np.arange(N_DAYS) >= SEQ - 1
    masks = {s: np.tile((SPLIT == s) & ready, (2, 1)) for s in ("train", "test")}
    inputs = ModelInputs(dynamic_tensor=torch.tensor(rng.normal(size=(2, N_DAYS, 3)), dtype=torch.float32),
                         static_tensor=torch.tensor([[1.0], [-1.0]]),
                         target_tensor=torch.tensor(observed, dtype=torch.float32),
                         train_mask_tensor=torch.tensor(masks["train"], dtype=torch.float32), dynamic_names=["a", "b", "c"],
                         seq_length=SEQ)
    return inputs, RegionTarget(observed, np.ones_like(observed, bool), masks)


AREAS = np.array([100.0, 900.0])


def _fit(strategy, monitor_name, test_shift):
    inputs, target = _region(test_shift)
    torch.manual_seed(0)
    model = DiscretizedLSTM(3, 1, 8, [], 0.0, "area_weighted", AREAS, AREAS.sum(), 5.0)
    cfg = Config(seq_length=SEQ, batch_size=16, lr_strategy=strategy, plateau_patience=2, plateau_delta=0.05,
                 monitor=monitor_name, lr_schedule={1: 1e-2, 5: 5e-3, 9: 1e-3})
    monitor = TrainingMonitor(cfg)
    model, history = fit_region(model, inputs, target, cfg, 12, nse_star_weights(target, AREAS / 86.4), "nse_star", monitor)
    return model, history, monitor


@pytest.mark.parametrize("strategy", ["fixed", "plateau"])
@pytest.mark.parametrize("monitor_name, column", [("median_nse", "median_train_nse"), ("nse_star", "train_nse_star")])
def test_the_test_years_never_reach_training(strategy, monitor_name, column):
    model, history, monitor = _fit(strategy, monitor_name, 0.0)
    other, other_history, other_monitor = _fit(strategy, monitor_name, 500.0)
    assert all(torch.equal(a, b) for a, b in zip(model.state_dict().values(), other.state_dict().values()))
    pd.testing.assert_frame_equal(history.drop(columns="seconds"), other_history.drop(columns="seconds"))
    assert monitor.lr_changes == other_monitor.lr_changes and monitor.best_epoch == other_monitor.best_epoch
    assert monitor.best_epoch == history.loc[history[column].idxmax(), "epoch"]
    assert history["monitor_score"].equals(history[column]) or np.allclose(history["monitor_score"], history[column])
    assert set(history["lr"]) <= {1e-2, 5e-3, 1e-3}


def test_the_local_loop_returns_the_best_training_epoch():
    inputs, target = _region()
    one = replace(inputs, dynamic_tensor=inputs.dynamic_tensor[:1], static_tensor=torch.zeros(1, 0),
                  target_tensor=inputs.target_tensor[0], train_mask_tensor=inputs.train_mask_tensor[0])
    gauge = SimpleNamespace(observed_cms=target.observed_cms[0], split_masks={k: m[0] for k, m in target.split_masks.items()})
    star = nse_star_factor(gauge.observed_cms, gauge.split_masks["train"], 2.0)

    def fit(epochs, checkpoint):
        torch.manual_seed(0)
        model = DiscretizedLSTM(3, 0, 8, [], 0.0, "sum", [1.0], 1.0, 5.0)
        cfg = Config(seq_length=SEQ, batch_size=8, lr_strategy="fixed", lr_schedule={1: 0.1}, checkpoint=checkpoint)
        monitor = TrainingMonitor(cfg)
        return (*fit_fixed_epochs(model, one, gauge, cfg, epochs, verbose=False, monitor=monitor, star=star), monitor)

    best, history, monitor = fit(12, "best_train")
    assert monitor.best_epoch == history.loc[history["train_nse"].idxmax(), "epoch"]
    stopped, _, _ = fit(monitor.best_epoch, "final")             # training only that long gives the same weights
    assert all(torch.equal(a, b) for a, b in zip(best.state_dict().values(), stopped.state_dict().values()))


# ------------------------------------------------------------------------------------------- NSE*, features

def test_nse_star_is_one_minus_the_training_loss():
    _, target = _region()
    to_cms, train = AREAS / 86.4, target.split_masks["train"]
    predicted = target.observed_cms * 1.2 + 0.3
    weights, stars = nse_star_weights(target, to_cms), nse_star_factors(target, to_cms)
    g, d = np.nonzero(train)
    loss = region_loss("nse_star", *(torch.tensor(x[g, d] / to_cms[g]) for x in (predicted, target.observed_cms)),
                       torch.tensor(to_cms[g]), torch.tensor(weights[g])).item()
    assert train_scores(predicted, target, stars)["train_nse_star"] == pytest.approx(1 - loss, rel=1e-6)
    m = train[1]
    assert stars[1] == pytest.approx(nse_star_factor(target.observed_cms[1], m, to_cms[1]), rel=1e-6)
    row, _ = gauge_row(target.observed_cms[1], {k: v[1] for k, v in target.split_masks.items()}, {1: predicted[1]},
                       {1: 3}, 1.0, 9.0, stars[1], {1: 7})
    assert row["train_nse_star_s1"] == pytest.approx(nse_star(target.observed_cms[1][m], predicted[1][m], stars[1]))
    assert {"test_nse_star_s1", "test_nse_star_ens"} <= set(row) and row["scored_epoch_s1"] == 7


def _basin(tmp_path):
    for folder, key, ids in ((tmp_path, "mini_id", ["01", "02", "03"]), (tmp_path / "gauges", "station_code", ["A", "B"])):
        (folder / "forcings").mkdir(parents=True)
        (folder / "attributes").mkdir()
        for unit in ids:
            pd.DataFrame(columns=["year", "month", "day", *DYNAMIC]).to_csv(folder / "forcings" / f"{unit}.csv", index=False)
        pd.DataFrame({key: ids, "elev_mean": 1.0, "area_km2": 2.0}).to_csv(folder / "attributes" / "topo.csv", index=False)
        pd.DataFrame({key: ids, "soil_awc": 1.0, "gappy": [1.0] * (len(ids) - 1) + [np.nan], "hsg": "a"}
                     ).to_csv(folder / "attributes" / "soil.csv", index=False)
    pd.DataFrame({"station_code": ["A", "B"], "upstream_mini_ids": ["01;02", "02;03"]}
                 ).to_csv(tmp_path / "gauges" / "gauges.csv", index=False)
    return tmp_path


def test_a_missing_forcing_file_is_left_to_the_loader(tmp_path, capsys):
    basin = _basin(tmp_path)
    (basin / "gauges" / "forcings" / "B.csv").unlink()
    assert resolve_features(basin, "gauge", ["A", "B"], DYNAMIC, {"soil": ["soil_awc"]}) == {"soil": ["soil_awc"]}
    assert "no forcing file for ['B']" in capsys.readouterr().out


def test_missing_features_stop_the_run_and_all_is_resolved(tmp_path):
    basin = _basin(tmp_path)
    explicit = {"topo": ["elev_mean", "relative_travel_time"], "soil": ["soil_awc"]}
    assert resolve_features(basin, "mini", ["A", "B"], DYNAMIC, copy.deepcopy(explicit)) == explicit
    both = {"topo": "all", "soil": "all"}
    assert resolve_features(basin, "mini", ["A", "B"], DYNAMIC, both) == \
        {"topo": ["elev_mean", "area_km2", "relative_travel_time"], "soil": ["soil_awc"]}       # gaps and text left out
    assert resolve_features(basin, "mini", ["A"], DYNAMIC, {"soil": "all"}) == {"soil": ["soil_awc", "gappy"]}
    assert resolve_features(basin, "gauge", ["A", "B"], DYNAMIC, both, ("relative_travel_time",))["topo"] == \
        ["elev_mean", "area_km2"]
    for dynamic, statics, name in ((["srad"], {}, "srad"), (DYNAMIC, {"topo": ["elevation"]}, "elevation"),
                                   (DYNAMIC, {"soil": ["hsg"]}, "hsg")):
        for level in ("mini", "gauge"):
            with pytest.raises(SystemExit, match=name):
                resolve_features(basin, level, ["A", "B"], dynamic, statics)
