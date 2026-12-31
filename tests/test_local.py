"""Local runner: gauge selection, best epoch, metrics paths, Kratzert defaults, and a train / test target
without validation."""

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip("torch")

from model.local import (  # noqa: E402
    SELECTED_FILE,
    LocalRunConfig,
    best_epoch,
    parse_args,
    select_gauges,
)
from model.settings import Config  # noqa: E402
from model.target import build_target  # noqa: E402

PERIOD = ("2000-01-01", "2000-01-10")        # 10 days
# the availability window is start_date .. the later period end = PERIOD
WINDOW = dict(start_date=PERIOD[0], train_period=(PERIOD[0], "2000-01-05"), test_period=("2000-01-06", PERIOD[1]))


def _basin(tmp_path, observed_days):
    """outputs/99_test/gauges/{gauges,streamflow}.csv; `observed_days` maps code -> (status, n observed days)."""
    gauges_dir = tmp_path / "99_test" / "gauges"
    gauges_dir.mkdir(parents=True)
    pd.DataFrame([{"station_code": code, "name": f"g{code}", "river": "r", "status": status,
                   "area_km2": 100.0, "n_minis": 3}
                  for code, (status, _) in observed_days.items()]).to_csv(gauges_dir / "gauges.csv", index=False)
    dates = pd.date_range("1999-12-25", "2000-01-20", freq="D")       # wider than the window
    flow = pd.DataFrame({"year": dates.year, "month": dates.month, "day": dates.day})
    inside = (dates >= PERIOD[0]) & (dates <= PERIOD[1])
    for code, (_, n_obs) in observed_days.items():
        values = np.full(len(dates), np.nan)
        values[~inside] = 1.0                                        # outside the window: must not count
        values[np.flatnonzero(inside)[:n_obs]] = 5.0
        flow[code] = values
    flow.to_csv(gauges_dir / "streamflow.csv", index=False)
    return LocalRunConfig(basin="99", outputs_dir=tmp_path, models=("LLSTM",), **WINDOW)


def test_select_strictly_above_threshold_and_ok_only(tmp_path):
    run_cfg = _basin(tmp_path, {"0002": ("ok", 9), "0001": ("ok", 10), "0003": ("ok", 8),
                                "0004": ("no_snap", 10), "0005": ("ok", 0)})
    selected = select_gauges(run_cfg)
    assert selected["station_code"].tolist() == ["0001", "0002"]        # 80 % exactly is not > 80 %; sorted
    assert selected["availability_pct"].tolist() == [100.0, 90.0]
    on_disk = pd.read_csv(run_cfg.run_dir / SELECTED_FILE, dtype={"station_code": str})
    assert on_disk["station_code"].tolist() == ["0001", "0002"]


def test_select_overwrites_previous_selection(tmp_path):
    run_cfg = _basin(tmp_path, {"0001": ("ok", 10), "0002": ("ok", 9)})
    select_gauges(run_cfg)
    stricter = LocalRunConfig(basin="99", outputs_dir=tmp_path, availability_threshold=0.95, models=("LLSTM",),
                              **WINDOW)
    select_gauges(stricter)
    on_disk = pd.read_csv(stricter.run_dir / SELECTED_FILE, dtype={"station_code": str})
    assert on_disk["station_code"].tolist() == ["0001"]


def test_select_only_reliable_gauges(tmp_path):
    run_cfg = _basin(tmp_path, {"0001": ("ok", 10), "0002": ("ok", 10), "0003": ("ok", 10), "0004": ("no_snap", 10)})
    path = tmp_path / "reliability.csv"
    pd.DataFrame({"station_code": ["0001", "0002", "0003"], "class": ["A", "B", "C"]}).to_csv(path, index=False)
    assert len(select_gauges(run_cfg)) == 3                                 # off by default
    for classes, expected in ((("A",), ["0001"]), (("A", "B"), ["0001", "0002"])):
        cfg = LocalRunConfig(basin="99", outputs_dir=tmp_path, models=("LLSTM",), reliability_file=path,
                             reliability_classes=classes, **WINDOW)
        assert select_gauges(cfg)["station_code"].tolist() == expected
    pd.DataFrame({"station_code": ["0001"], "class": ["A"]}).to_csv(path, index=False)
    with pytest.raises(AssertionError, match="0002"):                       # an outdated list is an error
        select_gauges(cfg)
    _, cfg = parse_args(["--basin", "99", "--reliability-file", str(path), "--reliability-classes", "A", "B"])
    assert cfg.reliability_file == path and cfg.reliability_classes == ("A", "B")


def test_best_epoch_first_highest_train_nse():
    history = pd.DataFrame({"epoch": [1, 2, 3, 4], "train_nse": [0.1, 0.7, 0.7, 0.5]})
    assert best_epoch(history) == 2
    assert best_epoch(history.assign(train_nse=np.nan)) is None


def test_metrics_paths_follow_the_model_label(tmp_path):
    (tmp_path / "99_test").mkdir()
    run_cfg = LocalRunConfig(basin="99", outputs_dir=tmp_path)
    assert run_cfg.metrics_path("DLSTM", "seeds").name == "DLSTM_metrics_seeds.xlsx"
    assert run_cfg.metrics_path("LLSTM", "ens").name == "LLSTM_metrics_ens.xlsx"
    assert run_cfg.metrics_path("LLSTM", "ens").parent.name == "local"


def test_availability_window_is_start_date_to_last_period_end():
    _, run_cfg = parse_args(["--basin", "04", "--start-date", "1985-06-01", "--train-start", "1985-06-01",
                             "--train-end", "1996-05-31", "--test-start", "1996-06-01", "--test-end", "2006-05-31"])
    assert run_cfg.availability_period == ("1985-06-01", "2006-05-31")
    swap = LocalRunConfig(basin="4", train_period=("1996-06-01", "2006-05-31"), test_period=("1986-06-01", "1996-05-31"))
    assert swap.availability_period == ("1986-06-01", "2006-05-31")          # no --start-date: earlier period start
    with pytest.raises(SystemExit):
        parse_args(["--basin", "4", "--availability-start", "1985-01-01"])     # the window is no longer an option


def test_flags_default_to_config():
    from model.regional import RegionRunConfig

    d = Config()
    _, run_cfg = parse_args(["--basin", "4"])
    assert (run_cfg.batch_size, run_cfg.seq_length) == (d.batch_size, d.seq_length) == (256, 365)
    assert (run_cfg.hidden_size, run_cfg.num_layers, run_cfg.dropout) == (d.hidden_size, d.num_layers, d.dropout)
    assert (run_cfg.epochs, run_cfg.loss_function, run_cfg.weight_decay) == (d.max_epochs, "nse", 0.0)
    _, run_cfg = parse_args(["--basin", "4", "--batch-size", "128", "--seq-length", "180"])
    cfg = run_cfg.gauge_config("DLSTM", "001-X", seed=1)
    assert (cfg.batch_size, cfg.seq_length, cfg.warmup_days) == (128, 180, 179)
    for inputs in ("seq", "api"):
        cfg = RegionRunConfig(basin="4", inputs=inputs, batch_size=32, seq_length=270).gauge_config("LLSTM", "X", 1)
        assert (cfg.batch_size, cfg.seq_length) == (32, 270)


def test_model_flags_reach_the_gauge_config():
    _, run_cfg = parse_args(["--basin", "4", "--loss", "mae", "--hidden-size", "64", "--num-layers", "2",
                             "--dropout", "0.4", "--epochs", "30", "--weight-decay", "1e-3"])
    cfg = run_cfg.gauge_config("DLSTM", "001-X", seed=1)
    assert (cfg.loss_function, cfg.hidden_size, cfg.num_layers, cfg.dropout) == ("mae", 64, 2, 0.4)
    assert (cfg.max_epochs, cfg.weight_decay) == (30, 1e-3)
    with pytest.raises(SystemExit):
        parse_args(["--basin", "4", "--loss", "sqrt_mse"])


def test_api_k_flag_adds_api_inputs_to_the_gauge_config():
    _, run_cfg = parse_args(["--basin", "4", "--api-k", "0.85", "0.995"])
    cfg = run_cfg.gauge_config("LLSTM", "001-X", seed=1)
    assert run_cfg.api_k == (0.85, 0.995) and cfg.api_k == [0.85, 0.995]
    assert cfg.dynamic_feature_names == ["prcp(mm/day)", "tmax(C)", "tmin(C)"]
    assert parse_args(["--basin", "4"])[1].gauge_config("LLSTM", "001-X", seed=1).api_k == []
    with pytest.raises(AssertionError):
        LocalRunConfig(basin="4", api_k=(1.0,))
    from model.regional import RegionRunConfig
    with pytest.raises(AssertionError):
        RegionRunConfig(basin="4", api_k=(0.9,))                 # regional: --inputs api instead


def test_kratzert_defaults_inputs_forget_bias_and_lr_schedule():
    from model.model import DiscretizedLSTM
    from model.training import lr_at

    cfg = LocalRunConfig(basin="4").gauge_config("LLSTM", "001-X", seed=1)
    assert cfg.dynamic_feature_names == ["prcp(mm/day)", "tmax(C)", "tmin(C)"] and cfg.api_k == []
    assert (cfg.initial_forget_bias, cfg.gradient_clip_norm, cfg.warmup_days) == (5.0, 1.0, 364)
    assert [lr_at(cfg.lr_schedule, e) for e in (1, 10, 11, 25, 26, 30, 100)] == \
        [1e-3, 1e-3, 5e-4, 5e-4, 1e-4, 1e-4, 1e-4]
    model = DiscretizedLSTM(3, 0, 8, [], 0.3, "sum", [1.0], 1.0, cfg.initial_forget_bias, "exp")
    forget = model.encoder.bias_hh_l0[8:16] + model.encoder.bias_ih_l0[8:16]
    assert torch.allclose(forget, torch.full((8,), 5.0))


def test_periods_in_any_order_and_any_length():
    default = LocalRunConfig(basin="4").gauge_config("LLSTM", "001-X", seed=1)
    assert (default.start_date, default.end_date) == ("1985-06-01", "2006-05-31")      # unchanged defaults
    swap = LocalRunConfig(basin="4", train_period=("1996-06-01", "2006-05-31"),
                          test_period=("1986-06-01", "1996-05-31")).gauge_config("LLSTM", "001-X", seed=1)
    assert (swap.start_date, swap.end_date) == ("1986-06-01", "2006-05-31")
    assert swap.splits == {"train": ("1996-06-01", "2006-05-31"), "test": ("1986-06-01", "1996-05-31")}
    longer = LocalRunConfig(basin="4", train_period=("1981-06-01", "1999-05-31"),
                            test_period=("1999-06-01", "2015-05-31")).gauge_config("LLSTM", "001-X", seed=1)
    assert (longer.start_date, longer.end_date) == ("1981-06-01", "2015-05-31")
    fixed = LocalRunConfig(basin="4", start_date="1980-01-01").gauge_config("LLSTM", "001-X", seed=1)
    assert fixed.start_date == "1980-01-01"


def test_run_tag_names_the_output_folders(tmp_path):
    from model.regional import RegionRunConfig

    (tmp_path / "99_test").mkdir()
    assert LocalRunConfig(basin="99", outputs_dir=tmp_path).run_dir.name == "local"
    assert LocalRunConfig(basin="99", outputs_dir=tmp_path, run_tag="swap").run_dir.name == "local_swap"
    region = RegionRunConfig(basin="99", outputs_dir=tmp_path, run_tag="swap")
    assert region.run_dir.name == "regional_seq_swap"


def test_target_with_test_before_train_warms_up_on_test_days():
    n_days, seq = 40, 5
    split_of_day = np.array(["test"] * 15 + ["train"] * 25)
    data = SimpleNamespace(n_days=n_days, split_of_day=split_of_day, station_code="X",
                           raw_has_observation=np.ones(n_days, bool), raw_observed_cms=np.ones(n_days))
    target = build_target(data, Config(splits={"train": None, "test": None}, seq_length=seq, min_obs_per_split=10,
                                       min_obs_splits=["train"]))
    assert target.split_masks["test"].sum() == 15 - (seq - 1) and target.split_masks["train"].sum() == 25


def test_gauge_config_has_no_validation_split():
    cfg = LocalRunConfig(basin="4").gauge_config("DLSTM", "001-X", seed=3)
    assert set(cfg.splits) == {"train", "test"} and cfg.unit_level == "mini" and cfg.random_seed == 3
    assert cfg.min_obs_splits == ["train"] and cfg.outlier_apply_to == ["train"]


def test_build_target_train_test_only():
    n_days, seq = 40, 5
    split_of_day = np.array(["train"] * 25 + ["test"] * 15)
    has_obs = np.ones(n_days, bool)
    has_obs[25:] = False                                   # no test data at all: must not block training
    data = SimpleNamespace(n_days=n_days, split_of_day=split_of_day, station_code="X",
                           raw_has_observation=has_obs, raw_observed_cms=np.where(has_obs, 1.0, np.nan))
    cfg = Config(splits={"train": None, "test": None}, seq_length=seq, min_obs_per_split=10,
                 min_obs_splits=["train"])
    target = build_target(data, cfg)
    assert set(target.split_masks) == {"train", "test"}
    assert target.split_masks["train"].sum() == 25 - (seq - 1) and not target.split_masks["test"].any()
    with pytest.raises(ValueError):
        build_target(data, Config(splits={"train": None, "test": None}, seq_length=seq, min_obs_per_split=10))


def test_predict_first_full_window_is_seq_length_minus_one():
    from model.features import ModelInputs
    from model.training import predict

    class Last(torch.nn.Module):                                         # returns each window's last input value
        def __init__(self):
            super().__init__()
            self.w = torch.nn.Parameter(torch.zeros(1))

        def forward(self, x, static):
            return x[:, :, -1, 0].sum(0), x[:, :, -1, 0]

    n_days, seq = 10, 4
    dynamic = torch.arange(n_days, dtype=torch.float32)[None, :, None]   # value = day index
    inputs = ModelInputs(dynamic_tensor=dynamic, static_tensor=torch.zeros(1, 0), target_tensor=torch.zeros(n_days),
                         train_mask_tensor=torch.zeros(n_days), dynamic_names=["x"], seq_length=seq)
    q, _ = predict(Last(), inputs)
    assert np.isnan(q[:seq - 1]).all() and q[seq - 1:].tolist() == list(range(seq - 1, n_days))   # window ends on d


def test_eval_every_scores_some_epochs_and_never_changes_the_weights():
    from types import SimpleNamespace
    from model.features import ModelInputs
    from model.model import DiscretizedLSTM
    from model.training import eval_due, fit_fixed_epochs

    assert [e for e in range(1, 13) if eval_due(e, 12, 5)] == [5, 10, 12]
    assert [e for e in range(1, 13) if eval_due(e, 12, 0)] == [12]

    n_days, seq = 60, 5
    rng = np.random.default_rng(0)
    dynamic = torch.tensor(rng.normal(size=(1, n_days, 2)), dtype=torch.float32)
    observed = np.abs(rng.normal(size=n_days)) + 1
    train = np.arange(n_days) >= seq - 1
    inputs = ModelInputs(dynamic_tensor=dynamic, static_tensor=torch.zeros(1, 0),
                         target_tensor=torch.tensor(observed, dtype=torch.float32),
                         train_mask_tensor=torch.tensor(train, dtype=torch.float32), dynamic_names=["a", "b"],
                         seq_length=seq)
    target = SimpleNamespace(split_masks={"train": train}, observed_cms=observed)

    def run(every):
        torch.manual_seed(0)
        model = DiscretizedLSTM(2, 0, 8, [], 0.3, "sum", [1.0], 1.0, 3.0, "exp", num_layers=2)
        cfg = Config(seq_length=seq, batch_size=16, train_eval_every=every)
        return fit_fixed_epochs(model, inputs, target, cfg, epochs=7, verbose=False)

    (every_epoch, h1), (last_only, h0) = run(1), run(0)
    assert h1["train_nse"].notna().all() and h0["train_nse"].notna().tolist() == [False] * 6 + [True]
    for a, b in zip(every_epoch.state_dict().values(), last_only.state_dict().values()):
        assert torch.equal(a, b)                                      # bit-identical weights


@pytest.mark.parametrize("limit", [1, 7, 12, 1000])
def test_split_batches_give_the_whole_batch_gradient(limit):
    """max_train_sequences only changes memory: the summed chunk gradients equal the whole batch's (no dropout)."""
    from model.model import DiscretizedLSTM
    from model.training import accumulate_gradients

    torch.manual_seed(0)
    n_units, n_days, length = 3, 40, 5
    dynamic, static = torch.randn(n_units, n_days, 2), torch.randn(n_units, 2)
    target, batch = torch.rand(n_days) * 10, torch.arange(10, 27)
    model = DiscretizedLSTM(2, 2, 8, [], 0.0, "area_weighted", [1.0, 2.0, 3.0], 6.0)

    def gradient(max_sequences):
        model.zero_grad()
        cfg = SimpleNamespace(seq_length=length, max_train_sequences=max_sequences)
        accumulate_gradients(model, dynamic, static, target, batch, cfg, lambda q, o, m: ((q - o) ** 2 * m).sum() / m.sum())
        return torch.cat([p.grad.ravel().clone() for p in model.parameters()])

    assert torch.allclose(gradient(limit), gradient(None), rtol=1e-4, atol=1e-6)
