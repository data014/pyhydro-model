"""Regional pretraining: model refactor, NSE* loss, pair windows, stacked region tensors, stage-2 loading."""

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip("torch")

from model.features import antecedent_index, build_dynamic_inputs, make_tensors  # noqa: E402
from model.model import DiscretizedLSTM  # noqa: E402
from model.regional import (  # noqa: E402
    API_K,
    MODEL_NAME,
    RegionRunConfig,
    RegionTarget,
    gauge_metrics,
    nse_star_weights,
    pair_windows,
    region_loss,
    region_rows,
    region_statics,
)
from model.settings import Config  # noqa: E402

FORCING = ["prcp(mm/day)", "tmin(C)", "tmax(C)", "pet(mm/day)"]      # configs/experiments.yaml


def _model(areas, n_dynamic=4, **kw):
    return DiscretizedLSTM(n_dynamic=n_dynamic, n_static=0, hidden_size=8, head_sizes=[8], dropout=0.0,
                           gauge_aggregation="area_weighted", unit_area_km2=np.asarray(areas, float),
                           catchment_area_km2=float(np.sum(areas)), **kw)


def test_unit_yield_matches_forward_and_to_cms_is_area_over_86_4():
    torch.manual_seed(0)
    areas = [100.0, 2500.0, 40.0]
    model = _model(areas).eval()
    dynamic = torch.randn(3, 5, 2, 4)                                   # [G, B, L, F]
    total, contribution = model(dynamic, torch.zeros(3, 0))
    q = model.unit_yield(dynamic.reshape(15, 2, 4)).reshape(3, 5)
    assert torch.allclose(model.to_cms.squeeze(-1), torch.tensor(areas) / 86.4)
    assert torch.allclose(contribution, q * model.to_cms, rtol=1e-5)
    assert torch.allclose(total, contribution.sum(0))


def test_pair_windows_picks_gauge_and_days():
    n_gauges, n_days = 3, 20
    values = (100 * torch.arange(n_gauges)[:, None] + torch.arange(n_days)[None]).float()   # value = 100 g + d
    dynamic = values[..., None]                                                            # [G, T, 1]
    gauges, days = torch.tensor([2, 0, 1]), torch.tensor([10, 5, 19])
    x = pair_windows(dynamic, torch.zeros(n_gauges, 0), gauges, days, seq_length=3)
    assert x.shape == (3, 3, 1)
    assert x[:, :, 0].tolist() == [[208, 209, 210], [3, 4, 5], [117, 118, 119]]           # days d-2 .. d
    x = pair_windows(dynamic, torch.zeros(n_gauges, 0), gauges, days, seq_length=1)
    assert x[:, 0, 0].tolist() == [210, 5, 119]                                           # the target day d


def test_nse_star_weights_and_loss():
    observed = np.array([[1.0, 3.0, 1.0, 3.0], [10.0, 30.0, 10.0, 30.0]])
    mask = np.array([[True, True, True, True], [True, True, False, False]])
    target = RegionTarget(observed_cms=observed, has_observation=mask, split_masks={"train": mask})
    to_cms = np.array([1.0, 10.0])                    # both gauges: specific discharge 1 / 3 mm/day, std 1
    weights = nse_star_weights(target, to_cms)
    assert np.allclose(weights, 1 / 1.1 ** 2)
    pred, obs = torch.tensor([2.0, 0.0]), torch.tensor([1.0, 0.0])
    w = torch.tensor([4.0, 1.0])
    assert region_loss("nse_star", pred, obs, torch.tensor([1.0, 1.0]), w).item() == pytest.approx(2.0)
    assert region_loss("mae", pred, obs, torch.tensor([10.0, 1.0]), w).item() == pytest.approx(5.0)


def test_gauge_metrics_scores_only_that_split():
    observed = np.array([[1.0, 2.0, 3.0, 4.0, 50.0], [5.0, 5.0, 5.0, 9.0, 7.0]])
    test = np.array([[True, True, True, True, False], [True, False, False, False, False]])   # gauge 1: one day
    train = np.array([[False] * 4 + [True]] * 2)
    target = RegionTarget(observed_cms=observed, has_observation=test | train,
                          split_masks={"train": train, "test": test})
    predicted = observed.copy()
    predicted[0, 4] = 0.0                                                    # a training-day error: not counted
    metrics = gauge_metrics(predicted, target, "test")
    assert list(metrics.columns) == ["n_obs", "nse", "mae", "pbias"]
    assert metrics.loc[0, "nse"] == pytest.approx(1.0) and metrics.loc[0, "pbias"] == pytest.approx(0.0)
    assert metrics.loc[0, "n_obs"] == 4 and metrics.loc[1, "n_obs"] == 1
    assert metrics.loc[1, ["nse", "mae", "pbias"]].isna().all()


def test_region_rows_per_gauge_and_ensemble():
    observed = np.array([[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], [2.0, 4.0, 6.0, 8.0, 10.0, 12.0]])
    train = np.array([[True] * 3 + [False] * 3] * 2)
    target = RegionTarget(observed, train | ~train, {"train": train, "test": ~train})
    data = SimpleNamespace(unit_ids=["A", "B"])
    predictions = {1: observed - 1, 2: observed + 1}                          # ensemble == observed
    rows, ensemble = region_rows(data, target, predictions, {1: 3, 2: 5}, [(1.5, 2.5), (3.0, 5.0)])
    assert ensemble.shape == observed.shape and np.allclose(ensemble, observed)
    assert rows["B"]["test_nse_ens"] == pytest.approx(1.0) and rows["A"]["train_mae_s1"] == pytest.approx(1.0)
    assert rows["A"]["train_hnse_s2"] == 5 and rows["B"]["train_hnse_s1"] == 3


def test_seq_config_matches_local_runner():
    from model.local import LocalRunConfig, parse_args

    run_cfg = RegionRunConfig(basin="4")                                                 # seq is the default
    assert run_cfg.inputs == "seq" and run_cfg.epochs == 45 and run_cfg.loss == "nse_star"
    cfg = run_cfg.gauge_config("LLSTM", "001-X", seed=1)
    local = LocalRunConfig(basin="4").gauge_config("LLSTM", "001-X", seed=1)
    assert cfg.seq_length == 365 and cfg.warmup_days == 364 and cfg.batch_size == Config().batch_size
    assert cfg.dynamic_feature_names == FORCING and cfg.splits == local.splits and cfg.api_k == []
    assert local.dynamic_feature_names == FORCING                                         # the same for every model
    assert cfg.unit_level == "gauge" and set(cfg.splits) == {"train", "test"} and MODEL_NAME == cfg.model_name
    assert parse_args(["--basin", "4"], defaults=RegionRunConfig())[1].epochs == 45
    assert cfg.model_name == "LLSTM-regional-seq" == run_cfg.model_label
    assert cfg.use_static_features and "relative_travel_time" not in cfg.static_features["topo"]
    assert not local.use_static_features                                                  # one node: statics scale to 0
    assert run_cfg.run_dir.name == "regional_seq"
    assert run_cfg.metrics_path("LLSTM", "ens").name == "LLSTM-regional-seq_metrics_ens.xlsx"
    for bad in ({"inputs": "lags"}, {"models": ("DLSTM",)}):
        with pytest.raises(AssertionError):
            RegionRunConfig(basin="4", **bad)


def test_pair_windows_full_year_ending_on_the_target_day():
    dynamic = torch.arange(800, dtype=torch.float32).repeat(2, 1)[..., None]           # value = day index
    x = pair_windows(dynamic, torch.zeros(2, 0), torch.tensor([1]), torch.tensor([700]), 365)
    assert x.shape == (1, 365, 1) and x[0, 0, 0] == 700 - 364 and x[0, -1, 0] == 700


def test_stacked_region_through_make_tensors():
    run_cfg = RegionRunConfig(basin="4")
    cfg = run_cfg.gauge_config("LLSTM", "001-X", seed=1)
    n_gauges, n_days = 3, 30
    split = np.array(["train"] * 20 + ["test"] * 10)
    rng = np.random.default_rng(0)
    data = SimpleNamespace(n_units=n_gauges, n_days=n_days, split_of_day=split,
                           dynamic_raw=rng.random((n_gauges, n_days, len(FORCING)), dtype="float32"),
                           static=np.zeros((n_gauges, 0), "float32"))
    observed = rng.random((n_gauges, n_days))
    train = (split == "train")[None].repeat(n_gauges, 0)
    target = RegionTarget(observed_cms=observed, has_observation=np.ones_like(train),
                          split_masks={"train": train, "test": ~train})
    inputs = make_tensors(data, target, cfg)
    assert inputs.dynamic_tensor.shape == (n_gauges, n_days, len(FORCING))
    assert inputs.target_tensor.shape == (n_gauges, n_days) and inputs.train_mask_tensor.shape == (n_gauges, n_days)
    train_rows = inputs.dynamic_tensor[:, :20].reshape(-1, len(FORCING))  # one scaler over every gauge's train days
    assert torch.allclose(train_rows.mean(0), torch.zeros(len(FORCING)), atol=1e-5)


def test_regional_weights_load_into_one_gauge_model():
    regional = _model([100.0, 200.0, 300.0])
    single = _model([500.0])
    state = {k: v for k, v in regional.state_dict().items() if k != "to_cms"}
    missing, unexpected = single.load_state_dict(state, strict=False)
    assert missing == ["to_cms"] and not unexpected
    assert torch.equal(single.encoder.weight_ih_l0, regional.encoder.weight_ih_l0)


def test_antecedent_index_matches_the_recursion():
    rain = np.random.default_rng(0).gamma(0.5, 4.0, size=(2, 500))
    for k in (0.85, 0.995):
        api = antecedent_index(rain, k)
        expected = np.empty_like(rain)
        previous = rain[:, :365].mean(1) / (1 - k)                       # steady state of the first year
        for t in range(rain.shape[1]):
            previous = rain[:, t] + k * previous
            expected[:, t] = previous
        assert np.allclose(api, expected)
    flat = antecedent_index(np.full((1, 400), 2.0), 0.95)
    assert np.allclose(flat, 2.0 / 0.05)                                  # constant rain: API at its steady state


def test_api_variant_is_a_365_day_sequence_with_8_inputs_per_step():
    run_cfg = RegionRunConfig(basin="4", inputs="api")
    cfg = run_cfg.gauge_config("LLSTM", "001-X", seed=1)
    assert cfg.seq_length == 365 and cfg.api_k == API_K
    assert cfg.warmup_days == 364 and cfg.dynamic_feature_names == FORCING
    raw = np.random.default_rng(1).random((1, 800, len(FORCING))).astype("float32")
    dynamic, names = build_dynamic_inputs(SimpleNamespace(n_units=1, n_days=800, dynamic_raw=raw), cfg)
    assert dynamic.shape == (1, 800, 8) and names[:4] == FORCING
    assert names[4:] == [f"prcp(mm/day)_api{k}" for k in API_K]
    assert run_cfg.run_dir.name == "regional_api" and run_cfg.model_label == "LLSTM-regional-api"
    static = RegionRunConfig(basin="4", inputs="api", statics=True)
    assert static.run_dir.name == "regional_api_static" and static.model_label == "LLSTM-regional-api-static"
    assert RegionRunConfig(basin="4", statics=True).run_dir.name == "regional_seq_static"


def test_region_statics_nine_fixed_attributes(tmp_path):
    folder = tmp_path / "gauges" / "attributes"
    folder.mkdir(parents=True)
    codes = ["A", "B"]
    tables = {"topo": {"area_km2": [100.0, 10000.0], "elev_mean": [500.0, 700.0], "slope_mean": [2.0, 9.0],
                       "drainage_density": [0.3, 0.5], "longest_flowpath_km": [20.0, 300.0]},
              "land": {"curve_number": [80.0, 85.0], "crops_frac": [0.6, 0.2]},
              "soil": {"soil_awc": [120.0, 160.0]}, "anth": {"total_storage": [0.0, 100.0]}}
    for name, columns in tables.items():
        table = pd.DataFrame({"station_code": ["B", "A", "C"], **{c: [v[1], v[0], 1.0] for c, v in columns.items()}})
        table.to_csv(folder / f"{name}.csv", index=False)                     # row order differs from codes
    values, names = region_statics(tmp_path, codes)
    assert values.shape == (2, 9) and names[0] == "log10_area_km2" and names[-1] == "log1p_storage_mm"
    assert values[:, 0].tolist() == [2.0, 4.0]
    assert values[1, -1] == pytest.approx(np.log1p(1000 * 100.0 / 10000.0)) and values[0, -1] == 0.0
    assert not {"p_mean", "aridity_p_pet"} & set(names)
