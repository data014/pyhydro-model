"""EA-LSTM: the masked nn.LSTM is the EA-LSTM of Kratzert et al. (2019); Kratzert's initialisation and linear head;
the YAML blocks and flags reach both runners."""

from dataclasses import replace
from importlib import import_module
from types import SimpleNamespace

import numpy as np
import pytest
import yaml

torch = pytest.importorskip("torch")

from model.ealstm import CONFIG_FILE, EALSTM, kratzert_init, read_config, run_config  # noqa: E402
from model.features import make_tensors  # noqa: E402
from model.model import DiscretizedLSTM  # noqa: E402
from model.regional import (  # noqa: E402
    RegionRunConfig,
    RegionTarget,
    build_region_model,
    fit_region,
    loss_weights,
    nse_star_weights,
    pair_windows,
    pooled_yield,
)
from model.regional_dlstm import (  # noqa: E402
    MiniInputs,
    RegionDLSTMRunConfig,
    build_region_dlstm,
    fit_region_dlstm,
    pair_discharge,
    predict_region_dlstm,
)
from model.training import predict  # noqa: E402

Lumped = import_module("model.ea-lstm-lumped").EALSTMLumpedRunConfig              # hyphens: no import statement
Discretized = import_module("model.ea-lstm-discretized").EALSTMDiscretizedRunConfig
STATICS = ["area_km2", "elev_mean", "slope_mean", "longest_flowpath_km", "drainage_density"]
KRATZERT = CONFIG_FILE.parent / "ealstm_kratzert.yaml"           # the default
IMD = ["prcp(mm/day)", "tmax(C)", "tmin(C)", "pet(mm/day)"]

D, S, H, L = 3, 2, 8, 12


def _model(cls=EALSTM, **kw):
    settings = {"n_dynamic": D, "n_static": S, "hidden_size": H, "head_sizes": [], "dropout": 0.0,
                "gauge_aggregation": "area_weighted", "unit_area_km2": np.array([100.0, 300.0]),
                "catchment_area_km2": 400.0, "initial_forget_bias": 5.0, **kw}
    return cls(**settings)


def _paper_cell(model, dynamic, static):
    """The equations of Kratzert et al. (2019), step by step -> (last h, input gate)."""
    lstm = model.encoder
    w, u, b = lstm.weight_ih_l0, lstm.weight_hh_l0, lstm.bias_ih_l0 + lstm.bias_hh_l0
    i = torch.sigmoid(static @ w[:H, D:].T + b[:H])
    h = c = torch.zeros(len(dynamic), H)
    for t in range(dynamic.shape[1]):
        f, g, o = (dynamic[:, t] @ w[H:, :D].T + h @ u[H:].T + b[H:]).chunk(3, dim=1)
        c = torch.sigmoid(f) * c + i * torch.tanh(g)
        h = torch.sigmoid(o) * torch.tanh(c)
    return h, i


def _matches_paper(model):
    dynamic, static = torch.randn(5, L, D), torch.randn(5, S)
    x = torch.cat([dynamic, static[:, None].expand(-1, L, -1)], dim=-1)
    with torch.no_grad():
        h, gate = _paper_cell(model, dynamic, static)
        expected = torch.exp(model.contribution_head(h).squeeze(-1))
        assert torch.allclose(model.eval().unit_yield(x), expected, rtol=1e-4)
    assert not torch.allclose(gate[0], gate[1])                                     # one gate per unit


def test_equals_the_paper_equations_before_and_after_training():
    torch.manual_seed(0)
    model = _model()
    _matches_paper(model)
    start = {name: p.detach().clone() for name, p in model.named_parameters()}
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-2, weight_decay=0.1)
    for _ in range(15):
        optimizer.zero_grad()
        for _ in range(2):                                                          # accumulated, as the DLSTM chunks
            (model.train().unit_yield(torch.randn(16, L, D + S)) - 1).pow(2).mean().backward()
        optimizer.step()
    assert (model.encoder.weight_ih_l0[model.mask_ih == 0] == 0).all()
    assert (model.encoder.weight_hh_l0[model.mask_hh == 0] == 0).all()
    assert all(not torch.equal(p, start[name]) for name, p in model.named_parameters())
    moved = model.encoder.weight_ih_l0 != start["encoder.weight_ih_l0"]
    assert moved[:H, D:].any() and moved[H:, :D].any()                              # the static gate and the rest train
    _matches_paper(model)


def test_checkpoint_loads_into_the_plain_model_and_bad_settings_raise():
    model = _model()
    plain = _model(DiscretizedLSTM)
    plain.load_state_dict(model.state_dict())                                       # masks are not saved
    x = torch.randn(4, L, D + S)
    assert torch.equal(model.eval().unit_yield(x), plain.eval().unit_yield(x))
    assert (model.encoder.bias_hh_l0[H:2 * H] == 5).all()
    for bad in ({"n_static": 0}, {"num_layers": 2}):
        with pytest.raises(ValueError):
            _model(**bad)


def _plain_yaml(tmp_path):
    """The Kratzert YAML without its `model` block: PyTorch's initialisation and the exp output."""
    content = yaml.safe_load(KRATZERT.read_text(encoding="utf-8"))
    del content["model"]
    path = tmp_path / "plain.yaml"
    path.write_text(yaml.safe_dump(content), encoding="utf-8")
    return path


def test_kratzert_yaml_is_the_default_and_the_model_block_is_optional(tmp_path):
    assert CONFIG_FILE == KRATZERT
    phase, lumped = run_config(Lumped, ["--basin", "4"])
    assert phase == "all" and lumped.variant == "ealstm" and lumped.init == "kratzert"
    assert lumped.config_overrides["output_activation"] == "linear"
    _, plain = run_config(Lumped, ["--basin", "4", "--config", str(_plain_yaml(tmp_path))])
    assert plain.init == "pytorch" and plain.model_class is EALSTM
    assert plain.gauge_config("LLSTM", "001-X", 1).output_activation == "exp"


def test_flags_override_the_yaml_and_name_the_outputs():
    args = ["--basin", "4", "--phase", "train", "--epochs", "2", "--seeds", "7", "--run-tag", "t", "--loss", "mae"]
    phase, lumped = run_config(Lumped, args)
    assert phase == "train" and (lumped.epochs, lumped.seeds, lumped.loss) == (2, (7,), "mae")
    assert lumped.config_overrides["outlier_action"] == "none" and lumped.hidden_size == 256
    assert lumped.run_dir.name == "regional_ealstm_lumped_t"
    assert lumped.metrics_path("LLSTM", "ens").name == "EALSTM-regional-lumped_metrics_ens.xlsx"
    _, mini = run_config(Discretized, [*args, "--gpu-max-gb", "8"])
    assert mini.gpu_max_gb == 8 and mini.gpu_reserve_gb == 1 and mini.epochs == 2
    assert mini.run_dir.name == "regional_ealstm_discretized_t"
    assert mini.metrics_path("DLSTM", "seeds").name == "EALSTM-regional-discretized_metrics_seeds.xlsx"
    assert RegionRunConfig.model_class is RegionDLSTMRunConfig.model_class is DiscretizedLSTM


DYN = {"dynamic": ["prcp(mm/day)"]}


@pytest.mark.parametrize("change, variant", [
    ({"extra": {}}, "ealstm"), ({"run": {"epoch": 3}}, "ealstm"), ({"config": {"hidden_size": 64}}, "ealstm"),
    ({"config": {"output_activation": "exp"}}, "ealstm"), ({"config": {"typo": 1}}, "ealstm"),
    ({"model": {"init": "xavier"}}, "ealstm"),
    ({"lumped": {"ealstm": {**DYN, "static": {"hydro": ["q_mean"]}}}}, "ealstm"),
    ({"lumped": {"ealstm": {**DYN, "static": {}}}}, "ealstm"),
    ({"lumped": {"ealstm": {"static": {"topo": ["x"]}}}}, "ealstm"),
    ({"lumped": {"none": {**DYN, "static": {"topo": ["elev_mean"]}}}}, "none"),
    ({"lumped": {"memory": {"gpu_max_gb": 4}, "ealstm": {**DYN, "static": {"topo": ["x"]}}}}, "ealstm"),
    ({"lumped": {"ealstm": {**DYN, "static": {"topo": ["elev_mean"]}}}}, "lstm_with_statics")])   # no such block
def test_bad_yaml_stops_the_run(tmp_path, change, variant):
    content = {**yaml.safe_load(CONFIG_FILE.read_text(encoding="utf-8")), **change}
    path = tmp_path / "bad.yaml"
    path.write_text(yaml.safe_dump(content), encoding="utf-8")
    with pytest.raises(SystemExit):
        read_config(path, "lumped", variant)


def test_kratzert_yaml_six_runs():
    expected = {"ealstm": (EALSTM, 11), "lstm_with_statics": (DiscretizedLSTM, 11), "none": (DiscretizedLSTM, 0)}
    for runner, approach, unit in ((Lumped, "lumped", "LLSTM"), (Discretized, "discretized", "DLSTM")):
        for variant, (model_type, n_static) in expected.items():
            _, run_cfg = run_config(runner, ["--basin", "4", "--config", str(KRATZERT), "--variant", variant])
            cfg = run_cfg.gauge_config(unit, "001-X", 1)
            n_static += approach == "discretized" and variant != "none"                  # + relative_travel_time
            assert sum(len(c) for c in cfg.static_features.values()) == n_static
            assert cfg.use_static_features == (variant != "none") and cfg.dynamic_feature_names == IMD
            assert (cfg.seq_length, cfg.dropout, cfg.hidden_size, cfg.batch_size, cfg.max_epochs) == \
                (365, .4, 256, 256, 30)
            assert cfg.lr_schedule == {1: 1e-3, 11: 5e-4, 21: 1e-4} and cfg.initial_forget_bias == 5
            assert cfg.output_activation == "linear" and cfg.outlier_action == "none" and run_cfg.init == "kratzert"
            assert run_cfg.seeds == tuple(range(1, 6)) and run_cfg.loss == "nse_star"
            assert run_cfg.run_dir.name == f"regional_{variant}_{approach}_kratzert_noclim"
            assert cfg.model_name == run_cfg.model_label
            prefix = {"ealstm": "EALSTM", "lstm_with_statics": "LSTM-with-statics", "none": "LSTM"}[variant]
            assert cfg.model_name == f"{prefix}-regional-{approach}"
            torch.manual_seed(0)
            model = run_cfg.model_class(n_dynamic=4, n_static=n_static, hidden_size=H, head_sizes=[], dropout=0.0,
                                        gauge_aggregation="area_weighted", unit_area_km2=np.array([1.0]),
                                        catchment_area_km2=1.0, initial_forget_bias=5.0, output_activation="linear",
                                        output_scale=(1.5, 3.6))
            assert type(model) is model_type and (model.encoder.bias_ih_l0 == 0).all()
    with pytest.raises(AssertionError):                                       # travel time is 0 for a whole watershed
        Lumped(basin="4", static_features={"topo": ["relative_travel_time"]})


def test_lstm_with_statics_yaml():
    path = CONFIG_FILE.parent / "lstm_with_statics.yaml"
    _, run_cfg = run_config(Discretized, ["--basin", "4", "--config", str(path), "--variant", "lstm_with_statics"])
    cfg = run_cfg.gauge_config("DLSTM", "001-X", 1)
    assert (cfg.seq_length, cfg.dropout, cfg.hidden_size, cfg.batch_size, cfg.max_epochs) == (365, .3, 256, 256, 30)
    assert cfg.dynamic_feature_names == ["prcp(mm/day)", "tmin(C)", "tmax(C)"] and cfg.use_static_features
    assert cfg.static_features == {
        "topo": ["area_km2", "elev_mean", "slope_mean", "longest_flowpath_km", "drainage_density",
                 "relative_travel_time"],
        "land": ["curve_number"]}
    assert run_cfg.seeds == tuple(range(1, 6)) and run_cfg.loss == "nse_star" and run_cfg.init == "kratzert"
    assert run_cfg.run_dir.name == "regional_lstm_with_statics_discretized"
    assert cfg.model_name == "LSTM-with-statics-regional-discretized"
    _, lumped = run_config(Lumped, ["--basin", "4", "--config", str(path), "--variant", "lstm_with_statics"])
    cfg = lumped.gauge_config("LLSTM", "001-X", 1)
    assert (cfg.seq_length, cfg.dropout, cfg.hidden_size, cfg.batch_size) == (365, .3, 256, 256)
    assert cfg.static_features == {"topo": ["area_km2", "elev_mean", "slope_mean", "longest_flowpath_km",
                                            "drainage_density"], "land": ["curve_number"]}
    assert lumped.run_dir.name == "regional_lstm_with_statics_lumped"


def test_kratzert_init_lstm_and_ealstm():
    torch.manual_seed(0)
    plain = kratzert_init(_model(DiscretizedLSTM))
    w, u, eye = plain.encoder.weight_ih_l0, plain.encoder.weight_hh_l0, torch.eye(H)
    assert torch.allclose(w.T @ w, torch.eye(D + S), atol=1e-5)                       # orthogonal columns
    assert torch.equal(u, eye.repeat(4, 1)) and (plain.encoder.bias_ih_l0 == 0).all()
    assert (plain.encoder.bias_hh_l0[H:2 * H] == 5).all() and plain.encoder.bias_hh_l0[:H].abs().sum() == 0
    assert plain.encoder.bias_hh_l0[2 * H:].abs().sum() == 0
    model = kratzert_init(_model())
    w, u = model.encoder.weight_ih_l0, model.encoder.weight_hh_l0
    gate, rest = w[:H, D:], w[H:, :D]
    assert torch.allclose(gate.T @ gate, torch.eye(S), atol=1e-5)
    assert torch.allclose(rest.T @ rest, torch.eye(D), atol=1e-5)
    assert (w[model.mask_ih == 0] == 0).all() and (u[model.mask_hh == 0] == 0).all()
    assert torch.equal(u[H:], eye.repeat(3, 1)) and (model.encoder.bias_hh_l0[H:2 * H] == 5).all()
    _matches_paper(model)


def test_linear_head_scaling_clip_and_loss():
    torch.manual_seed(0)
    model = _model(output_activation="linear", output_scale=(1.5, 3.0))
    x = torch.randn(64, L, D + S)
    model.eval()
    with torch.no_grad():
        q = model.unit_yield(x)
        z = model.contribution_head(model.encoder(x)[0][:, -1]).squeeze(-1)
    assert torch.allclose(q, (1.5 + 3.0 * z).clamp(min=0))
    model.contribution_head[-1].bias.data.fill_(-5.0)                                # force negative flows
    with torch.no_grad():
        assert (model.eval().unit_yield(x) == 0).all() and (model.train().unit_yield(x) < 0).any()
    assert "output_mean" in model.state_dict() and "output_mean" not in _model().state_dict()
    with pytest.raises(ValueError):
        _model(output_activation="linear")
    observed = np.array([[1.0, 3.0, 5.0], [2.0, 2.0, 8.0]])
    target = RegionTarget(observed, np.ones_like(observed, bool), {"train": np.ones_like(observed, bool)})
    to_cms = np.array([1.0, 2.0])
    mean, std = pooled_yield(target, to_cms)
    assert mean == pytest.approx(np.mean([1, 3, 5, 1, 1, 4])) and std == pytest.approx(np.std([1, 3, 5, 1, 1, 4]))
    assert np.allclose(loss_weights(target, to_cms, "linear"), nse_star_weights(target, to_cms) / std ** 2)
    assert np.allclose(loss_weights(target, to_cms, "exp"), nse_star_weights(target, to_cms))


def _target(observed, n_train, warmup):
    days = np.arange(observed.shape[1])
    masks = {"train": (days < n_train) & (days >= warmup), "test": days >= n_train}
    return RegionTarget(observed, np.ones_like(observed, bool),
                        {name: np.tile(mask, (len(observed), 1)) for name, mask in masks.items()})


@pytest.mark.parametrize("plain, variant", [(True, "ealstm"), (False, "ealstm"), (False, "none")])
def test_lumped_fits_and_predicts(tmp_path, plain, variant):
    rng = np.random.default_rng(0)
    config = _plain_yaml(tmp_path) if plain else KRATZERT
    _, run_cfg = run_config(Lumped, ["--basin", "4", "--config", str(config), "--variant", variant])
    cfg = replace(run_cfg.gauge_config("LLSTM", "x", 1), hidden_size=H, seq_length=5, batch_size=16)
    n_static = 0 if variant == "none" else 6
    areas = np.array([100.0, 900.0, 50.0])
    data = SimpleNamespace(n_units=3, n_days=40, split_of_day=np.array(["train"] * 25 + ["test"] * 15),
                           dynamic_raw=rng.random((3, 40, 4), dtype="float32"),
                           static=rng.random((3, n_static), dtype="float32"), unit_area_km2=areas,
                           catchment_area_km2=1050.0)
    target = _target(rng.random((3, 40)) * 10 + 1, 25, 4)
    inputs = make_tensors(data, target, cfg)
    model = build_region_model(inputs, data, target, cfg, run_cfg.model_class)
    assert type(model) is (EALSTM if variant == "ealstm" else DiscretizedLSTM)
    assert (cfg.output_activation == "linear") == hasattr(model, "output_std")
    weights = loss_weights(target, areas / 86.4, cfg.output_activation)
    model, history = fit_region(model, inputs, target, cfg, 2, weights, "nse_star")
    assert len(history) == 2 and np.isfinite(history["median_train_nse"].iloc[-1])
    if variant == "ealstm":
        assert (model.encoder.weight_hh_l0[:H] == 0).all()
    _, predicted = predict(model, inputs, np.arange(4, 40))
    assert np.isfinite(predicted[:, 4:]).all() and (predicted[:, 4:] >= 0).all()


@pytest.mark.parametrize("plain, variant", [(True, "ealstm"), (False, "lstm_with_statics")])
def test_discretized_fits_and_predicts(tmp_path, plain, variant):
    rng = np.random.default_rng(1)
    config = _plain_yaml(tmp_path) if plain else KRATZERT
    _, run_cfg = run_config(Discretized, ["--basin", "4", "--config", str(config), "--variant", variant])
    cfg = replace(run_cfg.gauge_config("DLSTM", "x", 1), hidden_size=H, seq_length=5, batch_size=8)
    row_area, areas = np.array([60.0, 40.0, 900.0]), np.array([100.0, 900.0])           # gauges with 2 and 1 minis
    target = _target(rng.random((2, 40)) * 10 + 1, 25, 4)
    inputs = MiniInputs(
        dynamic_tensor=torch.randn(3, 40, 4), static_tensor=torch.randn(3, 17),
        target_tensor=torch.tensor(target.observed_cms, dtype=torch.float32), offsets=torch.tensor([0, 2]),
        counts=torch.tensor([2, 1]), max_count=2, dynamic_names=IMD, seq_length=5)
    from model.training import DEVICE
    inputs = inputs.to(DEVICE)
    model = build_region_dlstm(inputs, SimpleNamespace(row_area_km2=row_area), SimpleNamespace(unit_area_km2=areas),
                               target, cfg, run_cfg.model_class)
    assert type(model) is (EALSTM if variant == "ealstm" else DiscretizedLSTM)
    model, history = fit_region_dlstm(model, inputs, target, cfg, 2,
                                      loss_weights(target, areas / 86.4, cfg.output_activation),
                                      areas / 86.4, "nse_star", chunk_seqs=4)
    assert len(history) == 2 and np.isfinite(history["median_train_nse"].iloc[-1])
    if variant == "ealstm":
        assert (model.encoder.weight_ih_l0[:H, :4] == 0).all()
    predicted = predict_region_dlstm(model, inputs, np.arange(4, 40), chunk_seqs=4)
    assert np.isfinite(predicted[:, 4:]).all() and (predicted[:, 4:] >= 0).all()
    if cfg.output_activation == "linear":                     # clipped on the gauge sum, not mini by mini
        model.eval()
        model.contribution_head[-1].bias.data.fill_(-1.0)
        days = torch.arange(4, 40, device=DEVICE)
        gauges = torch.zeros(len(days), dtype=torch.long, device=DEVICE)
        with torch.no_grad():
            total = pair_discharge(model, inputs, gauges, days)
            x = pair_windows(inputs.dynamic_tensor, inputs.static_tensor, torch.zeros_like(days), days, 5)
            y = pair_windows(inputs.dynamic_tensor, inputs.static_tensor, torch.ones_like(days), days, 5)
            raw = model.unit_yield(x, clip=False) * model.to_cms[0] + model.unit_yield(y, clip=False) * model.to_cms[1]
        assert torch.allclose(total, raw.clamp(min=0), rtol=1e-4, atol=1e-5)
