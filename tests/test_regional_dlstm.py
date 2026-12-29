"""Regional DLSTM: pair expansion, gauge sums, chunked gradients, settings of the local DLSTM run."""

from types import SimpleNamespace

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from model.model import DiscretizedLSTM  # noqa: E402
from model.regional import RegionTarget  # noqa: E402
from model.regional_dlstm import (  # noqa: E402
    LR_SCHEDULE,
    MODEL_LABEL,
    MiniInputs,
    MiniStack,
    RegionDLSTMRunConfig,
    build_region_dlstm,
    expand_pairs,
    fit_region_dlstm,
    pair_discharge,
    plan_chunks,
    predict_region_dlstm,
)
from model.regional import nse_star_weights, region_loss  # noqa: E402

COUNTS = [3, 1, 2]                   # minis of gauges 0, 1, 2 -> rows 0-2, 3, 4-5


def _region(n_days=40, seq_length=5, n_dynamic=2, n_static=1, seed=0):
    rng = np.random.default_rng(seed)
    counts = np.array(COUNTS)
    offsets = np.concatenate([[0], np.cumsum(counts)[:-1]])
    n_rows = int(counts.sum())
    observed = rng.random((len(counts), n_days)) * 10 + 1
    inputs = MiniInputs(
        dynamic_tensor=torch.randn(n_rows, n_days, n_dynamic), static_tensor=torch.randn(n_rows, n_static),
        target_tensor=torch.tensor(observed, dtype=torch.float32),
        offsets=torch.as_tensor(offsets), counts=torch.as_tensor(counts), max_count=int(counts.max()),
        dynamic_names=[f"f{j}" for j in range(n_dynamic)], seq_length=seq_length)
    row_area = np.array([100.0, 50.0, 25.0, 400.0, 30.0, 70.0])
    model = DiscretizedLSTM(n_dynamic=n_dynamic, n_static=n_static, hidden_size=8, head_sizes=[], dropout=0.0,
                            gauge_aggregation="area_weighted", unit_area_km2=row_area,
                            catchment_area_km2=float(row_area.sum()), initial_forget_bias=5.0)
    return model, inputs, observed, row_area


def test_expand_pairs_lists_every_mini_of_each_pair():
    _, inputs, _, _ = _region()
    rows, pair, within = expand_pairs(torch.tensor([2, 0, 1, 2]), inputs.offsets, inputs.counts)
    assert rows.tolist() == [4, 5, 0, 1, 2, 3, 4, 5]
    assert pair.tolist() == [0, 0, 1, 1, 1, 2, 3, 3]
    assert within.tolist() == [0, 1, 0, 1, 2, 0, 0, 1]


def test_pair_discharge_equals_the_local_forward_of_each_gauge():
    torch.manual_seed(0)
    model, inputs, _, row_area = _region()
    model.eval()
    days = torch.tensor([10, 20, 39])
    for g, (first, n) in enumerate(zip(inputs.offsets.tolist(), inputs.counts.tolist())):
        rows = slice(first, first + n)
        local = DiscretizedLSTM(n_dynamic=2, n_static=1, hidden_size=8, head_sizes=[], dropout=0.0,
                                gauge_aggregation="area_weighted", unit_area_km2=row_area[rows],
                                catchment_area_km2=float(row_area[rows].sum()))
        local.load_state_dict({k: v for k, v in model.state_dict().items() if k != "to_cms"}, strict=False)
        local.eval()
        offsets = torch.arange(-inputs.seq_length + 1, 1)
        windows = inputs.dynamic_tensor[rows][:, days[:, None] + offsets]               # [N, B, L, F]
        expected, _ = local(windows, inputs.static_tensor[rows])
        with torch.no_grad():
            got = pair_discharge(model, inputs, torch.full((3,), g), days)
        assert torch.allclose(got, expected, rtol=1e-5)


def test_plan_chunks_keeps_pairs_whole_and_under_the_cap():
    chunks = plan_chunks(np.array([3, 1, 2, 3, 3, 1]), cap=4)
    assert [c.tolist() for c in chunks] == [[0, 1], [2], [3], [4, 5]]
    assert [c.tolist() for c in plan_chunks(np.array([5, 1]), cap=3)] == [[0], [1]]   # an oversized pair alone


def test_chunked_gradient_equals_the_whole_batch():
    torch.manual_seed(1)
    model, inputs, observed, _ = _region()
    to_cms = torch.tensor([175.0, 400.0, 100.0]) / 86.4
    observed_mm = inputs.target_tensor / to_cms[:, None]
    weight = torch.tensor([1.0, 2.0, 0.5])
    g = torch.tensor([0, 2, 1, 0, 2, 1, 1])
    d = torch.tensor([5, 9, 12, 30, 31, 33, 39])

    def loss_of(gg, dd):
        return region_loss("nse_star", pair_discharge(model, inputs, gg, dd) / to_cms[gg], observed_mm[gg, dd],
                           to_cms[gg], weight[gg])

    model.zero_grad()
    loss_of(g, d).backward()
    whole = [p.grad.clone() for p in model.parameters()]
    model.zero_grad()
    for chunk in plan_chunks(inputs.counts[g].numpy(), cap=4):
        (loss_of(g[chunk], d[chunk]) * (len(chunk) / len(g))).backward()
    for full, accumulated in zip(whole, [p.grad for p in model.parameters()]):
        assert torch.allclose(full, accumulated, rtol=1e-4, atol=1e-7)


def test_fit_and_predict_run_end_to_end():
    torch.manual_seed(2)
    _, inputs, observed, row_area = _region()
    n_days = observed.shape[1]
    split = np.array(["train"] * 25 + ["test"] * 15)
    after_warmup = np.arange(n_days) >= inputs.seq_length - 1
    train, test = (split == "train") & after_warmup, (split == "test") & after_warmup
    target = RegionTarget(observed_cms=observed, has_observation=np.ones_like(observed, bool),
                          split_masks={"train": np.tile(train, (3, 1)), "test": np.tile(test, (3, 1))})
    stack = SimpleNamespace(row_area_km2=row_area)
    gauge_areas = np.array([175.0, 400.0, 100.0])
    region = SimpleNamespace(unit_area_km2=gauge_areas)
    cfg = RegionDLSTMRunConfig(basin="4").gauge_config("DLSTM", "x", 1)
    from dataclasses import replace
    cfg = replace(cfg, hidden_size=8, batch_size=8, seq_length=inputs.seq_length, train_eval_every=1)
    model = build_region_dlstm(inputs, stack, region, target, cfg)
    weights = nse_star_weights(target, gauge_areas / 86.4)
    model, history = fit_region_dlstm(model, inputs, target, cfg, 2, weights, gauge_areas / 86.4, "nse_star", 4)
    assert len(history) == 2 and history["median_train_nse"].notna().all()
    days = np.flatnonzero(after_warmup)
    predicted = predict_region_dlstm(model, inputs, days, chunk_seqs=4)
    assert predicted.shape == observed.shape and np.isfinite(predicted[:, days]).all()
    assert np.isnan(predicted[:, : inputs.seq_length - 1]).all() and (predicted[:, days] >= 0).all()


def test_defaults_match_the_local_dlstm_run():
    run_cfg = RegionDLSTMRunConfig(basin="4")
    assert (run_cfg.epochs, run_cfg.batch_size, run_cfg.seq_length, run_cfg.hidden_size, run_cfg.num_layers,
            run_cfg.dropout, run_cfg.eval_every, run_cfg.seeds) == (30, 256, 365, 256, 1, 0.3, 5, (1, 2, 3, 4, 5))
    assert run_cfg.train_period == ("1985-06-01", "1995-05-31") and run_cfg.test_period == ("1995-06-01", "2005-05-31")
    assert (run_cfg.gpu_reserve_gb, run_cfg.gpu_max_gb, run_cfg.ram_reserve_gb) == (2.0, 20.0, 2.0)
    cfg = run_cfg.gauge_config("DLSTM", "001-X", seed=1)
    assert cfg.unit_level == "mini" and cfg.use_static_features and cfg.model_name == MODEL_LABEL
    assert cfg.dynamic_feature_names == ["prcp(mm/day)", "tmax(C)", "tmin(C)"]
    assert cfg.lr_schedule == LR_SCHEDULE and cfg.initial_forget_bias == 5.0 and cfg.gradient_clip_norm == 1.0
    assert cfg.weight_decay == 0.0 and cfg.hidden_size == 256 and cfg.dropout == 0.3
    assert run_cfg.run_dir.name == "regional_dlstm"
    assert RegionDLSTMRunConfig(basin="4", run_tag="h256b256").run_dir.name == "regional_dlstm_h256b256"
    assert run_cfg.metrics_path("DLSTM", "ens").name == "DLSTM-regional_metrics_ens.xlsx"
    for bad in ({"models": ("LLSTM",)}, {"inputs": "api"}, {"statics": True}, {"gpu_max_gb": 0}):
        with pytest.raises(AssertionError):
            RegionDLSTMRunConfig(basin="4", **bad)


def test_main_flags_reach_the_config(monkeypatch):
    import model.regional_dlstm as runner
    seen = {}
    monkeypatch.setattr(runner, "select_gauges", lambda cfg: seen.setdefault("select", cfg))
    monkeypatch.setattr(runner, "train_region_dlstm", lambda cfg: seen.setdefault("train", cfg))
    runner.main(["--basin", "4", "--phase", "all", "--gpu-max-gb", "12", "--ram-reserve-gb", "3", "--seeds", "1"])
    cfg = seen["train"]
    assert cfg.gpu_max_gb == 12 and cfg.ram_reserve_gb == 3 and cfg.gpu_reserve_gb == 2 and cfg.seeds == (1,)
    assert cfg.hidden_size == 256 and cfg.models == ("DLSTM",)


def test_ministack_rows():
    stack = MiniStack(mini_ids=["a", "b", "a"], row_gauge=np.array([0, 0, 1]), row_area_km2=np.ones(3),
                      dynamic_raw=None, static=np.zeros((3, 0)), static_names=[], offsets=np.array([0, 2]),
                      counts=np.array([2, 1]))
    assert stack.n_rows == 3


def test_memory_budget_passes_a_device_index(monkeypatch):
    """torch >= 2.15 refuses set_per_process_memory_fraction(f, torch.device("cuda")): it needs an index."""
    from torch.cuda._utils import _get_device_index

    import model.regional_dlstm as rd

    calls = {}
    monkeypatch.setattr(rd, "DEVICE", rd.torch.device("cuda"))
    monkeypatch.setattr(rd.torch.cuda, "mem_get_info", lambda device=None: (30 * rd.GB, 32 * rd.GB))
    monkeypatch.setattr(rd.torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(rd.torch.cuda, "get_device_name", lambda device=None: "fake GPU")
    monkeypatch.setattr(rd.torch.cuda, "set_per_process_memory_fraction",
                        lambda fraction, device: calls.update(fraction=fraction, index=_get_device_index(device)))
    monkeypatch.setattr(rd.torch.cuda, "get_per_process_memory_fraction", lambda device=None: 1.0)
    out = rd.memory_budget(SimpleNamespace(gpu_max_gb=14.0, gpu_reserve_gb=2.0, ram_reserve_gb=2.0))
    assert calls == {"fraction": 14 / 32, "index": 0} and out["gpu_budget_gb"] == 14.0
    # a cap already set (the GPU server's 16 GB) is never raised, whatever gpu_max_gb asks for
    monkeypatch.setattr(rd.torch.cuda, "get_per_process_memory_fraction", lambda device=None: 0.5)
    out = rd.memory_budget(SimpleNamespace(gpu_max_gb=32.0, gpu_reserve_gb=1.0, ram_reserve_gb=1.0))
    assert calls["fraction"] == 0.5 and out["gpu_budget_gb"] == 16.0 and out["gpu_cap_before_gb"] == 16.0


def test_gpu_use_text_shows_this_run_and_the_card(monkeypatch):
    import model.regional_dlstm as rd

    assert rd.gpu_use_text() == "" or rd.DEVICE.type == "cuda"
    monkeypatch.setattr(rd, "DEVICE", rd.torch.device("cuda"))
    monkeypatch.setattr(rd.torch.cuda, "mem_get_info", lambda device=None: (2 * rd.GB, 32 * rd.GB))
    monkeypatch.setattr(rd.torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(rd.torch.cuda, "get_per_process_memory_fraction", lambda device=None: 15 / 32)
    monkeypatch.setattr(rd.torch.cuda, "max_memory_reserved", lambda device=None: 14.5 * rd.GB)
    assert rd.gpu_use_text() == " | GPU: this run 14.5 GB (cap 15.0), card 30.0 of 32.0 GB"


def test_fit_retries_a_batch_in_smaller_chunks_when_out_of_gpu_memory(monkeypatch, capsys):
    """A chunk over 4 sequences "runs out of GPU memory": the batch is redone in smaller chunks and training goes on;
    at one gauge per chunk the error is raised."""
    import model.regional_dlstm as rd

    torch.manual_seed(3)
    _, inputs, observed, row_area = _region()
    after_warmup = np.arange(observed.shape[1]) >= inputs.seq_length - 1
    target = RegionTarget(observed_cms=observed, has_observation=np.ones_like(observed, bool),
                          split_masks={"train": np.tile(after_warmup, (3, 1))})
    gauge_areas = np.array([175.0, 400.0, 100.0])
    from dataclasses import replace
    cfg = replace(RegionDLSTMRunConfig(basin="4").gauge_config("DLSTM", "x", 1), hidden_size=8, batch_size=8,
                  seq_length=inputs.seq_length, train_eval_every=0)
    model = build_region_dlstm(inputs, SimpleNamespace(row_area_km2=row_area),
                               SimpleNamespace(unit_area_km2=gauge_areas), target, cfg)
    weights = nse_star_weights(target, gauge_areas / 86.4)
    real = rd.pair_discharge

    def tight_memory(model, inputs, g, d):
        if int(inputs.counts[g].sum()) > 4:
            raise torch.cuda.OutOfMemoryError("CUDA out of memory (test)")
        return real(model, inputs, g, d)

    monkeypatch.setattr(rd, "pair_discharge", tight_memory)
    _, history = fit_region_dlstm(model, inputs, target, cfg, 1, weights, gauge_areas / 86.4, "nse_star", 12)
    assert len(history) == 1 and np.isfinite(history["loss"]).all()
    assert "out of GPU memory: this batch again, in chunks of <= 9 sequences" in capsys.readouterr().out
    assert history["chunk_seqs"].iloc[-1] <= 4                              # the smaller size is kept
    monkeypatch.setattr(rd, "pair_discharge", lambda *a: (_ for _ in ()).throw(torch.cuda.OutOfMemoryError("x")))
    with pytest.raises(torch.cuda.OutOfMemoryError):                        # nothing smaller to try
        fit_region_dlstm(model, inputs, target, cfg, 1, weights, gauge_areas / 86.4, "nse_star", 3)


def _tiny_run(monkeypatch, folder, **changes):
    """train_region_dlstm on 3 synthetic gauges -> (metrics table, seeds that were trained)."""
    from dataclasses import dataclass

    import pandas as pd

    import model.regional_dlstm as rd
    from model.regional import RegionData

    @dataclass
    class TinyConfig(RegionDLSTMRunConfig):
        @property
        def run_dir(self):
            return folder

    rng, n_days, areas = np.random.default_rng(0), 60, np.array([175.0, 400.0, 100.0])
    ids, row_area = ["a", "b", "c"], np.array([100.0, 50.0, 25.0, 400.0, 30.0, 70.0])
    observed, split = rng.random((3, n_days)) * 10 + 1, np.array(["train"] * 40 + ["test"] * 20)
    past = np.arange(n_days) >= 4
    target = RegionTarget(observed_cms=observed, has_observation=np.ones_like(observed, bool), split_masks={
        name: np.tile((split == name) & past, (3, 1)) for name in ("train", "test")})
    data = RegionData(basin_dir=folder, unit_ids=ids, gauge_names=ids,
                      dates=pd.date_range("2000-01-01", periods=n_days),
                      split_of_day=split, dynamic_raw=None, static=None, static_names=[], unit_area_km2=areas,
                      catchment_area_km2=675.0, record_cms=observed, catchment_rain_mm=np.zeros_like(observed))
    stack = MiniStack(mini_ids=list("abcdef"), row_gauge=np.repeat([0, 1, 2], COUNTS), row_area_km2=row_area,
                      dynamic_raw=rng.random((6, n_days, 3)).astype("float32"),
                      static=rng.random((6, 1)).astype("float32"), static_names=["s"], offsets=np.array([0, 3, 4]),
                      counts=np.array(COUNTS))
    folder.mkdir(exist_ok=True)
    pd.DataFrame({"station_code": ids}).to_csv(folder / rd.SELECTED_FILE, index=False)
    trained, fit = [], fit_region_dlstm

    def counted_fit(*args):
        trained.append(1)
        return fit(*args)

    monkeypatch.setattr(rd, "load_mini_region", lambda *a: (data, target, stack, []))
    monkeypatch.setattr(rd, "write_plots", lambda *a: None)
    monkeypatch.setattr(rd, "fit_region_dlstm", counted_fit)
    settings = dict(basin="4", epochs=2, seeds=(1, 2), batch_size=16, seq_length=5, hidden_size=8, eval_every=1,
                    ram_reserve_gb=0.0) | changes
    return rd.train_region_dlstm(TinyConfig(**settings)), len(trained)


def test_resume_keeps_finished_seeds_and_changes_no_score(monkeypatch, tmp_path):
    import pandas as pd
    whole, n = _tiny_run(monkeypatch, tmp_path / "whole")
    assert n == 2
    first, n = _tiny_run(monkeypatch, tmp_path / "cut", seeds=(1,), resume=True)       # stopped after seed 1
    assert n == 1
    resumed, n = _tiny_run(monkeypatch, tmp_path / "cut", resume=True)
    assert n == 1, "seed 1 must be loaded, seed 2 trained"
    pd.testing.assert_frame_equal(resumed, whole, check_exact=False, rtol=1e-6)
    again, n = _tiny_run(monkeypatch, tmp_path / "cut", resume=True, gpu_max_gb=9.0)   # memory limits may change
    assert n == 0
    _, n = _tiny_run(monkeypatch, tmp_path / "cut")                                    # default: everything again
    assert n == 2


@pytest.mark.parametrize("damage_last", [False, True])
def test_a_cut_during_a_seed_continues_after_the_last_saved_epoch(monkeypatch, tmp_path, capsys, damage_last):
    """Stopped in epoch 4 of 5 of seed 2 -> the same scores and weights as an uninterrupted run."""
    import pandas as pd

    import model.regional_dlstm as rd
    whole, _ = _tiny_run(monkeypatch, tmp_path / "whole", epochs=5)
    folder, step, calls = tmp_path / "cut", rd.set_lr, []

    def cut(optimizer, lr):
        calls.append(1)
        if len(calls) == 5 + 4:
            raise KeyboardInterrupt                                    # not an Exception: ends the run at once
        step(optimizer, lr)

    monkeypatch.setattr(rd, "set_lr", cut)
    with pytest.raises(KeyboardInterrupt):
        _tiny_run(monkeypatch, folder, epochs=5, resume=True)
    monkeypatch.setattr(rd, "set_lr", step)
    last = next(folder.glob("*_S2_checkpoint.pt"))
    if damage_last:
        last.write_bytes(bytes(last.stat().st_size))                   # the epoch before is used
    with pytest.raises(SystemExit, match="other settings.*epochs"):
        _tiny_run(monkeypatch, folder, epochs=6, seeds=(2,), resume=True)
    capsys.readouterr()
    resumed, n = _tiny_run(monkeypatch, folder, epochs=5, resume=True)
    assert n == 1 and f"continuing after epoch {2 if damage_last else 3}" in capsys.readouterr().out
    pd.testing.assert_frame_equal(resumed, whole, check_exact=False, rtol=1e-6)
    a, b = (torch.load(next((tmp_path / f).glob("*_S2_final.pt")), weights_only=True) for f in ("whole", "cut"))
    assert all(torch.equal(a[k], b[k]) for k in a)
    assert len(pd.read_csv(next(folder.glob("*_S2_history.csv")))) == 5
    assert not list(folder.glob("*checkpoint*"))


def test_resume_refuses_other_settings_and_retrains_damaged_files(monkeypatch, tmp_path):
    whole, _ = _tiny_run(monkeypatch, tmp_path, resume=True)
    with pytest.raises(SystemExit, match="other settings.*epochs"):
        _tiny_run(monkeypatch, tmp_path, resume=True, epochs=3)
    weights = next(tmp_path.glob("*_S2_final.pt"))
    weights.write_bytes(bytes(weights.stat().st_size))                 # zeros, as after the crash of 24 December
    resumed, n = _tiny_run(monkeypatch, tmp_path, resume=True)
    assert n == 1
    assert np.allclose(resumed["test_nse_ens"], whole["test_nse_ens"])


def test_confirm_chunk_shrinks_until_one_real_pass_fits(monkeypatch, capsys):
    """The linear estimate (12) is too big: a real pass over 8 sequences "runs out of GPU memory"; 12 -> 9 -> 6 fits.
    When even one gauge's minis do not fit, the run stops with a message."""
    import model.regional_dlstm as rd

    _, inputs, _, _ = _region()
    tried = []

    def fake_pass(model, inputs, cfg, n):
        tried.append(n)
        if n > 8:
            raise torch.cuda.OutOfMemoryError("CUDA out of memory (test)")
        return n * rd.GB // 4

    monkeypatch.setattr(rd, "probe_pass", fake_pass)
    monkeypatch.setattr(rd.torch.cuda, "empty_cache", lambda: None)
    assert rd.confirm_chunk(None, inputs, None, 12) == 6 and tried == [12, 9, 6]
    out = capsys.readouterr().out
    assert "a chunk of 12 sequences runs out of GPU memory: trying 9" in out and "peaks at 1.5 GB" in out
    monkeypatch.setattr(rd, "probe_pass", lambda *a: (_ for _ in ()).throw(torch.cuda.OutOfMemoryError("x")))
    with pytest.raises(SystemExit, match="one gauge's 3 minis do not fit"):
        rd.confirm_chunk(None, inputs, None, 5)
