"""Single-gauge discretized and lumped LSTM on a pyhydro basin folder (outputs/<basin_id>_<name>/).

One module per concern, in the order a run uses them:

    settings  -> Config: every knob in one place; hydrological-year splits; static features by category
    data      -> load_gauge_data: the (node, day) panel, statics, routing DAG, geometry; nodes = minis or the gauge
    outliers  -> treat_outliers: upper-flow threshold (drop or clip)
    target    -> build_target: the discharge record and the train / val / test masks
    features  -> make_tensors: forcing only (prcp, tmax, tmin), StandardScaler, torch tensors
    model     -> build_model: the per-unit LSTM (365-day window ending on the target day -> Q) with its gauge-sum head
    training  -> fit / fit_fixed_epochs / predict on sliding 365-day windows (lr 1e-3 -> 5e-4 -> 1e-4)
    metrics   -> NSE, MAE, RMSE, PBIAS by split, season and flow regime
    spatial   -> per-unit contributions and nested-gauge scores
    lumped    -> the gauge as one node: its map and nested-gauge transfer scores
    plots     -> every figure and the folium map
    export    -> save_outputs
    local     -> the local runner: gauge selection, then every gauge trained on its own (LLSTM, DLSTM)
    regional  -> stage-1 regional LLSTM: every selected gauge of a basin as one node of a shared model

Used from notebooks/discretized_lstm.ipynb and notebooks/lumped_lstm.ipynb, and `python -m model.local`.
"""
