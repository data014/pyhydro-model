"""Discretized and lumped LSTMs on a pyhydro basin folder (outputs/<basin_id>_<name>/).

The six experiments (local / regional, LSTM / EA-LSTM, lumped / discretized) take every setting from
configs/experiments.yaml: `python -m model.run --basin 04 --model all`.

One module per concern, in the order a run uses them:

    experiment_config -> configs/experiments.yaml, checked and merged into one run config per model
    settings  -> Config: every knob of one gauge's run, defaults from that file
    data      -> load_gauge_data: the (node, day) panel, statics, routing DAG, geometry; nodes = minis or the gauge
    outliers  -> treat_outliers: upper-flow threshold (drop or clip)
    target    -> build_target: the discharge record and the train / val / test masks
    features  -> make_tensors: forcing, StandardScaler, torch tensors
    model     -> build_model: the per-unit LSTM (365-day window ending on the target day -> Q) with its gauge-sum head
    schedule  -> the learning-rate strategies (fixed, plateau) and the best checkpoint
    training  -> fit / fit_fixed_epochs / predict on sliding 365-day windows
    metrics   -> NSE, NSE*, MAE, RMSE, PBIAS by split, season and flow regime
    spatial   -> per-unit contributions and nested-gauge scores
    lumped    -> the gauge as one node: its map and nested-gauge transfer scores
    plots     -> every figure and the folium map
    export    -> save_outputs
    local     -> the local runner: gauge selection, then every gauge trained on its own (LLSTM, DLSTM)
    regional  -> regional LLSTM: every selected gauge of a basin as one node of a shared model
    regional_dlstm -> regional DLSTM: the mini-catchments of every selected gauge, one shared model
    ealstm, ea-lstm-lumped, ea-lstm-discretized -> the Entity-Aware LSTM and its two runners
    run       -> any of the six models with one command
    compare_experiments -> the six side by side, and the baseline comparisons

Used from notebooks/discretized_lstm.ipynb and notebooks/lumped_lstm.ipynb, and `python -m model.local`.
"""
