"""Write a run's figures, tables, predictions, metrics, contributions and map to cfg.save_dir
(outputs/<basin_id>_<name>/models/<station_code>/)."""
import numpy as np
import pandas as pd


def save_outputs(cfg, data, target, predicted_cms, metrics, contributions, figures, contribution_map=None, tables=None):
    """`figures` maps a suffix to a matplotlib figure, e.g. {"hydrograph": fig, "scatter": fig};
    `tables` maps a suffix to a DataFrame, e.g. {"target_summary": df}, each written as CSV."""
    cfg.save_dir.mkdir(parents=True, exist_ok=True)
    stem = cfg.file_stem
    for suffix, fig in figures.items():
        fig.savefig(cfg.save_dir / f"{stem}_{suffix}.png", dpi=900, bbox_inches="tight")
    for suffix, table in (tables or {}).items():
        table.to_csv(cfg.save_dir / f"{stem}_{suffix}.csv", index=False)
    pd.DataFrame({"date": data.dates, "split": data.split_of_day, "in_warmup": ~target.after_warmup,
                  "observed_cms": np.where(data.raw_has_observation, data.raw_observed_cms, np.nan),
                  "predicted_cms": predicted_cms}).to_parquet(cfg.save_dir / f"{stem}.parquet", index=False)
    metrics.to_csv(cfg.save_dir / f"{stem}_metrics.csv", index=False)
    contributions.to_csv(cfg.save_dir / f"{stem}_contributions.csv", index=False)
    if contribution_map is not None:
        contribution_map.save(str(cfg.save_dir / f"{stem}_contributions.html"))
    print("wrote", cfg.save_dir / f"{stem}.*")
