# Phase 1: pyhydro delineation – 50 km² minimum and shared outlets

**Implement in:** `D:\Others\chandan\PyHydro\pyhydro` (code in `src/pyhydro`). All paths below are relative to that folder. The plan stands on its own; no other notes are needed.

**Order of work:** change the settings and code → build the 5 trial basins and check them → build the other 14 → Phase 2: match, flag and list every gauge → review the list → rebuild only the basins where a gauge is moved or dropped.

**The old gauge QA is gone.** It dropped 63 gauges and moved 51 before delineation. Now every gauge is delineated at its reported position (plus `configs/gauge_overrides.csv`) and judged afterwards. The old code and decisions are in `data_ingestion/archive/gauge_qa_2026-12/`.

## Context
Two things in the delineation need to change.

**A. Gauges that are close together must be able to share one outlet (most important).**
- Today, when two gauges snap to the same cell, the second is rejected (`snapping.resolve_duplicates`). This lost 3 gauges: Tapi at Dedtalai, Burhanpur, and Kalna (Flow).
- Gauges a few cells apart each force their own mini, so some minis are almost 0 km². 14 pairs in today's outputs are within 1.5 km and have areas within 1 % (for example Garudeshwar, Mandla, Yerli and Teska, each listed twice).

**B. Mini-catchments should be at least 50 km².** Today the setup is inconsistent: 15 in the code default, 300 in `configs/pyhydro.yaml`, and 15 in every existing result. The setting `partition.min_unit_area_km2` also does three jobs:

| Job | Where | Effect of 15 → 50 |
|---|---|---|
| Merge small minis into the next one downstream | `units/pfafstetter.py`, `units/reach.py` | Wanted |
| Decide which final outlets (sea or basin edge) get a mini | `run.py:227`, `terminal_parents` | Outlets draining 15–50 km² lose their mini |
| Clean up loose fragments between sub-basins (Godavari, Ganga) | `parts.py:232`, `parts.py:685` | Not wanted: moves sub-basin borders |

**Outcome:** no gauge is lost because of a neighbour, one clear 50 km² minimum, and a log that explains every smaller mini.

## Decisions
1. **When gauges share an outlet:**
   - always, if they snap to the same cell;
   - also if they are on the same stream, within **1.5 km**, and their upstream areas differ by at most **1 %**. 1.5 km is the present snapping radius; both limits are project choices.
   - The shared outlet is the most downstream of their cells. Each gauge keeps its own row, flow record and attributes.
2. **50 km² for minis.** A gauge is always an outlet, so some minis between two gauges stay smaller. **Exception:** a gauge whose *whole* catchment is < 50 km² (32 gauges) is `unconfirmed_small`: it keeps its row and flow, but gets no mini until its river and position are confirmed by hand. 10 of the 32 were islands inside another mini, and several sit on a side stream by mistake. See `docs/gauge_selection/reliability.md`.
3. **The same 50 km² for final outlets.** Small coastal rivers cannot be merged into a neighbour, so they get no mini. No gauge is affected. The cost is in the table under "Checks". To keep them, set `min_outlet_area_km2: 15` (one line).
4. **Do not change the snapping settings.** They place 359 of 387 test gauges correctly; 24 other combinations gave 344–364.
5. **The model effect of 50 km² is negligible.** Krishna, trained mini-based LSTM, 30 gauges, 3 seeds: merging the minis from 15 to 50 km² changes the median test NSE from 0.570 to 0.569. The change is smaller than the spread between seeds at all 30 gauges. This is one basin, without retraining.
6. **Do not burn rivers into the DEM.** `conditioning.condition(burn=...)` stays unused. Tested on 206 gauges in 6 basins: 4 fixed, 3 broken (Japla fell from 65,653 to 242 km²).

## Steps

### 1. Settings
`src/pyhydro/config.py`
- `PartitionConfig.min_unit_area_km2`: default `15.0` → `50.0`
- `PartitionConfig`: add `min_outlet_area_km2: float | None = None` (None = same as `min_unit_area_km2`)
- `PartsConfig`: add `min_fragment_km2: float = 15.0` (keeps today's sub-basin borders)
- `SnappingConfig`: add `share_outlet_m: float = 1500.0` and `share_outlet_area_frac: float = 0.01` (distance 0 = share only on the same cell)
- `RunConfig`: add a property `partition_min_outlet_km2` for the `None` case, next to `partition_min_stream_km2` (line 159). Test for `None` explicitly, so that 0 stays valid.

`configs/pyhydro.yaml`: `min_unit_area_km2: 50.0`, the two sharing settings, `output.dir: outputs_min50`.
`.gitignore`: add `outputs_min*/`.
Do not touch `outputs/`: trained models and the selected-gauge set depend on it.

### 2. Shared outlets
- **`snapping.py`**: `snap_gauges` no longer rejects a second gauge on the same cell. Remove `resolve_duplicates` here. (The function of the same name in `units/__init__.py` handles pour points and stays.)
- **`gauges.py`**: new function `share_outlets(snap, flw, transform, cfg, gate)`, called in `run.py` right after `snap_stations`.
  - Go through the snapped gauges from the largest upstream area down.
  - A gauge joins an earlier one if the rule above holds. "Same stream" means that following the flow direction (`flw.idxs_ds`) from the upstream gauge reaches the other one.
  - Always compare with the group's outlet, so that groups cannot grow along a river.
  - Members take the outlet's cell, coordinates and upstream area. `snap_dist_m` is recalculated from the reported point.
  - Add the column `shared_outlet_with` (other codes joined with `;`).
  - Log each group. Warn if the river names differ, because one gauge may be on the wrong river. Example: Hamirpur and Shahjina both get about 241,500 km², but GHI gives 43,998 for Shahjina on the Betwa.
- **`run.py`**: these places assume one gauge per outlet:
  - `gp` (line 232): one parent per **unique** outlet cell;
  - `gauge_of_unit` (line 265): a list of codes per mini;
  - `gauge_station_code` (line 388): codes joined with `;`. `units/__init__.py` (line 95) also writes one code per mini and needs the same change;
  - `upstream_gauges` (line 419): leave out gauges that share the outlet; they are in `shared_outlet_with`.
- **`parts.py`**: the same change for `B.gauge_of` in `cross_gauges` (line 608 and the `up_g` line), and keep the new columns when the parts are merged.

### 3. Two areas per gauge
Add `local_area_km2` to `gauges/gauges.csv`: the area below the next upstream gauges. The existing `area_km2` is the full upstream area.
- Calculate it from `area_km2` and `upstream_gauges` in one helper in `gauges.py`, used by `run.py` and by the merge step in `parts.py`. Count gauges sharing an outlet once.
- Phase 2 needs both numbers to tell which one a report means.

### 4. Use the new area settings
- `run.py:227`: pass `cfg.partition_min_outlet_km2` to `terminal_parents(...)`.
- `parts.py:232` (`tile`) and `parts.py:685` (`load_parts`): pass `cfg.parts.min_fragment_km2`.
- The merge code stays as it is.

### 5. Two new log checks (warnings only)
- **`mini_min_area`** (`run.py`): count minis below the minimum that are gauge outlets or final outlets (`down_id <= 0`; in Godavari and Ganga this includes exits to the next sub-basin). Warn if a small mini is neither.
- **`gauge_near_confluence`** (`gauges.py`, `snap_stations`): warn when `mainstem_uparea_km2 / dem_uparea_km2 > 1.2` (project choice). Both values are already in the snap report. Example: Tonk snaps to a 29,000 km² branch 400 m away, while the joined river (about 43,000 km²) is 1.4 km away.

### 6. Documentation
- `docs/delineation.md`: sharing rule (section 3 step 3), final outlets and merging (step 4), fragments (section 7 step 1), and short notes on why burning is off and that the DEM is cut at the CWC boundary.
- `docs/attributes.md`, `docs/variables.md`: `gauge_station_code` can hold several codes; new columns `shared_outlet_with` and `local_area_km2`.
- `usage.md` section 5: the new settings.

## Checks

**Unit tests** (reuse `make_config`, `build_ingestion` and `synthetic_basin` from `tests/conftest.py`)

| Test | File |
|---|---|
| Two gauges on one cell: both `ok`, one mini, both codes on it, both flow records written. Replaces `test_duplicate_cell_keeps_the_closer_gauge` | `test_snapping.py`, `test_run.py` |
| Close gauges on the same stream share an outlet | `test_run.py` |
| Close gauges on two different streams do not | `test_run.py` |
| Shared outlet for a gauge whose catchment spans two sub-basins | `test_parts.py` |
| `local_area_km2` = full area minus the next upstream gauges | `test_run.py` |
| Outlet below `min_outlet_area_km2` gets no mini; `None` follows `min_unit_area_km2` | `test_run.py` |
| Small gauge mini is kept and counted | `test_run.py` |
| Changing the mini minimum does not move sub-basin borders | `test_parts.py` |
| Confluence warning fires only beside a larger river | `test_snapping.py` or `test_run.py` |

Then run the full test suite, split into parallel groups.

**Trial builds** into `outputs_min50`, one at a time because of memory (`pyhydro check`, then `pyhydro run configs/pyhydro.yaml --basin <id>`): 06 (small), 13 Tapi (most shared gauges), 15 (coastal), 04 Krishna, 03 Godavari (built in parts).

**Then the other 14 basins** into the same folder, once the trial basins pass. The last builds of all 19 took about 4.4 hours in total.

**Compare with `outputs/`** using `gauges/gauges.csv`, `checks.csv` and `basin.gpkg`:
- No gauge has the status `duplicate_outlet_cell`. In Tapi, `01 02 17 001` and `015-TDSURAT` are now `ok`.
- Gauges present in both have the same `area_km2`: within 0.1 %, or within 1 % if they now share an outlet. Leave out the 50 gauges that the old QA had moved in `outputs/` (`override_note` starts with `gauge_qa:`); they are back at their reported position.
- Gauges that the old QA dropped appear again. That is expected. Krishna keeps 002-LKDHYD and 035-LKDHYD, which are already in its old output; Phase 2 has to flag them (6 days of record, and impossible flows).
- Every mini < 50 km² is a gauge outlet or a final outlet. Any mini still < 1 km² is explained.
- `checks.csv` has no FAIL. A `unit_coverage_of_polygon` WARN (below 98 %) is acceptable in coastal basins.
- Mini counts and lost area are close to this table:

| Basin | Minis now (15) | Expected at 50 | Area without a mini, extra |
|---|---|---|---|
| 06 Subernarekha | 105 | ~83 | 0.5 % |
| 13 Tapi | 271 | ~213, a few fewer with sharing | 0.2 % |
| 15 West coast, Tadri–Kanyakumari | 642 | ~351 | 1.2 % |
| 04 Krishna | 614 | ~510 | 0.0 % |
| 03 Godavari | 1,165 | ~949 | 0.1 % |
| All 19 basins | 9,079 | ~6,440 | highest: basin 20 3.1 %, 2C 2.1 %, 14 2.0 % |

The expected counts are estimates from applying the merge rule to the existing minis. A difference of up to about 15 % is normal. The gauges that come back can add a few minis.

## Limits of Phase 1
- **Phase 2 changes some basins again.** Moving or dropping a gauge changes the minis, so rebuild those basins after the review. The others stay as built.
- No model training. When it comes, keep gauges that share an outlet in the same train/test group, because their inputs are identical.
- Ganga has one inland sub-basin exit of 35 km² that loses its mini. The effect is negligible, but look for it when Ganga is rebuilt.
- Work on a branch, and commit only when asked.

---

# Phase 2 in short: match and flag the gauges

**Goal:** one list of all gauges, for all of India including Ganga and Indus. It is made from the finished delineation in `outputs_min50`.
**Built by:** `python -m pyhydro.reliability configs/pyhydro.yaml` → `configs/gauge_reliability.csv`, with class A (reliable), B (check by hand) or C (unreliable). Rules: `docs/gauge_selection/reliability.md`.
**Columns:** gauge, class, flags, reason, cited source, `area_km2`, `local_area_km2`, reported areas (GHI, CWC), rivers, and full years of record.
**Nothing is dropped or moved automatically.** The user reviews the list first.
**Reference data:** `data_ingestion/gauge_qa/reference/` (CWC book, hand-checked gauges).
**Source order:** hand-checked areas from official reports, then GHI (CAMELS-IND takes its stations from GHI), then the CWC book.
**Flags:** LOCATION, RIVER, SUBBASIN, AREA (10 % check, 20 % wrong), NO_AREA, REFERENCE, BORDER, WATER, SMALL, ENCLOSED, DUPLICATE (the same record twice; close gauges with different records share an outlet instead).

### Rule 1: is it really the same station?
A report is used only if **station name, river name and sub-basin name** all agree with ours.

| Agreement | Result |
|---|---|
| All three | Use the report |
| One is missing or differs | CHECK: look at it by hand before using it |
| Two or more differ | Do not use it |

- The old QA accepted a site on distance alone (≤ 1 km), or on name within 5 km. It did not check river and sub-basin.
- In a first test, 426 of our 692 gauges in the streamflow data matched a site in the CWC book. The river name is confirmed for only 320, partly because our copy of the book is missing many river names. That copy has to be fixed first.
- The sub-basin can be read from the site code: `CW1WAR000062` → `WAR` = Wardha (the book lists these codes).

### Rule 2: what does the reported area mean?
The CWC book defines it as the area "from the origin of the river up to the site", so it should be the **full upstream area**. The values do not always follow that, so each one is compared with:

| Reported area matches | Meaning | Action |
|---|---|---|
| Our full upstream area | Correct use | Use it |
| Our `local_area_km2` | Only the part below the next gauges upstream | Label it, compare with the local area |
| The whole river or sub-basin | Not for this station. Sullurpet: 5,927 km² is the whole Kalingi river | Do not use it |
| Another station on the same river | Probably copied. Honnali and Airani both have 7,075 km² | CHECK by hand |
| None of these | Wrong place, wrong river or wrong report | Search official sources |

First test, 397 gauges with a book area: 293 agree with the full area within 10 %, and 56 are more than 20 % off. Of those 56, 4 fit the local area instead (Hiran at Singaldeep, Kothapalle, Hommaragalli, Gandhav).

### Other work
Propose corrections for the 22 gauges already researched, re-checking each against rules 1 and 2; add official CWC sites for Indus and Brahmaputra; use DEM from beyond the border for catchments that leave the basin.

### How the two phases fit together

| Phase 1 gives | Phase 2 uses it for |
|---|---|
| A delineated catchment for every gauge | Matching and area comparison read `outputs_min50`; nothing is delineated twice |
| Shared outlets, and warnings where river names differ | DUPLICATE and RIVER flags |
| `area_km2` and `local_area_km2` | Rule 2 |
| `gauge_near_confluence` warnings | Gauges to move, such as Tonk |
| DEM cut at the CWC boundary (known limit) | BORDER flag. Mathura and Etawah each lose about 6,800 km² |

**After Phase 2:** the user reviews the list. Write the accepted moves and drops where pyhydro can read them (`configs/gauge_overrides.csv` holds moves only, so drops need a small addition), rebuild the affected basins, then decide on model retraining. Compare old and new models only on gauges that are in both.
