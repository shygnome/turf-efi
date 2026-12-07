# Data Contract — turf.efi modules

Authoritative column-level spec for inputs and outputs of the three stable
`turf.efi` modules, and for the tracking DataFrame produced by `turf.io.pff`.

**Coordinate system** (centred, metres — PFF FC and SkillCorner both use it natively):
- `x`: nominal −52.5 → +52.5 along the pitch length; `y`: nominal −34 → +34
- Actual pitch dimensions vary by venue and tracked positions can fall slightly
  outside the nominal bounds (e.g. −56.4 → +57.5 observed in WC 2022 match 10507).
  Code must not clip or assume exact bounds.
- Attacking direction is **not encoded** in the coordinate values. It flips at
  half-time and must be passed explicitly (see `attacking_direction` below).

---

## Tracking DataFrame (shared convention)

One row per tracking frame, both teams in a single wide DataFrame. This is what
`turf.io.pff.load_match(...).tracking` returns, and what tests / experiments
must construct.

| Column | Dtype | Required | Description |
|--------|-------|----------|-------------|
| `period` | int64 | yes | Match period: 1, 2 (regulation); 3, 4 (extra time) |
| `time_s` | float64 | yes | Seconds elapsed within the period |
| `ball_x` | float64 | yes | Ball x-position; NaN when the ball is not visible |
| `ball_y` | float64 | yes | Ball y-position; NaN when the ball is not visible |
| `home_<jersey>_x` / `_y` | float64 | — | Home player position; NaN when not on pitch in that frame |
| `away_<jersey>_x` / `_y` | float64 | — | Away player position; NaN when not on pitch in that frame |

- All column names are lowercase with no spaces.
- Team labels are always `'home'` and `'away'`.
- `<jersey>` is the jersey number as a string (`'1'`, `'10'`, `'23'`); it is
  not sequential and not 0- or 1-based.
- Columns are sparse: a player column exists only if that player appeared in at
  least one frame of the match. Modules discover players by the
  `<team>_<jersey>_x` pattern, never by a fixed list.
- Rows are sorted by `period`, then `time_s`.

Legacy names (`Period`, `Time [s]`, `Home 1 x`, `{Team}_{n}_x`) are not
supported in new code.

### `attacking_direction`

`+1` if the team attacks toward positive x in that period, `−1` toward negative x.
Obtain it per team and period from `turf.io.pff` metadata —
`match.directions.for_team(team, period)` — or, without metadata, from
`turf.efi.line.infer_attacking_direction(full_period_df, team)` on full-period
data starting at kick-off (not on a short clip).

---

## turf.efi.line

### Input

```python
analyze_lines(
    df: pd.DataFrame,          # tracking DataFrame (or a clip of it)
    team: str,                 # 'home' | 'away' — the team whose lines to detect
    attacking_direction: int,  # of `team`, in this clip's period
    min_line_gap: float = 0.0,
    force_n_lines: int | None = None,
) -> pd.DataFrame
```

`df` must contain `<team>_<jersey>_x` columns. Other columns are carried through
unchanged.

### Output — tracking DataFrame (augmented copy)

Same rows and columns as the input (input is not modified), plus:

| Column | Dtype | Description |
|--------|-------|-------------|
| `<team>_<jersey>_line` | float64 | One per `team` player. `0` = GK; `1..K` = outfield line; NaN where the player has no position |
| `line_count` | int64 | Number of outfield lines detected in that frame (0 if no outfield players) |

**Line numbering is by ascending mean x, not by direction**: line `1` has the
lowest mean x, line `K` the highest. Whether line 1 is the deepest or the most
advanced depends on `attacking_direction`. `turf.efi.label` re-orders lines into
attacker-relative order (see below). `K` is between 1 and 4 by default
(`max_lines=4`), or exactly `force_n_lines` when given.

Post-processing helpers keep the same schema:
- `fix_player_assignments(lines_df, team)` — locks each outfield player to their
  majority line across the clip.
- `vote_line_count(lines_df)` — returns the modal non-zero `line_count`, for use
  as `force_n_lines` in a second pass.

---

## turf.efi.label

### Input — lines DataFrame + team string

Accepts the output of `turf.efi.line` directly. No filesystem handoff.

```python
label_event(lines_df: pd.DataFrame, defending_team: str) -> dict[str, Any]
```

- `lines_df`: the frames of one pass event (first row = pass start, last row =
  pass end), as returned by `analyze_lines` (typically after
  `fix_player_assignments`) for `defending_team`. Must contain
  `<defending_team>_<jersey>_x/_y/_line` columns plus `ball_x`, `ball_y`.
  Not modified.
- `defending_team`: `'home'` | `'away'`.
- Attack direction is inferred from the defending GK (`_line == 0`): the attack
  runs toward the side of the pitch where the GK's median x lies.
- Raises `ValueError` if `lines_df` is empty or contains no GK (`_line == 0`)
  for `defending_team`.

### Conceptual (attacker-relative) line order

Raw line numbers are re-ordered so that **L1 is the first line the attacking team
meets** (the defending team's most advanced line) and **Ln is the deepest**
outfield line, in front of the GK. The pitch is split into zones `L1-zone` (not
yet past L1), `L2-zone`, …, `Ln-zone`, and `danger-zone` (past every outfield
line).

### Output — event dict

| Key | Type | Description |
|-----|------|-------------|
| `is_line_breaking` | bool | True if the ball ends in a later zone than it started (first vs last frame) |
| `lines_broken_count` | int | Number of conceptual lines crossed; 0 if not line breaking |
| `lines_broken` | list[int] | Conceptual line numbers crossed, e.g. `[1, 2]`; `[]` if not line breaking |
| `direction_per_line` | list[str] | Per broken line, in `lines_broken` order: `"Through"` if the ball's y at the crossing frame is within that line's player y-extent, else `"Around"`; `[]` if not line breaking |
| `location_after_break` | str \| None | `"Inside"` if the ball's end position falls inside the convex hull of any adjacent pair of conceptual lines (last frame), else `"Outside"`; `None` if not line breaking or fewer than 2 lines |

---

## turf.efi.risk

### Input — event-level DataFrame

One row per line-breaking pass event. Derived features; callers are
responsible for computing them from raw event + annotation data.

| Column | Dtype | Required | Description |
|--------|-------|----------|-------------|
| `zone_thirds` | object (str) | yes | Pitch third of pass start: `"t_def"` / `"t_mid"` / `"t_att"` |
| `score_diff` | int64 | yes | Score differential at time of pass (positive = leading) |
| `actual_xt_gain` | float64 | yes | Normalised forward progression ∈ [0, 1]: Δx.clip(0) / 52.5 |
| `pressure` | bool | no | Whether the passer was under pressure (adds bin dimension) |

`game_state` is derived internally from `score_diff`:

| score_diff | game_state |
|-----------|------------|
| ≤ −2 | `"losing_2+"` |
| −1 | `"losing_1"` |
| 0 | `"level"` |
| +1 | `"winning_1"` |
| ≥ +2 | `"winning_2+"` |

### Output of `build_expected_xt`

```python
dict[tuple[str, str], float]
# key: (zone_thirds, game_state)
# value: mean actual_xt_gain across all passes in that bin
```

### Output of `add_residuals`

Same DataFrame as input, plus:

| Column | Dtype | Description |
|--------|-------|-------------|
| `xt_expected` | float64 | Lookup value for this row's bin; NaN if bin unseen in training data |
| `xt_residual` | float64 | `actual_xt_gain − xt_expected`; NaN if `xt_expected` is NaN |

---

## Loaders (`turf.io`)

Every loader must emit the tracking DataFrame convention above, in the centred
metre coordinate system, before any `turf.efi` function sees the data.

| Provider | Native x range | Native y range | Unit | Loader |
|----------|----------------|----------------|------|--------|
| PFF FC | −52.5 → +52.5 (nominal) | −34 → +34 (nominal) | metres (centred) | `turf.io.pff` (no remap needed) |
| SkillCorner | −52.5 → +52.5 | −34 → +34 | metres (centred) | — |
| StatsBomb | 0 → 120 | 0 → 80 | yards (corner origin) | — (needs remap) |
| Tracab / STATS | provider-specific | provider-specific | cm or mm | — (needs remap) |

Known issue: `turf.io.pff` event `start_time` / `end_time` are not yet on the
same clock as tracking `time_s` (#6).
