# FIFA World Cup 2022 — line breaks (reference data)

Line-break figures for all 64 matches of the FIFA World Cup Qatar 2022™,
transcribed from FIFA's post-match summary reports. Used as the reference for
evaluating `turf.efi` unit line detection
([experiments/line_detection/evaluation.ipynb](../../experiments/line_detection/evaluation.ipynb)).

## Source and attribution

> FIFA (2022). *Post Match Summary Report*, FIFA World Cup Qatar 2022™, matches 1–64.
> Match Report Hub, FIFA Training Centre.
> <https://www.fifatrainingcentre.com/en/fwc2022/post-match-summaries/post-match-summary-reports.php>
> (accessed 2026-12-23). © FIFA. All rights reserved.

Metric definitions: FIFA, *Enhanced Football Intelligence — Line Breaks*,
<https://fifatrainingcentre.com/en/fwc2022/efi-metrics/efi-metric--line-breaks.php>.

These figures are reproduced for non-commercial research only, under FIFA's
[Terms of Service](https://inside.fifa.com/legal/terms-of-service) §6.4
(non-commercial display, attributed to FIFA, with a link to the source).
They are not covered by this repository's licence. This project is not
affiliated with or endorsed by FIFA.

## Files

One CSV per match, named by FIFA match number (`M01` … `M64`).

### `player/Mxx_player_line_breaks.csv`

From the per-team *Line Breaks* player table (report pages 10–11). There is one
row per player listed. Column names copy the PDF's two-level header, joined as
`<group> <column>`.

| Column | Meaning |
|---|---|
| `Match`, `Team` | FIFA match ID and team name as printed |
| `#`, `Player` | Shirt number and name as printed |
| `Line Breaks Attempted` / `Completed` | Player totals |
| `Line Break Completion %` | As printed. FIFA floors, e.g. 7/8 → 87 |
| `4 Units {Attacking, Attacking Midfield, Midfield, Defensive} Line` | Attempted line breaks per line, when the opponent is in a 4-unit shape |
| `3 Units {Attacking, Midfield, Defensive} Line` | Same, 3-unit shape |
| `2 Units {Midfield, Defensive} Line` | Same, 2-unit shape |
| `Direction {Through, Around, Over}` | Attempted line breaks by direction |
| `Distribution Type {Pass, Cross, Ball Progression}` | Attempted line breaks by action type |

### `team/Mxx_team_line_breaks.csv`

From the per-team *Line Breaks* summary page (report pages 8–9). One row per
team.

| Column | Meaning |
|---|---|
| `Attempted Line Breaks` | Team total |
| `Direction {d} Attempted` / `Complete` | By direction |
| `{n} Units {line} Attempted` / `Complete` | Diamonds on the pitch graphic. Lines use the player-table names; on the pitch, "Advanced Midfield" = `Attacking Midfield Line` |
| `{n} Units Attempted Line Breaks` | Unit total (box below the pitch) |
| `{n} Units Inside Shape` / `Outside Shape` | Split of the unit total |

## Extraction and validation

Extracted with pdfplumber/pdfminer by scripts kept beside the PDFs (gitignored,
`data/ref/fifa-line-breaks/`). The summary page's unit-total and
Inside/Outside digits have a broken font Unicode map. They are decoded from
glyph IDs (digit = CID − 414).

Every team passed all of these checks (0 flags):

- Player row: units, direction and distribution columns each sum to Attempted; completion % matches.
- Player table ↔ summary page: attempted per line, per direction, team total; completed total.
- Summary page: lines sum to the unit total; Inside + Outside = unit total;
  Complete ≤ Attempted; completed per line = completed per direction.

Five matches (M33, M51, M58, M61, M64; one per stage) plus M01 were also
checked by hand against the PDFs.
