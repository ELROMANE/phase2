# Phase 2: La Liga 2015/16 injury and squad-rotation simulation

`phase2.py` fits a simple injury-risk model to La Liga 2015/16 data, then replays the season
thousands of times to compare three squad-rotation policies.

## Running it

```
python phase2.py                                   # CPU, 10,000 replications (slow)
python phase2.py --reps 1                          # quick smoke test
.venv-directml\Scripts\python.exe phase2.py --device directml --reps 10000 --batch-size 10000
```

The first run downloads the Transfermarkt tables and StatsBomb lineups into `phase2_cache/`.
That folder is not committed; it rebuilds itself.

## Where the data comes from and how it links

| File | Source | Key columns |
|---|---|---|
| `laliga-2015-16-matches.json` | StatsBomb open data (local) | `match_id`, `match_date`, home/away team |
| `phase2_cache/lineup_<match_id>.json` | StatsBomb lineups (downloaded) | team, `player_id`, name |
| `phase2_cache/games.csv.gz` | transfermarkt-datasets | `game_id`, `date`, `home_club_id`, `away_club_id` |
| `phase2_cache/appearances.csv.gz` | transfermarkt-datasets | `game_id`, `player_id`, `player_club_id`, `minutes_played` |
| `phase2_cache/players.csv.gz` | transfermarkt-datasets | `player_id`, `name`, `position`, `date_of_birth` |
| `phase2_cache/clubs.csv.gz` | transfermarkt-datasets | `club_id`, `name` |
| `player_injuries.csv` | local | `player_id`, `season_name`, `from_date`, `end_date`, `days_missed`, `games_missed` |

```
matches.json --match_id--> lineup_*.json
     |
     | match dates must equal games.date (380 games) — clubs paired by identical calendar
     v
games --game_id--> appearances --player_id--> players
                        |        \--player_club_id--> clubs
                        \--player_id--> player_injuries   (same Transfermarkt id space)
```

StatsBomb and Transfermarkt use different player ids. `audit_matches()` matches them by name or by
"appeared on exactly the same dates", and writes the result to `identity_audit.csv`. That file is only
a consistency check. The model and simulation use Transfermarkt ids throughout.

## What it prints and writes

1. **Data check**: players, injury records, time-loss records, affected players and total injury days,
   plus `Differences from submitted snapshot`. All zeros means the data matches the write-up.
2. **Identity audit**: per club, how many StatsBomb players were matched to a Transfermarkt id.
   Also saved as **`identity_audit.csv`** (`club, statsbomb_id, transfermarkt_id`; blank = ambiguous).
3. **Calibration on 5 held-out clubs**: `observed, expected, Brier, interval`. These are the observed
   injury onsets, the number the model expected, the Brier score (lower is better), and a 95% range.
   It ends with `within interval` or `miscalibrated; illustrative`.
4. **One example season per club** (no rest policy).
5. **Main results**: for each of the 20 clubs and each policy (`no_rest`, `fixed`, `adaptive`), every
   metric is printed as `[mean, 2.5th percentile, 97.5th percentile]` over all replications:
   - `onsets`: simulated injuries in the season
   - `days_unavailable`: player-days lost to injury
   - `minutes_redistributed`: minutes backups played because a preferred starter was injured
   - `preferred_XI_unavailable_share`: share of matches where at least one preferred starter was out
   - `average_available`: average number of fit players per day
   - `unfilled_minutes`: minutes nobody fit was left to play
6. **`barcelona_atletico.csv`**: the same numbers for Barcelona and Atlético only
   (`club, policy, metric, mean, p025, p975`), for the report.

Policies: **fixed** rests anyone with 270+ minutes in the last 14 days. **adaptive** rests anyone whose
last 7 days exceed 1.5x their average week over the last 28.

## Why the GPU run takes ~45 minutes

The work itself is tiny: about 30 players × 512 seasons per step. What costs time is the
**number of separate GPU calls**. The simulation loops over days in Python, and every tensor
operation is its own DirectML dispatch, which carries a fixed overhead:

- 20 clubs × 3 policies × (10,000 / 512 = 20 batches) = **1,200 batch runs**
- each batch runs ~330 days, and each day issues ~40 small GPU ops, with another ~60 on match days
- that comes to **tens of millions of tiny kernel launches**, so the GPU spends most of its time waiting

Other costs every day: random numbers are made on the CPU and copied to the GPU, the 28-day window is
re-stacked from 28 tensors, and the preferred-XI mask is rebuilt on the CPU and uploaded.

Measured (both runs did 1,024 replications):

| `--batch-size` | batches | wall time |
|---|---|---|
| 512 | 2 | 219 s |
| 1024 | 1 | 109 s |

Doubling the batch size halved the time for the same amount of work, so the run is limited by
launch overhead (about 105 s per batch across all clubs and policies), not by compute.

**Easiest fix, no code change:** run all 10,000 replications in one batch with `--batch-size 10000`.
That makes 20 times fewer launches, and memory use stays small.
