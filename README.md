# Phase 2: La Liga 2015/16 injury model + rotation sim

Fits a logistic regression for daily injury risk on La Liga 2015/16, then replays the season
many times to compare three rotation policies.

## Running

```
python phase2.py                                   # CPU, 10,000 reps (slow)
python phase2.py --reps 1                          # quick test
.venv-directml\Scripts\python.exe phase2.py --device directml --reps 10000 --batch-size 10000
```

First run downloads the Transfermarkt tables and StatsBomb lineups into `phase2_cache/`.
That folder isn't in the repo, it gets re-downloaded if missing.

## Data

| File | Source | Key columns |
|---|---|---|
| `laliga-2015-16-matches.json` | StatsBomb open data (local) | `match_id`, `match_date`, home/away team |
| `phase2_cache/lineup_<match_id>.json` | StatsBomb lineups (downloaded) | team, `player_id`, name |
| `phase2_cache/games.csv.gz` | transfermarkt-datasets | `game_id`, `date`, `home_club_id`, `away_club_id` |
| `phase2_cache/appearances.csv.gz` | transfermarkt-datasets | `game_id`, `player_id`, `player_club_id`, `minutes_played` |
| `phase2_cache/players.csv.gz` | transfermarkt-datasets | `player_id`, `name`, `position`, `date_of_birth` |
| `phase2_cache/clubs.csv.gz` | transfermarkt-datasets | `club_id`, `name` |
| `player_injuries.csv` | local | `player_id`, `season_name`, `from_date`, `end_date`, `days_missed`, `games_missed` |

Joins:

```
matches.json --match_id--> lineup_*.json
     |
     | match dates have to equal games.date (380 games), clubs matched by fixture calendar
     v
games --game_id--> appearances --player_id--> players
                        |        \--player_club_id--> clubs
                        \--player_id--> player_injuries   (same Transfermarkt ids)
```

StatsBomb and Transfermarkt have different player ids. `audit_matches()` matches them by name or
by identical appearance dates and writes `identity_audit.csv`. That's only a sanity check, the
model itself uses Transfermarkt ids.

## Output

In order:

1. Data check - player count, injury records, time-loss records, players injured, total days
   missed, then `Differences from submitted snapshot` (all zeros = same data as the write-up).
2. Identity audit - matched players per club. Also saved to `identity_audit.csv`
   (`club, statsbomb_id, transfermarkt_id`, blank if ambiguous).
3. Calibration on the 5 held-out clubs - observed injuries, expected injuries, Brier score and a
   95% interval, then `within interval` or `miscalibrated; illustrative`.
4. One example season per club with no rest policy.
5. Main results for every club and policy (`no_rest`, `fixed`, `adaptive`). Each metric is
   `[mean, p2.5, p97.5]` across reps:
   - `onsets` - simulated injuries
   - `days_unavailable` - player-days lost to injury
   - `minutes_redistributed` - minutes backups played because a starter was injured
   - `preferred_XI_unavailable_share` - share of matches with at least one starter out
   - `average_available` - avg fit players per day
   - `unfilled_minutes` - minutes nobody was available for
6. `barcelona_atletico.csv` - same numbers for Barcelona and Atlético only
   (`club, policy, metric, mean, p025, p975`), used in the report.

Policies: `fixed` rests anyone with 270+ mins in the last 14 days. `adaptive` rests anyone whose
last 7 days are more than 1.5x their average week over the last 28.

## GPU speed

The DirectML run with the default batch size takes around 45 min. The actual compute is small
(~30 players x 512 seasons per step); the problem is the number of GPU calls. The day loop is
plain Python and every tensor op is a separate DirectML dispatch with fixed overhead:

- 20 clubs x 3 policies x 20 batches (10,000 / 512) = 1,200 batch runs
- each batch is ~330 days, ~40 small ops per day plus ~60 more on match days
- so tens of millions of tiny kernel launches

On top of that, each day the random numbers are generated on the CPU and copied over, the 28-day
window is re-stacked from 28 tensors, and the starters mask is rebuilt on the CPU and uploaded.

Timings for 1,024 reps:

| `--batch-size` | batches | wall time |
|---|---|---|
| 512 | 2 | 219 s |
| 1024 | 1 | 109 s |

Doubling the batch size halves the time, so it's launch overhead (~105 s per batch over all clubs
and policies) and not compute. Running with `--batch-size 10000` does everything in one batch,
20x fewer launches, and memory is still fine.
