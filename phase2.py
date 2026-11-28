# Modules: argparse, json, pathlib, urllib.request, collections, unicodedata (standard library);
# numpy, pandas, scikit-learn. Python 3.10+. Run: python phase2.py
# Place both original inputs beside this file. First run downloads public tables.
# Bundle phase2_cache for subsequent offline runs. --reps 1 runs a short replay.
# DirectML: install requirements-directml.txt in a venv and add --device directml.
#
# What this script does, in plain words:
#   1. Pulls together La Liga 2015/16 from three places (fixtures, minutes played,
#      injuries) and checks they actually describe the same season.
#   2. Builds a day-by-day picture of every squad: who played how many minutes,
#      who was injured, who was even at the club that day.
#   3. Fits a simple logistic regression: "given recent workload, age and position,
#      how likely is this player to get injured today?"
#   4. Replays the season thousands of times with that model and compares three
#      rotation policies (no rest, fixed rest rule, adaptive rest rule).
#
# How the data files link together (the "joins"):
#
#   laliga-2015-16-matches.json  (StatsBomb, local)
#       match_id, match_date, home/away team names
#         |  match_id  ->  phase2_cache/lineup_<match_id>.json  (StatsBomb lineups, downloaded)
#         |  match_date + home/away  <->  games.date + home/away_club_id
#         v                              (clubs are paired by having an identical calendar)
#   games.csv.gz          game_id, season, competition_id, date, home_club_id, away_club_id
#         |  game_id
#         v
#   appearances.csv.gz    game_id, player_id, player_club_id, minutes_played
#         |  player_id (Transfermarkt id)          |  player_club_id = clubs.club_id
#         v                                        v
#   players.csv.gz        name, position, DOB      clubs.csv.gz   club display name
#         |  player_id (same Transfermarkt id space)
#         v
#   player_injuries.csv   (local) season_name, from_date, end_date, days_missed, games_missed
#
#   StatsBomb player ids and Transfermarkt player ids are different systems, so
#   audit_matches() lines them up by name or by "played on exactly the same dates"
#   and writes the result to identity_audit.csv. That file is a sanity check only;
#   the model itself runs entirely on Transfermarkt ids.
import argparse
from collections import defaultdict
import importlib
import unicodedata
import json
from pathlib import Path
from urllib.request import urlretrieve
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent
CACHE = ROOT / "phase2_cache"
BASE = "https://pub-e682421888d945d684bcae8890b0ec20.r2.dev/data/"
# games (schedule), appearances (minutes), players (identity/demographics), and
# clubs (display names) come from dcaribou/transfermarkt-datasets, derived from
# Transfermarkt: https://github.com/dcaribou/transfermarkt-datasets
# Player IDs from those four tables share the injury CSV's Transfermarkt namespace.
# StatsBomb lineups independently identify participants; match via unique names
# or unique identical appearance-date sets within a club. Ambiguities stay open.
LINEUPS = "https://raw.githubusercontent.com/hudl/open-data/master/data/lineups/"


def normalized(value):
    # Squash a name down to plain lowercase letters so "Atlético de Madrid" and
    # "Atletico de Madrid" (or "Neymar" vs "Neymar Jr.") compare equal-ish.
    return "".join(c for c in unicodedata.normalize("NFKD",str(value or "")).lower() if c.isalpha())


def audit_matches(fixtures, league, played, players, clubs):
    # Cross-check: can every StatsBomb player be pinned to one Transfermarkt player?
    # Nothing downstream depends on this; it just proves the two sources agree.

    # Collect, per StatsBomb club: its (date, home/away) calendar. Per StatsBomb player:
    # the dates they appeared and every spelling of their name.
    calendars = defaultdict(set)
    sb_dates = defaultdict(set)
    names = defaultdict(set)
    for match in fixtures:
        date = match["match_date"]
        for side in ("home","away"):
            club = match[side+"_team"][side+"_team_name"]
            calendars[club].add((date,side))
        # Lineups are downloaded once per match and cached. Writing to .part first
        # means a half-finished download never looks like a real file.
        path = CACHE / ("lineup_"+str(match["match_id"])+".json")
        if not path.exists():
            partial = path.with_suffix(".part")
            urlretrieve(LINEUPS+str(match["match_id"])+".json", partial)
            partial.replace(path)
        for team in json.loads(path.read_text(encoding="utf-8-sig")):
            for p in team["lineup"]:
                if p["positions"]:  # only players who actually got on the pitch
                    key = (team["team_name"], p["player_id"])
                    sb_dates[key].add(date)
                    names[key].update(filter(None,map(normalized,[p["player_name"],p.get("player_nickname")])))
    apps = played.merge(league[["game_id","date"]],on="game_id")
    audit = []
    for cid, group in apps.groupby("player_club_id"):
        # Club names differ between sources, so pair clubs by schedule instead:
        # exactly one StatsBomb club should have the same home/away dates.
        schedule = {(d,side) for side in ("home","away")
                    for d in league.loc[league[side+"_club_id"]==cid,"date"]}
        candidates = [club for club,dates in calendars.items() if dates==schedule]
        if len(candidates)!=1:
            raise ValueError(f"Cannot align calendar for {clubs[cid]}")
        dates = group.groupby("player_id").date.agg(set).to_dict()
        proposals = {}
        for key, appeared in sb_dates.items():
            if key[0]!=candidates[0]: continue
            # Two independent clues: the name matches, or the player appeared on
            # exactly the same set of dates (needs at least 2 games to mean anything).
            by_name = {i for i in dates if i in players.index and normalized(players.at[i,"name"]) in names[key]}
            by_dates = {i for i in dates if dates[i]==appeared and len(appeared)>=2}
            # If both clues exist use where they agree; otherwise take whichever we have.
            pool = by_name & by_dates if by_name and by_dates else by_name or by_dates
            proposals[key] = next(iter(pool)) if len(pool)==1 else None
        # If two StatsBomb players claim the same Transfermarkt id, trust neither.
        for key, pid in proposals.items():
            if pid is not None and list(proposals.values()).count(pid)>1: pid=None
            audit.append((key[0],key[1],pid))
        matched=sum(pd.notna(row[2]) for row in audit if row[0]==candidates[0])
        print("StatsBomb to Transfermarkt",candidates[0],matched,"/",len(proposals),
              f"({matched/max(1,len(proposals)):.1%})")
    pd.DataFrame(audit,columns=["club","statsbomb_id","transfermarkt_id"]).to_csv(ROOT/"identity_audit.csv",index=False)


def table(name, cols):
    # Load one Transfermarkt table, downloading it into phase2_cache the first time.
    CACHE.mkdir(exist_ok=True)
    path = CACHE / (name + ".csv.gz")
    if not path.exists():
        tmp = path.with_suffix(".part")
        urlretrieve(BASE + path.name, tmp)
        tmp.replace(path)
    return pd.read_csv(path, usecols=cols.split(), low_memory=False)


def prepare():
    # Load everything and turn each of the 20 clubs into a set of day-by-player grids.

    # --- Step 1: fixtures. StatsBomb and Transfermarkt must agree on the season. ---
    fixtures = json.loads((ROOT / "laliga-2015-16-matches.json").read_text(encoding="utf-8-sig"))
    games = table("games", "game_id season competition_id date home_club_id away_club_id")
    league = games.query("season == 2015 and competition_id == 'ES1'").copy()  # ES1 = La Liga
    if sorted(league.date) != sorted(m["match_date"] for m in fixtures) or len(league)!=380:
        raise ValueError("League fixture dates/count disagree across sources")

    # --- Step 2: minutes. games.game_id -> appearances.game_id ---
    apps = table("appearances", "game_id player_id player_club_id minutes_played")
    played = apps[apps.game_id.isin(league.game_id)]
    if set(played.game_id)!=set(league.game_id):
        raise ValueError("Missing league appearance records")

    # --- Step 3: injuries. appearances.player_id -> player_injuries.player_id ---
    # "Time-loss" injuries are the ones that cost at least one game.
    injuries = pd.read_csv(ROOT / "player_injuries.csv")
    cohort = injuries[(injuries.season_name=="15/16") & injuries.player_id.isin(played.player_id.unique())]
    loss = cohort[cohort.games_missed>=1].copy()
    print("Players, records, time-loss records, affected players, episode-days:",
          played.player_id.nunique(),len(cohort),len(loss),loss.player_id.nunique(),loss.days_missed.sum())
    for col in ["from_date","end_date"]:
        loss[col]=pd.to_datetime(loss[col])
    # Compare against the numbers in the submitted write-up; all zeros = same data.
    observed=(played.player_id.nunique(),len(cohort),len(loss),loss.player_id.nunique(),loss.days_missed.sum())
    print("Differences from submitted snapshot:",np.asarray(observed)-[560,474,436,278,22627])

    # --- Step 4: player details and club names, then the identity cross-check. ---
    players = table("players", "player_id name position date_of_birth").set_index("player_id")
    clubs = table("clubs", "club_id name").set_index("club_id").name
    audit_matches(fixtures,league,played,players,clubs)

    # Every game these players played anywhere (cup, Europe, other leagues, last season).
    # We need this for workload that isn't La Liga and for last season's minutes.
    allapps=apps[apps.player_id.isin(played.player_id)].merge(games,on="game_id")
    allapps["date"]=pd.to_datetime(allapps.date)
    first,last=pd.Timestamp(league.date.min()),pd.Timestamp(league.date.max())
    # Start the calendar 28 days early so day one of the season already has a
    # full four-week workload history behind it.
    days=pd.date_range(first-pd.Timedelta(days=28),last)
    histories=[]
    for cid,rows in played.groupby("player_club_id"):
        # Order the squad by last season's minutes (most-used first). The replay
        # treats the first players in each position as the "preferred XI".
        ids=np.sort(rows.player_id.unique())
        subset=allapps[allapps.player_id.isin(ids)]
        prior=subset[subset.season==2014].groupby("player_id").minutes_played.sum().reindex(ids,fill_value=0)
        order=np.lexsort((ids,-prior.to_numpy()))
        ids=ids[order]
        def minutes(frame):
            # Turn a list of appearances into a (days x players) grid of minutes.
            return frame.pivot_table(index="date",columns="player_id",values="minutes_played",aggfunc="sum").reindex(index=days,columns=ids).fillna(0).to_numpy()
        league_dates=set(pd.to_datetime(league.loc[(league.home_club_id==cid)|(league.away_club_id==cid),"date"]))
        matches=np.array([d in league_dates for d in days])  # True on this club's league match days
        actual=minutes(subset)                                     # all real minutes
        external=minutes(subset[~subset.game_id.isin(league.game_id)])  # non-league minutes only
        # Longest league outing per player, capped at 90: the most the replay will give them.
        cap=rows.groupby("player_id").minutes_played.max().reindex(ids).clip(upper=90).to_numpy()
        pos = players.position.reindex(ids).to_numpy()
        dob = pd.to_datetime(players.date_of_birth.reindex(ids))
        age = ((first - dob).dt.days / 365.25).to_numpy()
        # Fill in the odd missing birthday / position rather than dropping the player.
        missing_age = ~np.isfinite(age)
        if missing_age.any():
            med = np.nanmedian(age)
            print(f"Warning: club {cid}: {missing_age.sum()} player(s) missing date of birth; filling age with median {med:.1f}.")
            age = np.where(missing_age, med, age)
        bad_pos = ~np.isin(pos, ["Goalkeeper", "Defender", "Midfield", "Attack"])
        if bad_pos.any():
            print(f"Warning: club {cid}: players {ids[bad_pos]} have unknown position {pos[bad_pos]}; treating as Midfield.")
            pos = np.where(bad_pos, "Midfield", pos)
        # Approximate transfer boundaries by midpoint between appearances at different clubs.
        # e.g. last game for old club on 1 Jan, first for us on 21 Jan -> joined ~11 Jan.
        active=np.ones(actual.shape,bool)
        for j,p in enumerate(ids):
            visits=subset[(subset.player_id==p)&(subset.season==2015)].sort_values("date")
            own=visits.loc[visits.player_club_id==cid,"date"]
            others=visits.loc[visits.player_club_id!=cid,"date"]
            before=others[others<own.min()]
            after=others[others>own.max()]
            if len(before): active[:,j]&=days>before.max()+(own.min()-before.max())/2
            if len(after): active[:,j]&=days<=own.max()+(after.min()-own.max())/2
        # Mark the injury on a day grid: "onset" = the day it happened,
        # "absent" = every day the player was out.
        onset=np.zeros_like(active)
        absent=np.zeros_like(active)
        episodes=loss[loss.player_id.isin(ids)]
        for e in episodes.itertuples():
            j=int(np.where(ids==e.player_id)[0][0])
            onset[:,j]|=days==e.from_date
            # No end date recorded? Estimate it from days_missed.
            end=e.end_date if pd.notna(e.end_date) else e.from_date+pd.Timedelta(days=e.days_missed-1)
            absent[:,j]|=(days>=e.from_date)&(days<=end)
        # How many league matches the club played in the previous 7 days.
        congestion=np.array([sum(matches[max(0,t-7):t]) for t in range(len(days))])
        histories.append(dict(name=clubs[cid],ids=ids,actual=actual,external=external,cap=cap,pos=pos,
                              age=age,active=active,onset=onset,absent=absent,matches=matches,congestion=congestion))
    return histories,loss


def features(h,t,minutes,gap):
    # The 9 model inputs for every player on day t, one row per player:
    #   minutes in the last 7 / 14 / 28 days, days since last played, age,
    #   is-defender / is-midfielder / is-attacker (goalkeeper is the baseline),
    #   and how congested the fixture list has been.
    p=h["pos"]
    return np.column_stack([minutes[t-k:t].sum(axis=0) for k in (7,14,28)]+
        [gap,h["age"],p=="Defender",p=="Midfield",p=="Attack",np.full(len(p),h["congestion"][t])])


def design(h):
    # Build training rows for one club: one row per (day, player) the player could
    # have got injured, labelled 1 if an injury started that day.
    m=h["actual"]
    gap=np.full(m.shape[1],29)  # "hasn't played for 29+ days" until we see otherwise
    xs,ys=[],[]
    for t in range(len(m)):
        if t>=28:
            # Skip players who weren't at the club, or were already injured
            # (except on the day the injury began, which is the positive case).
            eligible=h["active"][t] & (~h["absent"][t]|h["onset"][t])
            xs.append(features(h,t,m,gap)[eligible])
            ys.append(h["onset"][t,eligible])
        gap=np.where(m[t]>0,1,gap+1)
    return np.vstack(xs),np.concatenate(ys)


def replay(h,predict,durations,policy,rng):
    # One simulated season for one club (CPU version, one replication at a time).
    # We keep the real first 28 days, then wipe the rest and make it up day by day:
    # roll for injuries, pick who plays, record what happened.
    m=h["actual"].copy()
    m[28:]=0
    gap=np.full(m.shape[1],29)
    for row in m[:28]: gap=np.where(row>0,1,gap+1)
    remaining=np.zeros_like(gap)  # days left on each player's current injury
    events=burden=available=shifted=missing=unfilled=0
    # A simple 4-3-3: 1 keeper, 4 defenders, 3 midfielders, 3 attackers.
    groups=[(np.where(h["pos"]==p)[0],n) for p,n in
            [("Goalkeeper",1),("Defender",4),("Midfield",3),("Attack",3)]]
    for t in range(28,len(m)):
        active=h["active"][t]
        x=features(h,t,m,gap)
        # Roll the dice: each healthy player gets injured with the model's probability,
        # and is out for a duration drawn from real injuries.
        new=active&(remaining==0)&(rng.random(len(gap))<predict(x))
        remaining[new]=rng.choice(durations,new.sum())
        fit=active&(remaining==0)
        events+=new.sum()
        burden+=(active&~fit).sum()
        available+=fit.sum()
        # Fit players keep their real cup/European minutes; injured ones play nothing.
        m[t]=np.where(fit,h["external"][t],0)
        if h["matches"][t]:
            # The rest rules. x[:,1] is 14-day minutes, x[:,0] 7-day, x[:,2] 28-day.
            #   fixed:    sit anyone with 270+ minutes in the last 14 days
            #   adaptive: sit anyone whose last week is 1.5x their usual weekly load
            rest=np.zeros_like(fit)
            if policy=="fixed": rest=x[:,1]>=270
            if policy=="adaptive": rest=(x[:,2]>0)&(x[:,0]>1.5*x[:,2]/4)
            unavailable=False
            for group,slots in groups:
                # The "preferred" starters are the top names in squad order.
                preferred=group[active[group]][:slots]
                unavailable|=bool(np.any(~fit[preferred]))
                need=90*slots
                injury_minutes=int((~fit[preferred]).sum())*90
                # Hand out minutes down the depth chart until the position is covered.
                # Rested players are only a last resort: a rest rule can't leave a slot empty.
                order=np.concatenate([group[fit[group]&~rest[group]],group[fit[group]&rest[group]]])
                for player in order:
                    amount=min(need,h["cap"][player])
                    m[t,player]+=amount
                    need-=amount
                    # Minutes a backup played because a starter was injured.
                    if player not in preferred:
                        attributed=min(injury_minutes,amount)
                        shifted+=attributed
                        injury_minutes-=attributed
                    if need==0: break
                unfilled+=need  # nobody left to play these minutes
            missing+=unavailable
        gap=np.where(m[t]>0,1,gap+1)
        remaining=np.maximum(remaining-1,0)
    return [events,burden,shifted,missing/h["matches"][28:].sum(),available/(len(m)-28),unfilled]


def replay_directml(h,coef,intercept,durations,policy,seed,reps,batch_size):
    # Same simulation as replay(), but runs `batch_size` seasons side by side on the GPU.
    # Each tensor gets an extra first dimension = which replication it belongs to.
    try:
        import torch
        torch_directml=importlib.import_module("torch_directml")
    except ImportError as exc:
        raise RuntimeError(
            "DirectML was requested but is unavailable; install requirements-directml.txt"
        ) from exc
    if torch_directml.device_count()<1:
        raise RuntimeError("DirectML was requested but no compatible GPU was found")
    if len(durations)==0:
        raise ValueError("No positive training injury durations are available")

    # Copy the club's data onto the GPU once.
    device=torch_directml.device()
    players=len(h["ids"])
    days=len(h["actual"])
    actual=torch.tensor(h["actual"],dtype=torch.float32,device=device)
    external=torch.tensor(h["external"],dtype=torch.float32,device=device)
    cap=torch.tensor(h["cap"],dtype=torch.float32,device=device)
    age=torch.tensor(h["age"],dtype=torch.float32,device=device)
    defender=torch.tensor(h["pos"]=="Defender",dtype=torch.float32,device=device)
    midfield=torch.tensor(h["pos"]=="Midfield",dtype=torch.float32,device=device)
    attack=torch.tensor(h["pos"]=="Attack",dtype=torch.float32,device=device)
    active=torch.tensor(h["active"],dtype=torch.bool,device=device)
    durations=np.asarray(durations,dtype=np.float32)
    coef=np.asarray(coef,dtype=np.float32)
    initial_gap=np.full(players,29)
    for row in h["actual"][:28]:
        initial_gap=np.where(row>0,1,initial_gap+1)
    initial_gap=torch.tensor(initial_gap,dtype=torch.float32,device=device)

    group_specs=[]
    for position,slots in [
        ("Goalkeeper",1),("Defender",4),("Midfield",3),("Attack",3)
    ]:
        indices=np.where(h["pos"]==position)[0]
        mask=np.zeros(players,dtype=bool)
        mask[indices]=True
        group_specs.append((torch.tensor(mask,dtype=torch.bool,device=device),indices,slots))

    rng=np.random.default_rng(seed)
    match_count=int(h["matches"][28:].sum())
    season_days=days-28
    batches=[]
    for start in range(0,reps,batch_size):
        count=min(batch_size,reps-start)
        # Rolling list of the last 28 days of minutes (each entry: count x players).
        history=[actual[t].unsqueeze(0).expand(count,-1) for t in range(28)]
        gap=initial_gap.unsqueeze(0).expand(count,-1)
        remaining=torch.zeros((count,players),dtype=torch.float32,device=device)
        events=torch.zeros(count,dtype=torch.float32,device=device)
        burden=torch.zeros_like(events)
        shifted=torch.zeros_like(events)
        missing=torch.zeros_like(events)
        available=torch.zeros_like(events)
        unfilled=torch.zeros_like(events)

        # NOTE: this day loop runs in Python, and each line below is a separate
        # small GPU call. That per-call overhead, not the maths, is what makes
        # the GPU run slow (see the speed notes in the README).
        for t in range(28,days):
            window=torch.stack(history,dim=1)
            minutes7=window[:,-7:,:].sum(dim=1)
            minutes14=window[:,-14:,:].sum(dim=1)
            minutes28=window.sum(dim=1)
            # Logistic regression written out by hand: same 9 features as features().
            linear=(
                minutes7*coef[0]+minutes14*coef[1]+minutes28*coef[2]
                +gap*coef[3]+age*coef[4]+defender*coef[5]
                +midfield*coef[6]+attack*coef[7]+float(h["congestion"][t])*coef[8]
                +float(intercept)
            )
            probability=torch.sigmoid(torch.clamp(linear,-40,40))
            # Random numbers are drawn with numpy on the CPU and copied over so the
            # results stay reproducible and match the CPU version.
            random_values=torch.as_tensor(
                rng.random((count,players),dtype=np.float32),device=device
            )
            duration_draw=torch.as_tensor(
                durations[rng.integers(len(durations),size=(count,players))],
                dtype=torch.float32,device=device
            )
            new=active[t].unsqueeze(0)&(remaining==0)&(random_values<probability)
            events=events+new.sum(dim=1).to(torch.float32)
            remaining=torch.where(new,duration_draw,remaining)
            fit=active[t].unsqueeze(0)&(remaining==0)
            burden=burden+(active[t].unsqueeze(0)&~fit).sum(dim=1).to(torch.float32)
            available=available+fit.sum(dim=1).to(torch.float32)
            row=torch.where(fit,external[t].unsqueeze(0),torch.zeros_like(remaining))

            if h["matches"][t]:
                if policy=="fixed":
                    rest=minutes14>=270  # same rule as the CPU version
                elif policy=="adaptive":
                    rest=(minutes28>0)&(minutes7>1.5*minutes28/4)
                else:
                    rest=torch.zeros_like(fit)
                added=torch.zeros_like(row)
                unavailable=torch.zeros(count,dtype=torch.bool,device=device)
                for mask,indices,slots in group_specs:
                    # The preferred starters don't depend on the replication,
                    # so this mask is built on the CPU and copied up every match day.
                    preferred_mask=np.zeros(players,dtype=bool)
                    preferred=indices[h["active"][t,indices]][:slots]
                    preferred_mask[preferred]=True
                    preferred_mask=torch.tensor(
                        preferred_mask,dtype=torch.bool,device=device
                    )
                    preferred_unavailable=preferred_mask.unsqueeze(0)&~fit
                    unavailable=unavailable|preferred_unavailable.any(dim=1)
                    injury_minutes=preferred_unavailable.sum(dim=1).to(torch.float32)*90
                    need=torch.full(
                        (count,),90*slots,dtype=torch.float32,device=device
                    )
                    # The CPU version hands out minutes player by player. Here a running
                    # total (cumsum) down the depth chart gives the same answer for all
                    # replications at once: each player gets whatever is still needed,
                    # up to their cap. Two passes: non-rested players first, then
                    # rested players only if the position still isn't covered.
                    for eligible in (fit&~rest,fit&rest):
                        capacities=torch.where(
                            eligible&mask.unsqueeze(0),cap.unsqueeze(0),
                            torch.zeros_like(row)
                        )
                        cumulative=torch.cumsum(capacities,dim=1)
                        allocation=torch.minimum(
                            capacities,
                            (need.unsqueeze(1)-(cumulative-capacities)).clamp_min(0)
                        )
                        added=added+allocation
                        need=(need-allocation.sum(dim=1)).clamp_min(0)
                        # Same running-total trick for "minutes covered by backups".
                        displaced=torch.where(
                            (mask&~preferred_mask).unsqueeze(0),allocation,
                            torch.zeros_like(allocation)
                        )
                        displaced_cumulative=torch.cumsum(displaced,dim=1)
                        attributed=torch.minimum(
                            displaced,
                            (injury_minutes.unsqueeze(1)
                             -(displaced_cumulative-displaced)).clamp_min(0)
                        )
                        shifted=shifted+attributed.sum(dim=1)
                        injury_minutes=(injury_minutes-attributed.sum(dim=1)).clamp_min(0)
                    unfilled=unfilled+need
                missing=missing+unavailable.to(torch.float32)
                row=row+added

            # Slide the 28-day window forward by one day.
            history=(history+[row])[-28:]
            gap=torch.where(row>0,torch.ones_like(gap),gap+1)
            remaining=(remaining-1).clamp_min(0)

        batches.append(torch.stack([
            events,burden,shifted,missing/match_count,
            available/season_days,unfilled
        ],dim=1).cpu().numpy())
    return np.concatenate(batches,axis=0)


def main(reps,device="cpu",batch_size=512):
    hs,loss=prepare()
    if len(hs)!=20 or reps<1 or batch_size<1:
        raise ValueError("Expected 20 clubs, positive replications, and a positive batch size")
    # Hide 5 random clubs from training (fixed seed 415 so it's the same 5 every run).
    hold=set(np.random.default_rng(415).choice(20,5,replace=False))
    train=[design(h) for i,h in enumerate(hs) if i not in hold]
    x=np.vstack([a for a,b in train])
    y=np.concatenate([b for a,b in train])
    # Standardise, fit, then convert the coefficients back to raw units so we can
    # apply them to raw minutes/age later without the scaler.
    scale=StandardScaler().fit(x)
    model=LogisticRegression(max_iter=1000).fit(scale.transform(x),y)
    coef=model.coef_[0]/scale.scale_
    intercept=model.intercept_[0]-scale.mean_@coef
    def predict(x): return 1/(1+np.exp(-np.clip(x@coef+intercept,-40,40)))
    # Injury lengths to sample from: only players from training clubs, so the
    # held-out clubs never leak into the simulation inputs.
    train_ids=set.union(*[set(h["ids"]) for i,h in enumerate(hs) if i not in hold])
    held_ids=set.union(*[set(hs[i]["ids"]) for i in hold])
    durations=loss.loc[loss.player_id.isin(train_ids-held_ids),"days_missed"].dropna().astype(int)
    durations=durations[durations>0].to_numpy()
    # Calibration check on the 5 held-out clubs: does the model predict about the
    # right number of injuries? The interval comes from 1000 simulated seasons.
    rng=np.random.default_rng(415)
    for i in sorted(hold):
        a,b=design(hs[i])
        p=predict(a)
        bounds=np.quantile([(rng.random(len(p))<p).sum() for _ in range(1000)],[.025,.975])
        print(hs[i]["name"],"observed, expected, Brier, interval:",b.sum(),p.sum(),np.mean((p-b)**2),bounds,
              "within interval" if bounds[0]<=b.sum()<=bounds[1] else "miscalibrated; illustrative")
    labels=["onsets","days_unavailable","minutes_redistributed","preferred_XI_unavailable_share","average_available","unfilled_minutes"]
    if device=="directml":
        print(f"Monte Carlo accelerator: DirectML, batch size {batch_size}",flush=True)
    # One quick example season per club, just to show what a single replay looks like.
    print("First full season, no rest:",flush=True)
    for i,h in enumerate(hs):
        print(h["name"],dict(zip(labels,replay(h,predict,durations,"no_rest",np.random.default_rng([415,i,0])))),flush=True)
    # The main experiment: 20 clubs x 3 policies x `reps` seasons each.
    focal=[]
    for i,h in enumerate(hs):
        print(h["name"],"observed events, in-season unavailable days:",
              (h["active"]&h["onset"])[28:].sum(),(h["active"]&h["absent"])[28:].sum(),flush=True)
        for policy_index,policy in enumerate(["no_rest","fixed","adaptive"]):
            if device=="directml":
                out=replay_directml(
                    h,coef,intercept,durations,policy,[415,i,policy_index],reps,batch_size
                )
            else:
                out=np.array([
                    replay(h,predict,durations,policy,np.random.default_rng([415,i,r]))
                    for r in range(reps)
                ])
            # Barcelona and Atlético get saved to CSV for the report.
            if normalized(h["name"]) in {"fcbarcelona","barcelona","atleticomadrid","atleticodemadrid","clubatleticodemadrid"}:
                for label,values in zip(labels,out.T):
                    focal.append([h["name"],policy,label,values.mean(),*np.quantile(values,[.025,.975])])
            # Printed as [mean, 2.5th percentile, 97.5th percentile] for each metric.
            print(h["name"],policy,dict(zip(labels,np.column_stack([out.mean(axis=0),np.quantile(out,[.025,.975],axis=0).T]).tolist())),flush=True)
    pd.DataFrame(focal,columns=["club","policy","metric","mean","p025","p975"]).to_csv(ROOT/"barcelona_atletico.csv",index=False)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--reps",type=int,default=10000)
    parser.add_argument("--device",choices=["cpu","directml"],default="cpu")
    parser.add_argument("--batch-size",type=int,default=512)
    args=parser.parse_args()
    main(args.reps,args.device,args.batch_size)
