# Phase 2 - La Liga 2015/16 injury model + rotation replay.
# Needs Python 3.10+, numpy, pandas, scikit-learn.
# Usage: python phase2.py   (--reps 1 for a quick test run)
# Keep the matches json and player_injuries.csv next to this file. The first run
# downloads the Transfermarkt tables into phase2_cache/, after that it works offline.
# For the GPU path: pip install -r requirements-directml.txt, then --device directml
#
# Rough flow: merge fixtures/minutes/injuries and check they match, build a
# day x player grid per club, fit a logistic regression for daily injury risk,
# then replay the season many times under no_rest / fixed / adaptive rest rules.
#
# How the files join:
#
#   laliga-2015-16-matches.json  (StatsBomb, local)
#       match_id, match_date, home/away team names
#         |  match_id  ->  phase2_cache/lineup_<match_id>.json  (StatsBomb lineups, downloaded)
#         |  match_date + home/away  <->  games.date + home/away_club_id
#         v                              (clubs matched up by identical fixture calendar)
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
#   StatsBomb and Transfermarkt use different player ids. audit_matches() tries to
#   match them by name or by identical appearance dates and dumps the result to
#   identity_audit.csv. That's only a sanity check, the model just uses Transfermarkt ids.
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
# games/appearances/players/clubs tables are from
# https://github.com/dcaribou/transfermarkt-datasets
# Their player_id is the same Transfermarkt id used in player_injuries.csv.
LINEUPS = "https://raw.githubusercontent.com/hudl/open-data/master/data/lineups/"


def normalized(value):
    # lowercase letters only, accents stripped (Atlético -> atletico)
    return "".join(c for c in unicodedata.normalize("NFKD",str(value or "")).lower() if c.isalpha())


def audit_matches(fixtures, league, played, players, clubs):
    # Check how many StatsBomb players map to exactly one Transfermarkt player.
    # Not used by the model, just a consistency check between the two sources.

    # per club: set of (date, home/away); per player: dates played + name variants
    calendars = defaultdict(set)
    sb_dates = defaultdict(set)
    names = defaultdict(set)
    for match in fixtures:
        date = match["match_date"]
        for side in ("home","away"):
            club = match[side+"_team"][side+"_team_name"]
            calendars[club].add((date,side))
        # cache lineups locally (download to .part first so a failed download isn't kept)
        path = CACHE / ("lineup_"+str(match["match_id"])+".json")
        if not path.exists():
            partial = path.with_suffix(".part")
            urlretrieve(LINEUPS+str(match["match_id"])+".json", partial)
            partial.replace(path)
        for team in json.loads(path.read_text(encoding="utf-8-sig")):
            for p in team["lineup"]:
                if p["positions"]:  # skip unused subs
                    key = (team["team_name"], p["player_id"])
                    sb_dates[key].add(date)
                    names[key].update(filter(None,map(normalized,[p["player_name"],p.get("player_nickname")])))
    apps = played.merge(league[["game_id","date"]],on="game_id")
    audit = []
    for cid, group in apps.groupby("player_club_id"):
        # club names don't match across sources, so match on the fixture list instead
        schedule = {(d,side) for side in ("home","away")
                    for d in league.loc[league[side+"_club_id"]==cid,"date"]}
        candidates = [club for club,dates in calendars.items() if dates==schedule]
        if len(candidates)!=1:
            raise ValueError(f"Cannot align calendar for {clubs[cid]}")
        dates = group.groupby("player_id").date.agg(set).to_dict()
        proposals = {}
        for key, appeared in sb_dates.items():
            if key[0]!=candidates[0]: continue
            # match by name, or by same appearance dates (min 2 games, 1 is too weak)
            by_name = {i for i in dates if i in players.index and normalized(players.at[i,"name"]) in names[key]}
            by_dates = {i for i in dates if dates[i]==appeared and len(appeared)>=2}
            # use the intersection if we have both, otherwise whichever one we got
            pool = by_name & by_dates if by_name and by_dates else by_name or by_dates
            proposals[key] = next(iter(pool)) if len(pool)==1 else None
        # same TM id matched twice -> drop both
        for key, pid in proposals.items():
            if pid is not None and list(proposals.values()).count(pid)>1: pid=None
            audit.append((key[0],key[1],pid))
        matched=sum(pd.notna(row[2]) for row in audit if row[0]==candidates[0])
        print("StatsBomb to Transfermarkt",candidates[0],matched,"/",len(proposals),
              f"({matched/max(1,len(proposals)):.1%})")
    pd.DataFrame(audit,columns=["club","statsbomb_id","transfermarkt_id"]).to_csv(ROOT/"identity_audit.csv",index=False)


def table(name, cols):
    # load a transfermarkt table, download to cache if we don't have it yet
    CACHE.mkdir(exist_ok=True)
    path = CACHE / (name + ".csv.gz")
    if not path.exists():
        tmp = path.with_suffix(".part")
        urlretrieve(BASE + path.name, tmp)
        tmp.replace(path)
    return pd.read_csv(path, usecols=cols.split(), low_memory=False)


def prepare():
    # loads all the data and builds the day x player arrays for each of the 20 clubs

    # fixtures - make sure both sources have the same 380 games
    fixtures = json.loads((ROOT / "laliga-2015-16-matches.json").read_text(encoding="utf-8-sig"))
    games = table("games", "game_id season competition_id date home_club_id away_club_id")
    league = games.query("season == 2015 and competition_id == 'ES1'").copy()  # ES1 = La Liga
    if sorted(league.date) != sorted(m["match_date"] for m in fixtures) or len(league)!=380:
        raise ValueError("League fixture dates/count disagree across sources")

    # minutes played (join on game_id)
    apps = table("appearances", "game_id player_id player_club_id minutes_played")
    played = apps[apps.game_id.isin(league.game_id)]
    if set(played.game_id)!=set(league.game_id):
        raise ValueError("Missing league appearance records")

    # injuries (join on player_id). only count ones where they missed >= 1 game
    injuries = pd.read_csv(ROOT / "player_injuries.csv")
    cohort = injuries[(injuries.season_name=="15/16") & injuries.player_id.isin(played.player_id.unique())]
    loss = cohort[cohort.games_missed>=1].copy()
    print("Players, records, time-loss records, affected players, episode-days:",
          played.player_id.nunique(),len(cohort),len(loss),loss.player_id.nunique(),loss.days_missed.sum())
    for col in ["from_date","end_date"]:
        loss[col]=pd.to_datetime(loss[col])
    # should print all zeros if data matches what's in the write-up
    observed=(played.player_id.nunique(),len(cohort),len(loss),loss.player_id.nunique(),loss.days_missed.sum())
    print("Differences from submitted snapshot:",np.asarray(observed)-[560,474,436,278,22627])

    # player info + club names, then run the id check
    players = table("players", "player_id name position date_of_birth").set_index("player_id")
    clubs = table("clubs", "club_id name").set_index("club_id").name
    audit_matches(fixtures,league,played,players,clubs)

    # all games for these players incl. cups/europe/14-15 season, for non-league
    # workload and last season's minutes
    allapps=apps[apps.player_id.isin(played.player_id)].merge(games,on="game_id")
    allapps["date"]=pd.to_datetime(allapps.date)
    first,last=pd.Timestamp(league.date.min()),pd.Timestamp(league.date.max())
    # start 28 days before the season so the first day has a full 28-day window
    days=pd.date_range(first-pd.Timedelta(days=28),last)
    histories=[]
    for cid,rows in played.groupby("player_club_id"):
        # sort squad by 14/15 minutes, most first. replay uses top of each position as the starting XI
        ids=np.sort(rows.player_id.unique())
        subset=allapps[allapps.player_id.isin(ids)]
        prior=subset[subset.season==2014].groupby("player_id").minutes_played.sum().reindex(ids,fill_value=0)
        order=np.lexsort((ids,-prior.to_numpy()))
        ids=ids[order]
        def minutes(frame):
            # days x players minutes array
            return frame.pivot_table(index="date",columns="player_id",values="minutes_played",aggfunc="sum").reindex(index=days,columns=ids).fillna(0).to_numpy()
        league_dates=set(pd.to_datetime(league.loc[(league.home_club_id==cid)|(league.away_club_id==cid),"date"]))
        matches=np.array([d in league_dates for d in days])  # league match days
        actual=minutes(subset)
        external=minutes(subset[~subset.game_id.isin(league.game_id)])  # non-league only
        # max minutes a player gets in the replay = their longest league game (<=90)
        cap=rows.groupby("player_id").minutes_played.max().reindex(ids).clip(upper=90).to_numpy()
        pos = players.position.reindex(ids).to_numpy()
        dob = pd.to_datetime(players.date_of_birth.reindex(ids))
        age = ((first - dob).dt.days / 365.25).to_numpy()
        # a few players are missing DOB/position, fill them in instead of dropping
        missing_age = ~np.isfinite(age)
        if missing_age.any():
            med = np.nanmedian(age)
            print(f"Warning: club {cid}: {missing_age.sum()} player(s) missing date of birth; filling age with median {med:.1f}.")
            age = np.where(missing_age, med, age)
        bad_pos = ~np.isin(pos, ["Goalkeeper", "Defender", "Midfield", "Attack"])
        if bad_pos.any():
            print(f"Warning: club {cid}: players {ids[bad_pos]} have unknown position {pos[bad_pos]}; treating as Midfield.")
            pos = np.where(bad_pos, "Midfield", pos)
        # mid-season transfers: assume the move happened halfway between the last
        # game at one club and the first game at the other
        active=np.ones(actual.shape,bool)
        for j,p in enumerate(ids):
            visits=subset[(subset.player_id==p)&(subset.season==2015)].sort_values("date")
            own=visits.loc[visits.player_club_id==cid,"date"]
            others=visits.loc[visits.player_club_id!=cid,"date"]
            before=others[others<own.min()]
            after=others[others>own.max()]
            if len(before): active[:,j]&=days>before.max()+(own.min()-before.max())/2
            if len(after): active[:,j]&=days<=own.max()+(after.min()-own.max())/2
        # onset = day injury started, absent = all days out
        onset=np.zeros_like(active)
        absent=np.zeros_like(active)
        episodes=loss[loss.player_id.isin(ids)]
        for e in episodes.itertuples():
            j=int(np.where(ids==e.player_id)[0][0])
            onset[:,j]|=days==e.from_date
            # no end date -> use from_date + days_missed
            end=e.end_date if pd.notna(e.end_date) else e.from_date+pd.Timedelta(days=e.days_missed-1)
            absent[:,j]|=(days>=e.from_date)&(days<=end)
        # league games in the last 7 days
        congestion=np.array([sum(matches[max(0,t-7):t]) for t in range(len(days))])
        histories.append(dict(name=clubs[cid],ids=ids,actual=actual,external=external,cap=cap,pos=pos,
                              age=age,active=active,onset=onset,absent=absent,matches=matches,congestion=congestion))
    return histories,loss


def features(h,t,minutes,gap):
    # features for day t, one row per player:
    # mins last 7/14/28 days, days since last game, age, DF/MF/FW dummies (GK = baseline), congestion
    p=h["pos"]
    return np.column_stack([minutes[t-k:t].sum(axis=0) for k in (7,14,28)]+
        [gap,h["age"],p=="Defender",p=="Midfield",p=="Attack",np.full(len(p),h["congestion"][t])])


def design(h):
    # training rows for one club, one per (day, player). y = 1 if injury started that day
    m=h["actual"]
    gap=np.full(m.shape[1],29)  # start everyone at 29 days since last game
    xs,ys=[],[]
    for t in range(len(m)):
        if t>=28:
            # skip players not at the club or already injured (but keep the onset day)
            eligible=h["active"][t] & (~h["absent"][t]|h["onset"][t])
            xs.append(features(h,t,m,gap)[eligible])
            ys.append(h["onset"][t,eligible])
        gap=np.where(m[t]>0,1,gap+1)
    return np.vstack(xs),np.concatenate(ys)


def replay(h,predict,durations,policy,rng):
    # simulate one season for one club (CPU). keep the real first 28 days, then
    # simulate injuries and team selection day by day
    m=h["actual"].copy()
    m[28:]=0
    gap=np.full(m.shape[1],29)
    for row in m[:28]: gap=np.where(row>0,1,gap+1)
    remaining=np.zeros_like(gap)  # injury days left
    events=burden=available=shifted=missing=unfilled=0
    # 4-3-3
    groups=[(np.where(h["pos"]==p)[0],n) for p,n in
            [("Goalkeeper",1),("Defender",4),("Midfield",3),("Attack",3)]]
    for t in range(28,len(m)):
        active=h["active"][t]
        x=features(h,t,m,gap)
        # sample new injuries from the model, duration sampled from real injury lengths
        new=active&(remaining==0)&(rng.random(len(gap))<predict(x))
        remaining[new]=rng.choice(durations,new.sum())
        fit=active&(remaining==0)
        events+=new.sum()
        burden+=(active&~fit).sum()
        available+=fit.sum()
        # fit players keep their real non-league minutes
        m[t]=np.where(fit,h["external"][t],0)
        if h["matches"][t]:
            # fixed: rest if >= 270 mins in last 14 days (x[:,1])
            # adaptive: rest if last 7 days > 1.5x avg week over last 28 (x[:,0] vs x[:,2])
            rest=np.zeros_like(fit)
            if policy=="fixed": rest=x[:,1]>=270
            if policy=="adaptive": rest=(x[:,2]>0)&(x[:,0]>1.5*x[:,2]/4)
            unavailable=False
            for group,slots in groups:
                preferred=group[active[group]][:slots]  # first choice starters
                unavailable|=bool(np.any(~fit[preferred]))
                need=90*slots
                injury_minutes=int((~fit[preferred]).sum())*90
                # fill minutes in squad order, rested players only used if nobody else is left
                order=np.concatenate([group[fit[group]&~rest[group]],group[fit[group]&rest[group]]])
                for player in order:
                    amount=min(need,h["cap"][player])
                    m[t,player]+=amount
                    need-=amount
                    # backup minutes caused by injured starters
                    if player not in preferred:
                        attributed=min(injury_minutes,amount)
                        shifted+=attributed
                        injury_minutes-=attributed
                    if need==0: break
                unfilled+=need
            missing+=unavailable
        gap=np.where(m[t]>0,1,gap+1)
        remaining=np.maximum(remaining-1,0)
    return [events,burden,shifted,missing/h["matches"][28:].sum(),available/(len(m)-28),unfilled]


def replay_directml(h,coef,intercept,durations,policy,seed,reps,batch_size):
    # GPU version of replay(), runs batch_size seasons at once.
    # tensors are (reps, players) instead of (players,)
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
        # last 28 days of minutes
        history=[actual[t].unsqueeze(0).expand(count,-1) for t in range(28)]
        gap=initial_gap.unsqueeze(0).expand(count,-1)
        remaining=torch.zeros((count,players),dtype=torch.float32,device=device)
        events=torch.zeros(count,dtype=torch.float32,device=device)
        burden=torch.zeros_like(events)
        shifted=torch.zeros_like(events)
        missing=torch.zeros_like(events)
        available=torch.zeros_like(events)
        unfilled=torch.zeros_like(events)

        # this loop is still python so it's lots of tiny GPU calls - that's why
        # it's slow (see README)
        for t in range(28,days):
            window=torch.stack(history,dim=1)
            minutes7=window[:,-7:,:].sum(dim=1)
            minutes14=window[:,-14:,:].sum(dim=1)
            minutes28=window.sum(dim=1)
            # same model as predict(), features in the same order as features()
            linear=(
                minutes7*coef[0]+minutes14*coef[1]+minutes28*coef[2]
                +gap*coef[3]+age*coef[4]+defender*coef[5]
                +midfield*coef[6]+attack*coef[7]+float(h["congestion"][t])*coef[8]
                +float(intercept)
            )
            probability=torch.sigmoid(torch.clamp(linear,-40,40))
            # draw randoms with numpy so runs are reproducible with a seed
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
                    rest=minutes14>=270
                elif policy=="adaptive":
                    rest=(minutes28>0)&(minutes7>1.5*minutes28/4)
                else:
                    rest=torch.zeros_like(fit)
                added=torch.zeros_like(row)
                unavailable=torch.zeros(count,dtype=torch.bool,device=device)
                for mask,indices,slots in group_specs:
                    # starters are the same for every rep so build the mask on CPU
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
                    # vectorised version of the CPU loop using cumsum: each player gets
                    # min(cap, minutes still needed). first pass non-rested, then rested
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
                        # same cumsum idea for backup minutes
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
    # hold out 5 clubs for testing (seed 415)
    hold=set(np.random.default_rng(415).choice(20,5,replace=False))
    train=[design(h) for i,h in enumerate(hs) if i not in hold]
    x=np.vstack([a for a,b in train])
    y=np.concatenate([b for a,b in train])
    # fit on scaled data, then convert coefs back to raw units so the replay doesn't need the scaler
    scale=StandardScaler().fit(x)
    model=LogisticRegression(max_iter=1000).fit(scale.transform(x),y)
    coef=model.coef_[0]/scale.scale_
    intercept=model.intercept_[0]-scale.mean_@coef
    def predict(x): return 1/(1+np.exp(-np.clip(x@coef+intercept,-40,40)))
    # injury durations only from training clubs (no leakage from held-out ones)
    train_ids=set.union(*[set(h["ids"]) for i,h in enumerate(hs) if i not in hold])
    held_ids=set.union(*[set(hs[i]["ids"]) for i in hold])
    durations=loss.loc[loss.player_id.isin(train_ids-held_ids),"days_missed"].dropna().astype(int)
    durations=durations[durations>0].to_numpy()
    # calibration on held-out clubs: observed vs expected injuries, 95% interval from 1000 sims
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
    # single example run per club
    print("First full season, no rest:",flush=True)
    for i,h in enumerate(hs):
        print(h["name"],dict(zip(labels,replay(h,predict,durations,"no_rest",np.random.default_rng([415,i,0])))),flush=True)
    # main run: every club x 3 policies x reps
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
            # save barca + atleti to csv for the report
            if normalized(h["name"]) in {"fcbarcelona","barcelona","atleticomadrid","atleticodemadrid","clubatleticodemadrid"}:
                for label,values in zip(labels,out.T):
                    focal.append([h["name"],policy,label,values.mean(),*np.quantile(values,[.025,.975])])
            # [mean, p2.5, p97.5] per metric
            print(h["name"],policy,dict(zip(labels,np.column_stack([out.mean(axis=0),np.quantile(out,[.025,.975],axis=0).T]).tolist())),flush=True)
    pd.DataFrame(focal,columns=["club","policy","metric","mean","p025","p975"]).to_csv(ROOT/"barcelona_atletico.csv",index=False)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--reps",type=int,default=10000)
    parser.add_argument("--device",choices=["cpu","directml"],default="cpu")
    parser.add_argument("--batch-size",type=int,default=512)
    args=parser.parse_args()
    main(args.reps,args.device,args.batch_size)
