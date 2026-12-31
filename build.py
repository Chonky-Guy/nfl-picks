#!/usr/bin/env python3
"""Builds docs/data.json for the phone app. Run: python build.py"""
import datetime, json, os, urllib.request
import pandas as pd
import nfl_predict as model
import tracker

os.chdir(os.path.dirname(os.path.abspath(__file__)))
REL = "https://github.com/nflverse/nflverse-data/releases/download"
ORDER = {"Out": 0, "Doubtful": 1, "Questionable": 2, "Missed practice": 3}

def fetch(kind, season):
    name = f"{kind}_{season}.csv"
    try:
        urllib.request.urlretrieve(f"{REL}/{kind}/{name}", name)
    except OSError as e:
        print(f"Could not download {name}: {e}")
    return pd.read_csv(name, low_memory=False) if os.path.exists(name) else None

def starters(depth):
    """Latest depth chart for each team: set of starter ids."""
    if depth is None:
        return set()
    latest = depth[depth.dt == depth.groupby("team").dt.transform("max")]
    return set(latest[latest.pos_rank == 1].gsis_id.dropna())

def injuries(inj, team, week, first):
    if inj is None:
        return None
    rows = inj[(inj.team == team) & (inj.week == week)]
    if rows.empty:
        return None  # no report yet: not the same as "nobody hurt"
    out = []
    for r in rows.itertuples():
        status = r.report_status if isinstance(r.report_status, str) else None
        if status is None and str(r.practice_status).startswith("Did Not"):
            status = "Missed practice"
        if status == "Missed practice" and str(r.practice_primary_injury).startswith("Not injury"):
            continue
        if status not in ORDER:
            continue
        hurt = r.report_primary_injury if isinstance(r.report_primary_injury, str) else r.practice_primary_injury
        out.append(dict(name=r.full_name, pos=r.position, status=status,
                        injury=hurt if isinstance(hurt, str) else "", starter=r.gsis_id in first))
    return sorted(out, key=lambda p: (not p["starter"], ORDER[p["status"]], p["name"]))

def main():
    d = model.run(model.load(False), **model.PARAMS)
    up = d[d.result.isna()]
    games, week, season = [], None, None
    if not up.empty:
        season, week = int(up.season.iloc[0]), int(up.week.iloc[0])
        up = up[(up.season == season) & (up.week == week)]
        book = dict(zip(model.market(up).game_id, model.market(up).p_home))
        inj, first = fetch("injuries", season), starters(fetch("depth_charts", season))
        for r in up.itertuples():
            b = book.get(r.game_id)
            games.append(dict(
                date=r.gameday, time=r.gametime if isinstance(r.gametime, str) else "",
                neutral=r.location == "Neutral", p_home=round(r.p_home, 3),
                book_home=None if b is None else round(b, 3),
                away=dict(team=r.away_team, qb=r.away_qb_name if isinstance(r.away_qb_name, str) else "TBD",
                          injuries=injuries(inj, r.away_team, week, first)),
                home=dict(team=r.home_team, qb=r.home_qb_name if isinstance(r.home_qb_name, str) else "TBD",
                          injuries=injuries(inj, r.home_team, week, first))))
    num = lambda x: None if pd.isna(x) else float(x)
    picks = []
    for r in (up.itertuples() if games else []):
        b = book.get(r.game_id)
        clock = r.gametime if isinstance(r.gametime, str) else "00:00"   # unknown time: lock at midnight
        picks.append(dict(id=r.game_id, week=f"Week {week}", home=r.home_team, away=r.away_team,
                          start=datetime.datetime.fromisoformat(f"{r.gameday}T{clock}").replace(tzinfo=tracker.ET),
                          p_home=round(r.p_home, 3), book_home=None if b is None else round(b, 3),
                          ml_home=num(r.home_moneyline), ml_away=num(r.away_moneyline)))
    tracker.update("nfl", picks, tracker.winners(d[d.result.notna()], "home_score", "away_score"))
    now = datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")
    with open("docs/data.json", "w") as f:
        json.dump(dict(updated=now, season=season, week=week, games=games), f, allow_nan=False)
    print(f"Wrote docs/data.json with {len(games)} games")
    try:
        import nba
        nba.build()
    except Exception as e:  # an NBA problem must not stop the NFL update
        print(f"NBA build failed: {e}")

if __name__ == "__main__":
    main()
