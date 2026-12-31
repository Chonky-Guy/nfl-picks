#!/usr/bin/env python3
"""NBA picks: team ratings, home court and back-to-backs. Run: python nba.py"""
import datetime, io, itertools, json, math, os, urllib.request
from zoneinfo import ZoneInfo
import pandas as pd
import tracker

SCHED = "https://github.com/sportsdataverse/sportsdataverse-data/releases/download/espn_nba_schedules/nba_schedule_{}.csv"
INJ = "https://site.api.espn.com/apis/site/v2/sports/basketball/nba/injuries"
ET = ZoneInfo("America/New_York")
COLS = ["game_id", "date", "season", "season_type", "neutral_site", "status_type_completed", "status_type_name",
        "home_id", "away_id", "home_abbreviation", "away_abbreviation", "home_score", "away_score"]
# k: learning speed, hfa: home edge, carry: rating kept between seasons, b2b: back-to-back penalty
PARAMS = dict(k=20, hfa=50, carry=0.6, b2b=40)

def season_now():
    t = datetime.datetime.now(ET)
    return t.year + 1 if t.month >= 9 else t.year   # "2027" means 2026-27

def load(first=2016):
    frames = []
    for y in range(first, season_now() + 1):
        with urllib.request.urlopen(SCHED.format(y), timeout=60) as r:
            frames.append(pd.read_csv(io.BytesIO(r.read()), usecols=COLS))
    g = pd.concat(frames)
    g = g[g.season_type.isin([2, 3, 5]) & g.home_id.between(1, 30) & g.away_id.between(1, 30)]
    g = g[~g.status_type_name.isin(["STATUS_POSTPONED", "STATUS_CANCELED"])].drop_duplicates("game_id", keep="last")
    g["when"] = pd.to_datetime(g.date, utc=True).dt.tz_convert("America/New_York")
    return g.sort_values(["when", "game_id"])

def run(games, k, hfa, carry, b2b):
    """Walk forward in time: each game is predicted BEFORE its result is used."""
    rating, season, last, out = {}, {}, {}, []
    for r in games.itertuples():
        day = r.when.date()
        for t in (r.home_id, r.away_id):
            if season.get(t) != r.season:
                rating[t] = 1500 + carry * (rating.get(t, 1500) - 1500)
                season[t] = r.season
        tired = lambda t: t in last and (day - last[t]).days == 1
        diff = rating[r.home_id] - rating[r.away_id] - b2b * tired(r.home_id) + b2b * tired(r.away_id)
        if not r.neutral_site:
            diff += hfa
        p = 1 / (1 + 10 ** (-diff / 400))
        out.append(p)
        last[r.home_id] = last[r.away_id] = day
        margin = r.home_score - r.away_score
        if not r.status_type_completed or margin == 0:
            continue
        won = 1.0 if margin > 0 else 0.0
        mov = (abs(margin) + 3) ** 0.8 / (7.5 + 0.006 * (diff if margin > 0 else -diff))
        rating[r.home_id] += k * mov * (won - p)
        rating[r.away_id] -= k * mov * (won - p)
    return games.assign(p_home=out)

def score(d):
    d = d[d.status_type_completed & (d.home_score != d.away_score)]
    won = d.home_score > d.away_score
    ll = -sum(math.log(p if w else 1 - p) for p, w in zip(d.p_home, won)) / len(d)
    return len(d), ((d.p_home > 0.5) == won).mean(), ll, won.mean()

def injuries():
    """Team id -> list of listed players, or None if the feed can't be reached."""
    try:
        req = urllib.request.Request(INJ, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=30) as r:
            data = json.load(r)
        out = {}
        for t in data["injuries"]:
            out[int(t["id"])] = [dict(
                name=i["athlete"]["displayName"], pos=i["athlete"].get("position", {}).get("abbreviation", ""),
                status=i.get("status", ""), injury=i.get("details", {}).get("type", ""), starter=False)
                for i in t["injuries"]]
        return out
    except Exception as e:
        print(f"NBA injury feed unavailable: {e}")
        return None

def build(path="docs/nba.json"):
    d = run(load(), **PARAMS)
    today = datetime.datetime.now(ET).date()
    up = d[~d.status_type_completed & d.when.dt.date.between(today, today + datetime.timedelta(days=1))]
    inj = injuries()
    listed = lambda t: None if inj is None else inj.get(t, [])
    games = [dict(date=r.when.strftime("%Y-%m-%d"), time=r.when.strftime("%H:%M"), neutral=bool(r.neutral_site),
                  p_home=round(r.p_home, 3), book_home=None,
                  away=dict(team=r.away_abbreviation, qb="", injuries=listed(r.away_id)),
                  home=dict(team=r.home_abbreviation, qb="", injuries=listed(r.home_id)))
             for r in up.itertuples()]
    done = d[d.status_type_completed & (d.season == season_now())]
    n, acc, _, _ = score(done)
    picks = []
    for r in up.itertuples():
        start = r.when.to_pydatetime()
        monday = start.date() - datetime.timedelta(days=start.weekday())
        picks.append(dict(id=r.game_id, week=f"Week of {monday:%b %d}", home=r.home_abbreviation,
                          away=r.away_abbreviation, start=start, p_home=round(r.p_home, 3),
                          book_home=None, ml_home=None, ml_away=None))
    tracker.update("nba", picks, tracker.winners(d[d.status_type_completed], "home_score", "away_score"))
    now = datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")
    with open(path, "w") as f:
        json.dump(dict(updated=now, week=None, games=games, record=f"{acc:.0%} of {n} games this season"), f, allow_nan=False)
    print(f"Wrote {path} with {len(games)} games")

if __name__ == "__main__":
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    g = load()
    grid = itertools.product([12, 16, 20], [50, 70, 90], [0.6, 0.75, 0.9], [0, 20, 40, 60])
    tune_set = g[g.season <= 2022]
    def loss(v):
        d = run(tune_set, *v)
        return score(d[d.season >= 2018])[2]
    best = dict(zip(["k", "hfa", "carry", "b2b"], min(grid, key=loss)))
    print("Best on 2018-2022:", best)
    d = run(g, **best)
    for label, s in (("2023-2026", d[d.season.between(2023, 2026)]), ("this season", d[d.season == season_now()])):
        n, acc, ll, home = score(s)
        print(f"{label}: {n} games, model {acc:.1%} (log loss {ll:.3f}), always home {home:.1%}")
    PARAMS.update(best)
    build()
