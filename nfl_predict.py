#!/usr/bin/env python3
"""NFL winner predictor, version 1: team ratings + starting quarterback adjustment.

Needs: pip install pandas
Run:   python nfl_predict.py            (test on past seasons, then pick upcoming games)
       python nfl_predict.py --tune     (re-search settings on 2006-2020 only; slow)
"""
import argparse, itertools, math, os, urllib.request
import pandas as pd

URL = "https://raw.githubusercontent.com/nflverse/nfldata/master/data/games.csv"
CACHE = "games.csv"
# k: team learning speed, hfa: home edge, carry: rating kept between seasons,
# qk: QB learning speed, rest: points per extra rest day
PARAMS = dict(k=14, hfa=45, carry=0.5, qk=5, rest=4)

def load(offline):
    if not offline:
        try:
            urllib.request.urlretrieve(URL, CACHE + ".tmp")
            os.replace(CACHE + ".tmp", CACHE)
        except OSError as e:
            print(f"Download failed ({e}); using saved copy.")
    g = pd.read_csv(CACHE)
    return g.sort_values(["gameday", "gametime", "game_id"])

def run(games, k, hfa, carry, qk, rest):
    """Walk forward in time: each game is predicted BEFORE its result is used."""
    team, qb, season, out = {}, {}, {}, []
    for r in games.itertuples():
        for t in (r.home_team, r.away_team):
            if season.get(t) != r.season:
                team[t] = 1500 + carry * (team.get(t, 1500) - 1500)
                season[t] = r.season
        hq, aq = qb.get(r.home_qb_name, -20), qb.get(r.away_qb_name, -20)  # unknown QB = slightly below average
        rest_days = max(-7, min(7, r.home_rest - r.away_rest))
        diff = (team[r.home_team] + hq) - (team[r.away_team] + aq) + rest * rest_days
        if r.location != "Neutral":
            diff += hfa
        p = 1 / (1 + 10 ** (-diff / 400))
        out.append(p)
        if pd.isna(r.result):
            continue
        actual = 1.0 if r.result > 0 else 0.0 if r.result < 0 else 0.5
        winner_diff = diff if r.result > 0 else -diff
        mov = math.log(abs(r.result) + 1) * 2.2 / (max(winner_diff, -1000) * 0.001 + 2.2)
        move = mov * (actual - p)
        team[r.home_team] += k * move
        team[r.away_team] -= k * move
        for name, sign in ((r.home_qb_name, 1), (r.away_qb_name, -1)):
            if isinstance(name, str):
                qb[name] = qb.get(name, -20) + sign * qk * move
    return games.assign(p_home=out)

def score(d):
    d = d[d.result.notna() & (d.result != 0)]
    won = d.result > 0
    ll = -sum(math.log(p if w else 1 - p) for p, w in zip(d.p_home, won)) / len(d)
    return len(d), ((d.p_home > 0.5) == won).mean(), ll

def market(d):
    """Sportsbook closing moneylines with the bookmaker margin removed."""
    d = d.dropna(subset=["home_moneyline", "away_moneyline"])
    imp = lambda m: -m / (-m + 100) if m < 0 else 100 / (m + 100)
    h, a = d.home_moneyline.map(imp), d.away_moneyline.map(imp)
    return d.assign(p_home=h / (h + a))

def tune(games):
    g = games[games.season <= 2020]
    grid = itertools.product([14, 20, 26], [30, 45, 55], [0.5, 0.67, 0.8], [0, 5, 10, 16], [0, 2, 4])
    def loss(v):
        d = run(g, *v)
        return score(d[d.season >= 2006])[2]
    best = min(grid, key=loss)
    print("Best on 2006-2020:", dict(zip(["k", "hfa", "carry", "qk", "rest"], best)))
    return dict(zip(["k", "hfa", "carry", "qk", "rest"], best))

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tune", action="store_true")
    ap.add_argument("--offline", action="store_true")
    a = ap.parse_args()
    games = load(a.offline)
    d = run(games, **(tune(games) if a.tune else PARAMS))

    print("\nBACKTEST (accuracy = winners picked; log loss = lower is better)")
    for label, lo, hi in (("2021-2025", 2021, 2025), ("2026 so far", 2026, 2026)):
        s = d[d.season.between(lo, hi) & d.result.notna()]
        m = market(s)
        s = s[s.game_id.isin(m.game_id)]
        n, acc, ll = score(s)
        _, macc, mll = score(m)
        home = (s.result[s.result != 0] > 0).mean()
        print(f"{label:12} {n:5} games | model {acc:.1%} ({ll:.3f}) | sportsbook {macc:.1%} ({mll:.3f}) | always home {home:.1%}")

    up = d[d.result.isna()]
    if up.empty:
        return print("\nNo upcoming games listed.")
    up = up[(up.season == up.season.iloc[0]) & (up.week == up.week.iloc[0])]
    book = dict(zip(market(up).game_id, market(up).p_home))
    print(f"\nWEEK {up.week.iloc[0]} PICKS (check the listed QBs against the latest injury news)")
    for r in up.itertuples():
        home = r.p_home >= 0.5
        pick, p = (r.home_team, r.p_home) if home else (r.away_team, 1 - r.p_home)
        b = book.get(r.game_id)
        bs = "n/a" if b is None else f"{b if home else 1 - b:.0%}"
        print(f"{r.gameday}  {r.away_team:>3} at {r.home_team:<3}  pick {pick:<3} {p:.0%}  (sportsbook {bs})  QBs: {r.away_qb_name} / {r.home_qb_name}")

if __name__ == "__main__":
    main()
