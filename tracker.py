"""Saves each pick before its game starts, then records who won. Data: docs/history.json"""
import datetime, json, os
from zoneinfo import ZoneInfo

PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "docs", "history.json")
ET = ZoneInfo("America/New_York")

def update(sport, picks, winners, now=None):
    """picks: dicts with id, start (datetime), week, home, away, p_home, book_home, ml_home, ml_away.
    winners: {game id: 'home' | 'away' | 'tie'} for finished games."""
    now = now or datetime.datetime.now(datetime.timezone.utc)
    history = {}
    if os.path.exists(PATH):
        with open(PATH) as f:
            history = json.load(f)   # a damaged file raises here, so it is never silently wiped
    for p in picks:
        key, start = f"{sport}:{p['id']}", p["start"]
        if now < start:              # picks can change until the game starts, then they are locked
            history[key] = dict(p, id=str(p["id"]), sport=sport, start=start.isoformat(), winner=None)
    for gid, winner in winners.items():
        entry = history.get(f"{sport}:{gid}")
        if entry:
            entry["winner"] = winner
    with open(PATH, "w") as f:
        json.dump(history, f, allow_nan=False, indent=0, sort_keys=True)
    print(f"Tracker: {sum(e['sport'] == sport for e in history.values())} {sport} picks on file")

def winners(frame, home_col, away_col):
    return {str(i): "home" if h > a else "away" if a > h else "tie"
            for i, h, a in zip(frame.game_id, frame[home_col], frame[away_col])}
