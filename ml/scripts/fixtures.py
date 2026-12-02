"""Upcoming fixtures and their stored predictions.

Reads the current season's Understat file (downloaded by download_xg.py),
which lists unplayed matches with kick-off times in UTC. If Understat is
unavailable (it went offline in November 2026), it falls back to the fixture
list stored by the last successful run, with kick-off times for the next few
days updated from football-data.co.uk's fixtures file. Writes:
- ml/data/<league>/processed/fixtures.csv: every unplayed match this season
- ml/data/<league>/processed/upcoming.json: predictions, drivers and likely
  scorelines for matches kicking off in the next WINDOW_DAYS days

upcoming.json is only rewritten when a prediction or the fixture list changes
(not just its timestamp), so the daily job commits only when something is new.
"""

import argparse
import io
import json
from datetime import datetime, timedelta, timezone

import pandas as pd
import requests

from leagues import League, add_league_argument
from predict import Predictor

WINDOW_DAYS = 7
FD_FIXTURES_URL = "https://www.football-data.co.uk/fixtures.csv"  # the next few days, all main leagues
OUTCOME_KEYS = {"H": "home_win", "D": "draw", "A": "away_win"}


def upcoming_path(league: League):
    return league.processed_dir / "upcoming.json"


def fixtures_path(league: League):
    return league.processed_dir / "fixtures.csv"


def read_fixtures(league: League) -> pd.DataFrame:
    """Unplayed matches this season, with our team names: from Understat, or the stored list if it's unavailable."""
    fixtures = _understat_fixtures(league)
    if fixtures is None:
        if not fixtures_path(league).exists():
            raise SystemExit(f"no fixture source for {league.name}: Understat unavailable and no stored fixtures.csv")
        print("warning: no Understat fixtures this run; using the stored list plus football-data.co.uk kick-off times")
        fixtures = pd.read_csv(fixtures_path(league), dtype={"id": str})
        fixtures["kickoff"] = pd.to_datetime(fixtures["kickoff"], utc=True)
        fixtures = _apply_football_data_times(league, fixtures)

    # Drop matches our results already include (Understat can lag behind football-data.co.uk)
    played = pd.read_csv(league.matches_path, usecols=["season", "home_team", "away_team"])
    key = ["season", "home_team", "away_team"]
    fixtures = fixtures.merge(played.drop_duplicates(), on=key, how="left", indicator=True)
    fixtures = fixtures[fixtures["_merge"] == "left_only"].drop(columns="_merge")
    return fixtures.sort_values(["kickoff", "home_team"]).reset_index(drop=True)


def _apply_football_data_times(league: League, fixtures: pd.DataFrame) -> pd.DataFrame:
    """Update kick-off times (and add missing fixtures) from football-data.co.uk's next-few-days file.

    Its times are UK local time. Leaves the list unchanged if the file can't be read.
    """
    try:
        resp = requests.get(FD_FIXTURES_URL, timeout=30)
        resp.raise_for_status()
        fd = pd.read_csv(io.StringIO(resp.content.decode("utf-8-sig")))
    except (requests.RequestException, ValueError, pd.errors.ParserError) as e:
        print(f"warning: could not read football-data.co.uk fixtures ({type(e).__name__}); stored times kept")
        return fixtures
    fd = fd[fd["Div"] == league.football_data_code]
    if fd.empty:
        return fixtures

    season = league.season_label(league.current_season())
    local = pd.to_datetime(fd["Date"] + " " + fd["Time"], dayfirst=True, format="mixed")
    kickoffs = local.dt.tz_localize("Europe/London").dt.tz_convert("UTC")
    fixtures = fixtures.copy()
    added = updated = 0
    for home, away, kickoff in zip(fd["HomeTeam"].str.strip(), fd["AwayTeam"].str.strip(), kickoffs):
        same = (fixtures["season"] == season) & (fixtures["home_team"] == home) & (fixtures["away_team"] == away)
        if same.any():
            updated += int((fixtures.loc[same, "kickoff"] != kickoff).sum())
            fixtures.loc[same, "kickoff"] = kickoff
        else:
            # Each pairing happens once per season at each ground, so this id is stable
            fixtures.loc[len(fixtures)] = [f"fd-{season}-{home}-{away}", kickoff, season, home, away]
            added += 1
    print(f"football-data.co.uk fixtures: {len(fd)} upcoming, {updated} kick-off time(s) changed, {added} added")
    return fixtures


def _understat_fixtures(league: League) -> pd.DataFrame | None:
    """Unplayed matches from this season's Understat file, or None if this run has no such file."""
    if not league.understat_code:
        return None
    year = league.current_season()
    path = league.raw_dir / f"understat_{league.understat_code}_{year}.json"
    # A file older than a day is from an earlier run (Understat failed this time): its fixtures may be stale
    if not path.exists() or datetime.now().timestamp() - path.stat().st_mtime > 86400:
        return None
    names = league.understat_names
    rows = [
        {
            "id": m["id"],
            "kickoff": pd.Timestamp(m["datetime"], tz="UTC"),
            "season": league.season_label(year),
            "home_team": names.get(m["h"]["title"], m["h"]["title"]),
            "away_team": names.get(m["a"]["title"], m["a"]["title"]),
        }
        for m in json.loads(path.read_text(encoding="utf-8"))
        if not m["isResult"]
    ]
    return pd.DataFrame(rows, columns=["id", "kickoff", "season", "home_team", "away_team"])


def predict_upcoming(league: League, fixtures: pd.DataFrame, now: datetime) -> dict:
    """Predictions for fixtures kicking off after `now` and within WINDOW_DAYS."""
    p = Predictor(league)
    soon = fixtures[(fixtures["kickoff"] > now) & (fixtures["kickoff"] <= now + timedelta(days=WINDOW_DAYS))]
    unknown = sorted((set(soon["home_team"]) | set(soon["away_team"])) - set(p.teams))
    if unknown:
        raise SystemExit(f"fixture teams not in this season's results (missing name mapping?): {unknown}")

    out = []
    for f in soon.itertuples(index=False):
        result = p.explain(f.home_team, f.away_team, on=f.kickoff.date())
        proba = result["probabilities"]
        out.append({
            "id": f.id,
            "kickoff": f.kickoff.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "home_team": f.home_team,
            "away_team": f.away_team,
            "probabilities": {OUTCOME_KEYS[k]: v for k, v in proba.items()},
            "prediction": result["predicted"],
            "why": result["why"],
            "elo": result["elo"],  # pre-match ratings, frozen with the prediction for the Elo-only baseline
            "scorelines": p.scorelines(f.home_team, f.away_team),
        })

    meta = json.loads(league.meta_path.read_text())
    return {
        "league": league.code,
        "season": p.season,
        "data_through": p.last_played.isoformat(),
        "model": meta.get("description", meta["model"]),
        "window_days": WINDOW_DAYS,
        "fixtures": out,
    }


def write_if_changed(path, payload: dict, now: datetime) -> bool:
    """Write payload plus a generated_at time, unless only the time would change."""
    if path.exists():
        old = json.loads(path.read_text())
        old.pop("generated_at", None)
        if old == payload:
            return False
    path.write_text(json.dumps({"generated_at": now.strftime("%Y-%m-%dT%H:%M:%SZ"), **payload}, indent=2))
    return True


def run(league: League, now: datetime | None = None) -> None:
    now = now or datetime.now(timezone.utc)
    fixtures = read_fixtures(league)
    fixtures.to_csv(fixtures_path(league), index=False, date_format="%Y-%m-%dT%H:%M:%SZ")

    payload = predict_upcoming(league, fixtures, now)
    changed = write_if_changed(upcoming_path(league), payload, now)
    print(
        f"{len(fixtures)} unplayed fixtures; {len(payload['fixtures'])} in the next {WINDOW_DAYS} days "
        f"({'updated' if changed else 'unchanged'}: {upcoming_path(league)})"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_league_argument(parser)
    parser.add_argument("--now", type=lambda s: datetime.fromisoformat(s).replace(tzinfo=timezone.utc),
                        help="pretend it is this UTC time, e.g. 2026-10-30T06:00 (for testing)")
    args = parser.parse_args()
    run(args.league, args.now)


if __name__ == "__main__":
    main()
