"""The pipeline keeps working when Understat is down (it served a holding page from November 2026)."""

import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import clean_data  # noqa: E402
import download_xg  # noqa: E402
import leagues  # noqa: E402


@pytest.fixture
def league(tmp_path, monkeypatch):
    monkeypatch.setattr(leagues, "ML_DIR", tmp_path)
    epl = leagues.get_league("epl")
    epl.processed_dir.mkdir(parents=True)
    return epl


def test_understat_holding_page_is_a_warning_not_a_crash(league, monkeypatch, capsys):
    class HoldingPage:
        status_code = 200

        def raise_for_status(self):
            pass

        def json(self):
            raise ValueError("Expecting value")  # an HTML page, not JSON

    monkeypatch.setattr(download_xg.requests, "get", lambda *a, **k: HoldingPage())
    download_xg.run(league)
    assert "Understat unavailable" in capsys.readouterr().out
    assert not list(league.raw_dir.glob("understat_*.json"))


def test_missing_xg_keeps_previous_then_uses_football_data(league):
    previous = pd.DataFrame({
        "season": ["2025-26", "2026-27"], "home_team": ["A", "B"], "away_team": ["B", "A"],
        "home_xg": [1.2, 0.8], "away_xg": [0.9, 1.1],
    })
    previous.to_csv(league.matches_path, index=False)  # an older file, before xg_source existed

    matches = pd.DataFrame({
        "season": ["2025-26", "2026-27", "2026-27", "2005-06"],
        "home_team": ["A", "B", "A", "C"], "away_team": ["B", "A", "C", "A"],
        "home_xg": [None] * 4, "away_xg": [None] * 4,
        "fd_home_xg": [None, 1.5, 2.0, None], "fd_away_xg": [None, 0.5, 0.7, None],
    }).astype({"home_xg": float, "away_xg": float, "fd_home_xg": float, "fd_away_xg": float})

    out = clean_data.fill_missing_xg(matches, league)
    assert list(out["home_xg"][:3]) == [1.2, 0.8, 2.0]  # previous Understat xG wins over football-data's
    assert list(out["xg_source"][:3]) == ["understat", "understat", "football-data"]
    assert pd.isna(out.loc[3, "home_xg"]) and pd.isna(out.loc[3, "xg_source"])  # no source: stays empty
    assert "fd_home_xg" not in out.columns
