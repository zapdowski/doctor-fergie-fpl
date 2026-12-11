"""Prior-season performance per player, from the FPL API's per-player
element-summary endpoint. There's no bulk endpoint for this — it's one
HTTP call per player — so this fetches concurrently (~15s for the full
~600-player set) and the result is meant to be cached long-term, since a
completed season's stats never change.
"""

from concurrent.futures import ThreadPoolExecutor, as_completed

from . import fpl_api

MIN_MINUTES = 450  # ~5 full matches; below this a points-per-90 rate is too noisy to trust
MAX_WORKERS = 20


def _fetch_one(player_id):
    try:
        summary = fpl_api.fetch_element_summary(player_id)
    except fpl_api.FPLAPIError:
        return player_id, None

    history_past = summary.get("history_past") or []
    if not history_past:
        return player_id, None

    last_season = history_past[-1]
    minutes = last_season.get("minutes", 0)
    if minutes < MIN_MINUTES:
        return player_id, None

    return player_id, {
        "season_name": last_season["season_name"],
        "total_points": last_season["total_points"],
        "minutes": minutes,
        "points_per_90": last_season["total_points"] / (minutes / 90.0),
    }


def fetch_prior_season_stats(player_ids):
    """Return {str(player_id): {season_name, total_points, minutes,
    points_per_90}} for players with a completed prior season and enough
    minutes in it to trust the rate. Players absent from the result are
    promoted-team debutants, new-to-the-league signings, or fringe players
    with too little prior data — callers should treat them as "no prior
    season to draw on" rather than penalizing them.

    Keyed by string player id (not int) because this is cached as JSON,
    which always round-trips object keys as strings — using str() from the
    start avoids an int/str mismatch after the first cache read.
    """
    stats = {}
    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as ex:
        futures = [ex.submit(_fetch_one, pid) for pid in player_ids]
        for future in as_completed(futures):
            player_id, data = future.result()
            if data is not None:
                stats[str(player_id)] = data
    return stats


RECENT_START_SAMPLE_SIZE = 3
START_MINUTES_PROXY = 60


def _completed_rounds_by_team(fixtures):
    rounds = {}
    for fixture in fixtures or []:
        event = fixture.get("event")
        if event is None:
            continue
        for team_id in (fixture.get("team_h"), fixture.get("team_a")):
            if team_id is None:
                continue
            rounds.setdefault(int(team_id), {}).setdefault(int(event), []).append(
                bool(fixture.get("finished"))
            )
    return {
        team_id: sorted(event for event, statuses in events.items() if statuses and all(statuses))
        for team_id, events in rounds.items()
    }


def _fetch_recent_starts_one(player_id, team_id, completed_rounds, sample_size):
    try:
        summary = fpl_api.fetch_element_summary(player_id)
    except fpl_api.FPLAPIError:
        return player_id, None

    rows = summary.get("history") or []
    row_rounds = []
    for row in rows:
        try:
            row_rounds.append(int(row["round"]))
        except (KeyError, TypeError, ValueError):
            continue
    if not row_rounds:
        return player_id, None

    first_round = min(row_rounds)
    rounds = [event for event in completed_rounds if event >= first_round][-sample_size:]
    if not rounds:
        return player_id, None

    by_round = {}
    for row in rows:
        try:
            event = int(row["round"])
        except (KeyError, TypeError, ValueError):
            continue
        by_round.setdefault(event, []).append(row)

    starts = 0
    for event in rounds:
        started = False
        for row in by_round.get(event, []):
            raw_starts = row.get("starts")
            if raw_starts is not None:
                try:
                    started = started or float(raw_starts) > 0
                    continue
                except (TypeError, ValueError):
                    pass
            try:
                minutes = float(row.get("minutes") or 0)
            except (TypeError, ValueError):
                minutes = 0
            started = started or minutes >= START_MINUTES_PROXY
        starts += int(started)

    return player_id, {"starts": starts, "matches": len(rounds)}


def fetch_recent_start_counts(player_teams, fixtures, sample_size=RECENT_START_SAMPLE_SIZE):
    """Return recent starts by player ID for players with completed team matches.

    FPL's player history does not consistently expose a per-match starting flag,
    so minutes >= 60 is used as a conservative start proxy when no starts field
    is supplied. Unknown histories are omitted so callers can leave those
    players' availability unchanged.
    """
    rounds_by_team = _completed_rounds_by_team(fixtures)
    stats = {}
    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as ex:
        futures = [
            ex.submit(
                _fetch_recent_starts_one,
                player_id,
                team_id,
                rounds_by_team.get(int(team_id), []),
                sample_size,
            )
            for player_id, team_id in player_teams.items()
            if team_id is not None
        ]
        for future in as_completed(futures):
            player_id, data = future.result()
            if data is not None:
                stats[str(player_id)] = data
    return stats
