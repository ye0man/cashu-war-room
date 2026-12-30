"""Write the computed report as normalised JSON for https://www.jakedat.com.

The HTML report repeats every item once per repository and person that lists it.
Here each issue, pull request, review and release appears once, `lists` says
which items belong to the reporting window, and the page derives its
per-repository and per-contributor views from those. Numbers whose rules are
subtle (staleness, days active, averages) are precomputed.

Only what the HTML report already shows is written. Lists refer to `issues`,
`pull_requests` and `releases` by index; `repo` is an index into `repos`. Dates
are UTC days. Raise SCHEMA when a change would break a reader.
"""
from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from config import REPORT_DIR, REPOS, STALE_AFTER_DAYS

SCHEMA = 1
JSON_NAME = "report.json"
REPORT_PREFIX = "cashu-war-room-"

REPO_INDEX = {repo.full_name: i for i, repo in enumerate(REPOS)}


def _text(value: Any) -> str | None:
    return value if isinstance(value, str) and value else None


def _int(value: Any) -> int:
    return 0 if value is None or pd.isna(value) else int(value)


def _day(value: Any) -> str | None:
    return None if value is None or pd.isna(value) else value.strftime("%Y-%m-%d")


def _compact(record: dict[str, Any]) -> dict[str, Any]:
    """Drop empty values; a missing key means none, no, or not known."""
    return {
        key: value for key, value in record.items()
        if not (value is None or value is False or value == "" or value == [])
    }


class _Table:
    """Items keyed by (repo, number), each stored once and numbered newest first."""

    def __init__(self) -> None:
        self._items: dict[tuple[str, int], dict[str, Any]] = {}
        self._created: dict[tuple[str, int], Any] = {}

    def add(self, row: dict[str, Any], **fields: Any) -> dict[str, Any]:
        key = (row["repo"], int(row["number"]))
        item = self._items.setdefault(key, {
            "repo": REPO_INDEX[row["repo"]],
            "number": key[1],
            "title": _text(row.get("title")) or f"#{key[1]}",
            "url": _text(row.get("url")),
        })
        item.update(fields)
        created = row.get("created_at")
        if created is not None and not pd.isna(created):
            self._created[key] = created
        return item

    def finish(self) -> tuple[list[dict[str, Any]], dict[tuple[str, int], int]]:
        oldest = pd.Timestamp.min.tz_localize("UTC")
        keys = sorted(self._items, key=lambda key: self._created.get(key, oldest), reverse=True)
        return [_compact(self._items[key]) for key in keys], {key: i for i, key in enumerate(keys)}


def _author(row: dict[str, Any]) -> str | None:
    return _text(row.get("author_login"))


def _diff(row: dict[str, Any]) -> dict[str, int]:
    return {"additions": _int(row.get("additions")), "deletions": _int(row.get("deletions"))}


def _activity(contributor: dict[str, Any]) -> dict[str, int]:
    return {
        "days_active": contributor["days_active"],
        "issues_opened": contributor["issues_opened"],
        "prs_opened": contributor["prs_opened"],
        "prs_merged": contributor["prs_merged"],
        "reviews": contributor["reviews_submitted"],
        "review_comments": contributor["review_comments"],
        "prs_reviewed": contributor["prs_reviewed"],
    }


def _repos(context: dict[str, Any]) -> list[dict[str, Any]]:
    releases = {row["repo"]: row for row in context["release_status"]}
    out = []
    for repo in REPOS:
        release = releases.get(repo.full_name, {})
        growth = context["growth"]["latest"].get(repo.full_name)
        out.append(_compact({
            "id": repo.full_name,
            "name": repo.display,
            "url": repo.web_url,
            "release": {
                key: release[key] for key in ("tag", "name", "url", "published", "days_since")
                if release[key] not in (None, "")
            } if release.get("tag") else None,
            "growth": {
                key: growth[key]
                for key in ("stars", "stars_delta", "forks", "forks_delta", "open_issues", "open_issues_delta")
            } if growth else None,
        }))
    return out


def build_report_data(
    context: dict[str, Any], archive: list[str], generated_at: datetime | None = None
) -> dict[str, Any]:
    momentum = context["momentum"]
    combined = momentum["combined"]
    aging = context["aging"]
    end = context["report_date"]
    generated_at = generated_at or datetime.now(timezone.utc)

    issues, prs = _Table(), _Table()
    for row in combined["new_issues"]:
        issues.add(row, author=_author(row), created=_day(row["created_at"]))
    for row in combined["closed_issues"]:
        issues.add(row, author=_author(row), closed=_day(row["closed_at"]))
    for row in combined["opened_prs"]:
        prs.add(row, author=_author(row), created=_day(row["created_at"]), **_diff(row))
    for row in combined["merged_prs"]:
        prs.add(row, author=_author(row), merged=_day(row["merged_at"]), **_diff(row))
    for row in combined["prs_reviewed"]:
        prs.add(row, author=_author(row), assignees=row["assignee_logins"][:2], **_diff(row))
    for row in aging["oldest_open_issues"]:
        issues.add(row, created=_day(row["created_at"]), age_days=_int(row["age_days"]))
    for row in aging["oldest_open_prs"]:
        prs.add(row, created=_day(row["created_at"]), age_days=_int(row["age_days"]), **_diff(row))

    # Open work, listed under whoever holds it. Staleness is the same for every
    # holder of an item, but differs between the reviewers of one pull request.
    for person in momentum["by_contributor"]:
        for table, field in ((issues, "assigned_issues"), (prs, "assigned_prs")):
            for row in person[field]:
                item = table.add(
                    row, author=_author(row), created=_day(row["created_at"]), stale=bool(row["stale"]),
                    **(_diff(row) if table is prs else {}),
                )
                item.setdefault("held_by", []).append(person["login"])
        for row in person["requested_reviews"]:
            item = prs.add(row, author=_author(row), created=_day(row["created_at"]), **_diff(row))
            item.setdefault("review_requests", []).append(
                _compact({"login": person["login"], "stale": bool(row["stale"])})
            )

    issue_rows, issue_index = issues.finish()
    pr_rows, pr_index = prs.finish()

    def _refs(rows: list[dict[str, Any]], index: dict[tuple[str, int], int]) -> list[int]:
        return [index[(row["repo"], int(row["number"]))] for row in rows]

    people = []
    by_repo = {
        repo: {c["login"]: c for c in scoped["contributors"]} for repo, scoped in momentum["by_repo"].items()
    }
    for person in momentum["by_contributor"]:
        login = person["login"]
        scoped = {
            str(REPO_INDEX[repo]): _activity(by_repo[repo][login])
            for repo in person["repos"]
            if by_repo[repo].get(login, {}).get("is_active")
        }
        people.append(_compact({
            "login": login,
            "repos": [REPO_INDEX[repo] for repo in person["repos"]],
            "activity": _activity(person) if person["is_active"] else None,
            "activity_by_repo": scoped or None,
        }))

    return {
        "schema": SCHEMA,
        "generated_at": generated_at.isoformat(timespec="seconds").replace("+00:00", "Z"),
        # `end` is the day the report was made and is not itself covered.
        "window": {
            "start": _day(momentum["start"]),
            "end": _day(end),
            "new_since": _day(end - timedelta(days=1)),
        },
        "stale_after_days": STALE_AFTER_DAYS,
        "summary": momentum["summary"],
        "repos": _repos(context),
        "people": people,
        "issues": issue_rows,
        "pull_requests": pr_rows,
        "releases": [
            _compact({
                "repo": REPO_INDEX[row["repo"]],
                "tag": _text(row.get("tag_name")),
                "name": _text(row.get("name")),
                "url": _text(row.get("url")),
                "author": _author(row),
                "published": _day(row["published_at"]),
            })
            for row in combined["releases"]
        ],
        # One row per reviewer per pull request, with each day they reviewed it.
        "reviews": [
            {"pr": pr_index[(repo, number)], "login": login, "days": days}
            for (repo, number, login), days in momentum["review_days"].items()
        ],
        "lists": {
            "new_issues": _refs(combined["new_issues"], issue_index),
            "closed_issues": _refs(combined["closed_issues"], issue_index),
            "opened_prs": _refs(combined["opened_prs"], pr_index),
            "merged_prs": _refs(combined["merged_prs"], pr_index),
            "reviewed_prs": _refs(combined["prs_reviewed"], pr_index),
            "oldest_open_issues": _refs(aging["oldest_open_issues"], issue_index),
            "oldest_open_prs": _refs(aging["oldest_open_prs"], pr_index),
        },
        "health": {
            key: value if value is None else float(value) if "avg" in key else int(value)
            for key, value in aging.items() if not key.startswith("oldest")
        },
        "mint_changes": context["mint_changes"],
        "archive": archive,
    }


def archive_dates() -> list[str]:
    """Days whose dated HTML report is still published, newest first."""
    names = (path.stem.removeprefix(REPORT_PREFIX) for path in REPORT_DIR.glob(f"{REPORT_PREFIX}*.html"))
    dates = []
    for name in names:
        try:
            datetime.strptime(name, "%Y-%m-%d")
        except ValueError:
            continue
        dates.append(name)
    return sorted(dates, reverse=True)


def save_report_json(context: dict[str, Any]) -> Path:
    """Write reports/report.json. Call after pruning, so `archive` is accurate."""
    path = REPORT_DIR / JSON_NAME
    data = build_report_data(context, archive_dates())
    path.write_text(
        json.dumps(data, ensure_ascii=False, separators=(",", ":"), allow_nan=False) + "\n", encoding="utf-8"
    )
    return path
