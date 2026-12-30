"""Compute metrics and render the static HTML report."""
from __future__ import annotations

import logging
from collections import defaultdict
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import pandas as pd
from jinja2 import Environment, FileSystemLoader, select_autoescape

from config import (
    REPORT_DIR,
    REPORT_RETENTION_DAYS,
    REPOS,
    SITE_URL,
    STALE_AFTER_DAYS,
    TEMPLATE_DIR,
    person_web_url,
    repo_web_url,
    today,
)
from data_store import DataStore

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------


def load_dataframes(store: DataStore | None = None) -> dict[str, pd.DataFrame]:
    store = store or DataStore()
    frames: dict[str, pd.DataFrame] = {}
    entities = ["commits", "issues", "issue_comments", "pull_requests", "pr_reviews", "pr_review_comments", "releases"]
    for entity in entities:
        records: list[dict[str, Any]] = []
        for repo in REPOS:
            records.extend(store.load_records(repo.full_name, entity))
        df = pd.DataFrame(records)
        if not df.empty:
            if entity == "commits":
                df["committed_at"] = pd.to_datetime(df["committed_at"], utc=True, errors="coerce")
                df["authored_at"] = pd.to_datetime(df["authored_at"], utc=True, errors="coerce")
            elif entity in {"issues", "pull_requests"}:
                df["created_at"] = pd.to_datetime(df["created_at"], utc=True, errors="coerce")
                df["closed_at"] = pd.to_datetime(df["closed_at"], utc=True, errors="coerce")
                if "merged_at" in df.columns:
                    df["merged_at"] = pd.to_datetime(df["merged_at"], utc=True, errors="coerce")
                if "updated_at" in df.columns:
                    df["updated_at"] = pd.to_datetime(df["updated_at"], utc=True, errors="coerce")
            elif entity in {"issue_comments", "pr_review_comments"}:
                df["created_at"] = pd.to_datetime(df["created_at"], utc=True, errors="coerce")
            elif entity == "pr_reviews":
                df["created_at"] = pd.to_datetime(df["submitted_at"], utc=True, errors="coerce")
                df["submitted_at"] = pd.to_datetime(df["submitted_at"], utc=True, errors="coerce")
            elif entity == "releases":
                df["published_at"] = pd.to_datetime(df["published_at"], utc=True, errors="coerce")

        frames[entity] = df
    return frames


def load_repo_snapshots(store: DataStore | None = None) -> pd.DataFrame:
    store = store or DataStore()
    records: list[dict[str, Any]] = []
    for repo in REPOS:
        records.extend(store.load_records(repo.full_name, "repo_snapshots"))
    df = pd.DataFrame(records)
    if not df.empty:
        df["snapshot_at"] = pd.to_datetime(df["snapshot_at"], utc=True)
    return df


# ---------------------------------------------------------------------------
# Momentum (last 7 days)
# ---------------------------------------------------------------------------


def _login_of(value: Any) -> str | None:
    return value if isinstance(value, str) and value else None


KNOWN_BOT_LOGINS = {
    "dependabot",
    "renovate",
    "github-actions",
    "codecov",
    "mergify",
    "pre-commit-ci",
}


def _is_bot(login: str | None) -> bool:
    if not login:
        return False
    lowered = login.lower()
    return lowered.endswith("[bot]") or lowered in KNOWN_BOT_LOGINS


def _int_or_none(value: Any) -> int | None:
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _to_ts(value: Any) -> pd.Timestamp | None:
    if value is None:
        return None
    try:
        ts = pd.Timestamp(value)
    except (TypeError, ValueError):
        return None
    if pd.isna(ts):
        return None
    if ts.tzinfo is None:
        ts = ts.tz_localize("UTC")
    return ts.tz_convert("UTC")


def _as_list(value: Any) -> list[Any]:
    return value if isinstance(value, list) else []


REPO_DISPLAY = {r.full_name: r.display for r in REPOS}


def _repo_short(repo: Any) -> str:
    if isinstance(repo, str) and repo in REPO_DISPLAY:
        return REPO_DISPLAY[repo]
    return repo.split("/", 1)[1] if isinstance(repo, str) and "/" in repo else (repo or "")


def _window_records(
    df: pd.DataFrame, date_col: str, new_cutoff: pd.Timestamp | None = None
) -> list[dict[str, Any]]:
    """Records sorted newest-first, with display helpers attached."""
    if df.empty:
        return []
    ordered = df.sort_values(date_col, ascending=False).copy()
    dates = pd.to_datetime(ordered[date_col], utc=True, errors="coerce")
    ordered["date_str"] = dates.dt.strftime("%Y-%m-%d")
    ordered["is_new"] = dates.ge(new_cutoff).fillna(False) if new_cutoff is not None else False
    ordered["repo_short"] = ordered["repo"].map(_repo_short) if "repo" in ordered.columns else ""
    return ordered.to_dict("records")


def _daily_chart(
    days: list[str],
    new_issues: pd.DataFrame,
    opened_prs: pd.DataFrame,
    merged_prs: pd.DataFrame,
    reviewed_prs: pd.DataFrame,
) -> dict[str, Any]:
    """Dense per-repo/per-contributor daily counts for the four chart series.

    Every row carries one 7-slot array per series, so days with no activity are
    explicit zeros rather than missing data.
    """
    day_index = {day: i for i, day in enumerate(days)}
    series: dict[tuple[str, str], list[list[int]]] = defaultdict(lambda: [[0] * len(days) for _ in range(4)])

    def _add(frame: pd.DataFrame, date_col: str, slot: int) -> None:
        if frame.empty:
            return
        dates = pd.to_datetime(frame[date_col], utc=True, errors="coerce")
        for repo, login, day in zip(frame["repo"], frame["author_login"], dates.dt.strftime("%Y-%m-%d")):
            idx = day_index.get(day)
            if idx is None:
                continue
            key = (repo, _login_of(login) or "unknown")
            series[key][slot][idx] += 1

    _add(new_issues, "created_at", 0)
    _add(opened_prs, "created_at", 1)
    _add(merged_prs, "merged_at", 2)
    _add(reviewed_prs, "reviewed_at", 3)

    rows = [
        [repo, login, *counts]
        for (repo, login), counts in sorted(series.items(), key=lambda kv: (kv[0][0], kv[0][1]))
        if any(any(slot) for slot in counts)
    ]
    return {"days": days, "rows": rows}


def _blank_contributor() -> dict[str, Any]:
    return {
        "commits": 0, "additions": 0, "deletions": 0, "days_active": set(),
        "issues_opened": 0, "prs_opened": 0, "prs_merged": 0,
        "reviews_submitted": 0, "review_comments": 0, "prs_reviewed": set(),
        "assigned_issues": [], "assigned_prs": [], "requested_reviews": [],
        "repos": set(),
    }


def _finish_contributors(rows: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for login, data in rows.items():
        if _is_bot(login):
            continue
        if (
            login == "unknown"
            and data["commits"] == 0
            and data["issues_opened"] == 0
            and data["prs_opened"] == 0
            and data["reviews_submitted"] == 0
            and data["review_comments"] == 0
            and not data["assigned_issues"]
            and not data["assigned_prs"]
            and not data["requested_reviews"]
        ):
            continue
        assigned_issues = sorted(data["assigned_issues"], key=lambda r: str(r.get("created_at") or ""), reverse=True)
        assigned_prs = sorted(data["assigned_prs"], key=lambda r: str(r.get("created_at") or ""), reverse=True)
        requested_reviews = sorted(data["requested_reviews"], key=lambda r: str(r.get("created_at") or ""), reverse=True)
        assigned_issue_stale = sum(1 for item in assigned_issues if item.get("stale"))
        assigned_pr_stale = sum(1 for item in assigned_prs if item.get("stale"))
        requested_review_stale = sum(1 for item in requested_reviews if item.get("stale"))
        assigned_summary = []
        if assigned_issues:
            assigned_summary.append({
                "label": "Issues", "count": len(assigned_issues), "stale": assigned_issue_stale,
            })
        if assigned_prs:
            assigned_summary.append({
                "label": "Assigned / Authored PRs", "count": len(assigned_prs), "stale": assigned_pr_stale,
            })
        if requested_reviews:
            assigned_summary.append({
                "label": "Requested Reviews", "count": len(requested_reviews), "stale": requested_review_stale,
            })
        out.append({
            "login": login,
            "commits": data["commits"],
            "additions": data["additions"],
            "deletions": data["deletions"],
            "days_active": len(data["days_active"]),
            "issues_opened": data["issues_opened"],
            "prs_opened": data["prs_opened"],
            "prs_merged": data["prs_merged"],
            "reviews_submitted": data["reviews_submitted"],
            "review_comments": data["review_comments"],
            "prs_reviewed": len(data["prs_reviewed"]),
            "assigned_issues": assigned_issues,
            "assigned_prs": assigned_prs,
            "requested_reviews": requested_reviews,
            "pending_reviews": len(requested_reviews),
            "assigned_issue_stale": assigned_issue_stale,
            "assigned_pr_stale": assigned_pr_stale,
            "requested_review_stale": requested_review_stale,
            "assigned_total": len(assigned_issues) + len(assigned_prs) + len(requested_reviews),
            "assigned_summary": assigned_summary,
            "event_total": (
                data["issues_opened"] + data["prs_opened"] + data["prs_merged"]
                + len(data["prs_reviewed"]) + len(requested_reviews)
            ),
            "repos": sorted(data["repos"]),
            "has_assigned": bool(assigned_issues or assigned_prs or requested_reviews),
            "is_active": bool(
                data["commits"] or data["issues_opened"] or data["prs_opened"]
                or data["prs_merged"] or data["reviews_submitted"] or data["review_comments"]
            ),
        })
    out.sort(key=lambda c: (
        -c["days_active"], -c["event_total"], -c["prs_opened"],
        -c["issues_opened"], -c["prs_reviewed"], c["login"],
    ))
    return out


def _assigned_item(row: Any, relation: str | None = None) -> dict[str, Any]:
    created = row.get("created_at")
    rec = row.to_dict()
    rec["date_str"] = created.strftime("%Y-%m-%d") if hasattr(created, "strftime") else ""
    rec["repo_short"] = _repo_short(rec.get("repo"))
    if relation:
        rec["relation"] = relation
    return rec


def _comment_kind(url: Any) -> str:
    lowered = url.lower() if isinstance(url, str) else ""
    if "/pull/" in lowered or "/pulls/" in lowered:
        return "pr"
    return "issue"


def _latest(current: pd.Timestamp | None, value: pd.Timestamp | None) -> pd.Timestamp | None:
    if value is None:
        return current
    return value if current is None or value > current else current


def _mark_staleness(
    rows: dict[str, dict[str, Any]], frames: dict[str, pd.DataFrame], end: datetime,
) -> None:
    """Attach a stale flag to assigned issues, PRs, and review requests."""
    cutoff = pd.Timestamp(end).tz_convert("UTC") - pd.Timedelta(days=STALE_AFTER_DAYS)

    issue_comment_events: dict[tuple[str, int], list[tuple[pd.Timestamp, str]]] = defaultdict(list)
    pr_comment_events: dict[tuple[str, int], list[tuple[pd.Timestamp, str]]] = defaultdict(list)
    issue_comments = frames.get("issue_comments", pd.DataFrame())
    if not issue_comments.empty:
        for _, row in issue_comments.iterrows():
            repo = row.get("repo")
            number = _int_or_none(row.get("issue_number"))
            created = _to_ts(row.get("created_at"))
            author = _login_of(row.get("author_login"))
            if not isinstance(repo, str) or number is None or created is None or not author:
                continue
            bucket = pr_comment_events if _comment_kind(row.get("url")) == "pr" else issue_comment_events
            bucket[(repo, number)].append((created, author))

    review_events: dict[tuple[str, int], list[tuple[pd.Timestamp, str]]] = defaultdict(list)
    for entity, date_col in (("pr_reviews", "submitted_at"), ("pr_review_comments", "created_at")):
        frame = frames.get(entity, pd.DataFrame())
        if frame.empty or date_col not in frame.columns:
            continue
        for _, row in frame.iterrows():
            repo = row.get("repo")
            number = _int_or_none(row.get("pr_number"))
            occurred = _to_ts(row.get(date_col))
            author = _login_of(row.get("author_login"))
            if not isinstance(repo, str) or number is None or occurred is None or not author:
                continue
            review_events[(repo, number)].append((occurred, author))

    for login, data in rows.items():
        for item in data["assigned_issues"]:
            repo = item.get("repo")
            number = _int_or_none(item.get("number"))
            assignees = {
                user for user in (_login_of(x) for x in _as_list(item.get("assignee_logins")))
                if user and not _is_bot(user)
            } or {login}
            last = _to_ts(item.get("created_at"))
            for event in _as_list(item.get("assignment_events")):
                if event.get("assignee_login") in assignees:
                    last = _latest(last, _to_ts(event.get("assigned_at")))
            if isinstance(repo, str) and number is not None:
                for occurred, author in issue_comment_events.get((repo, number), []):
                    if author in assignees:
                        last = _latest(last, occurred)
            for linked in _as_list(item.get("linked_pull_requests")):
                for key in ("updated_at", "merged_at", "closed_at"):
                    last = _latest(last, _to_ts(linked.get(key)))
            item["stale"] = bool(last is not None and last < cutoff)

        for item in data["assigned_prs"]:
            repo = item.get("repo")
            number = _int_or_none(item.get("number"))
            author = _login_of(item.get("author_login"))
            involved = {
                user for user in (_login_of(x) for x in _as_list(item.get("assignee_logins")))
                if user and not _is_bot(user)
            }
            involved.add(login)
            if author and not _is_bot(author):
                involved.add(author)
            last = _to_ts(item.get("created_at"))
            for event in _as_list(item.get("assignment_events")):
                if event.get("assignee_login") in involved:
                    last = _latest(last, _to_ts(event.get("assigned_at")))
            if isinstance(repo, str) and number is not None:
                for occurred, review_author in review_events.get((repo, number), []):
                    if not _is_bot(review_author):
                        last = _latest(last, occurred)
                for occurred, comment_author in pr_comment_events.get((repo, number), []):
                    if comment_author in involved:
                        last = _latest(last, occurred)
            for commit in _as_list(item.get("recent_commits")):
                if commit.get("author_login") in involved:
                    last = _latest(last, _to_ts(commit.get("committed_at")))
            item["stale"] = bool(last is not None and last < cutoff)

        for item in data["requested_reviews"]:
            repo = item.get("repo")
            number = _int_or_none(item.get("number"))
            last = _to_ts(item.get("created_at"))
            for event in _as_list(item.get("review_request_events")):
                if event.get("reviewer_login") == login:
                    last = _latest(last, _to_ts(event.get("requested_at")))
            if isinstance(repo, str) and number is not None:
                for occurred, author in review_events.get((repo, number), []):
                    if author == login:
                        last = _latest(last, occurred)
            item["stale"] = bool(last is not None and last < cutoff)


def _assigned_chart(contributors: list[dict[str, Any]], top_n: int = 20) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    for contributor in contributors:
        if not contributor.get("has_assigned"):
            continue
        rows.append({
            "login": contributor["login"],
            "issues": len(contributor["assigned_issues"]),
            "issues_stale": contributor["assigned_issue_stale"],
            "prs": len(contributor["assigned_prs"]),
            "prs_stale": contributor["assigned_pr_stale"],
            "reviews": len(contributor["requested_reviews"]),
            "reviews_stale": contributor["requested_review_stale"],
            "total": contributor["assigned_total"],
            "is_other": False,
        })
    rows.sort(key=lambda row: (-row["total"], row["login"].lower()))
    other_count = 0
    if len(rows) > top_n:
        tail = rows[top_n:]
        other_count = len(tail)
        rows = rows[:top_n]
        aggregate = {
            key: sum(row[key] for row in tail)
            for key in ("issues", "issues_stale", "prs", "prs_stale", "reviews", "reviews_stale", "total")
        }
        rows.append({
            "login": f"Other ({other_count})",
            **aggregate,
            "is_other": True,
        })
    max_total = max((row["total"] for row in rows), default=0) or 1
    for row in rows:
        total = row["total"] or 1
        row["bar_pct"] = round(row["total"] / max_total * 100, 2)
        segments = []
        for label, key, stale_key, css_class in (
            ("issues", "issues", "issues_stale", "seg-issues"),
            ("assigned / authored PRs", "prs", "prs_stale", "seg-prs"),
            ("requested reviews", "reviews", "reviews_stale", "seg-reviews"),
        ):
            stale = row[stale_key]
            active = row[key] - stale
            if active > 0:
                segments.append({
                    "class": css_class,
                    "stale": False,
                    "count": active,
                    "pct": round(active / total * 100, 3),
                    "tooltip": f"{active} {label}",
                })
            if stale > 0:
                segments.append({
                    "class": css_class,
                    "stale": True,
                    "count": stale,
                    "pct": round(stale / total * 100, 3),
                    "tooltip": f"{stale} {label} (stale)",
                })
        row["segments"] = segments
    return {
        "rows": rows,
        "max_total": max_total,
        "top_n": top_n,
        "other_count": other_count,
        "stale_days": STALE_AFTER_DAYS,
        "total": sum(row["total"] for row in rows),
    }


def compute_momentum(frames: dict[str, pd.DataFrame], end: datetime) -> dict[str, Any]:
    end = pd.Timestamp(end).tz_convert("UTC")
    start = end - timedelta(days=7)
    new_cutoff = end - timedelta(days=1)
    chart_days = [(end - timedelta(days=i)).strftime("%Y-%m-%d") for i in range(7, 0, -1)]

    issues = frames.get("issues", pd.DataFrame())
    prs = frames.get("pull_requests", pd.DataFrame())
    releases = frames.get("releases", pd.DataFrame())
    commits = frames.get("commits", pd.DataFrame())
    reviews = frames.get("pr_reviews", pd.DataFrame())
    review_comments = frames.get("pr_review_comments", pd.DataFrame())

    new_issues = issues[(issues["created_at"] >= start) & (issues["created_at"] < end)] if not issues.empty else issues
    opened_prs = prs[(prs["created_at"] >= start) & (prs["created_at"] < end)] if not prs.empty else prs
    merged_prs = prs[(prs["merged_at"] >= start) & (prs["merged_at"] < end)] if not prs.empty else prs
    closed_issues = issues[(issues["closed_at"] >= start) & (issues["closed_at"] < end)] if not issues.empty else issues
    new_releases = releases[(releases["published_at"] >= start) & (releases["published_at"] < end)] if not releases.empty else releases

    merged_pr_keys = {
        (row.get("repo"), number)
        for _, row in merged_prs.iterrows()
        if (number := _int_or_none(row.get("number"))) is not None
    } if not merged_prs.empty else set()

    pr_author_by_key: dict[tuple[str, int], str | None] = {}
    pr_by_key: dict[tuple[str, int], dict[str, Any]] = {}
    if not prs.empty:
        for _, row in prs.iterrows():
            number = _int_or_none(row.get("number"))
            repo = row.get("repo")
            if number is None or not isinstance(repo, str):
                continue
            pr_author_by_key[(repo, number)] = _login_of(row.get("author_login"))
            pr_by_key[(repo, number)] = row.to_dict()

    def _is_self_review(login: str, repo: Any, pr_number: Any) -> bool:
        number = _int_or_none(pr_number)
        if number is None:
            return False
        author = pr_author_by_key.get((repo, number))
        return bool(author) and author == login

    # Contributor rows scoped globally and per repo.
    global_rows: dict[str, dict[str, Any]] = defaultdict(_blank_contributor)
    repo_rows: dict[str, dict[str, dict[str, Any]]] = defaultdict(lambda: defaultdict(_blank_contributor))

    def _bump(login: str | None, repo: str | None, field: str, amount: int = 1, day: str | None = None) -> None:
        user = _login_of(login) or "unknown"
        if _is_bot(user):
            return
        global_rows[user][field] += amount
        if day:
            global_rows[user]["days_active"].add(day)
        if repo:
            global_rows[user]["repos"].add(repo)
            repo_rows[repo][user][field] += amount
            if day:
                repo_rows[repo][user]["days_active"].add(day)
            repo_rows[repo][user]["repos"].add(repo)

    def _add_review(
        login: str, repo: str | None, field: str, key: tuple[Any, int] | None, day: str | None = None,
    ) -> None:
        for table in (global_rows[login], repo_rows[repo][login] if repo else None):
            if table is None:
                continue
            table[field] += 1
            if day:
                table["days_active"].add(day)
            if repo:
                table["repos"].add(repo)
            if key is not None:
                table["prs_reviewed"].add(key)

    if not commits.empty:
        recent_commits = commits[(commits["committed_at"] >= start) & (commits["committed_at"] < end)]
        for _, row in recent_commits.iterrows():
            user = _login_of(row.get("author_login")) or "unknown"
            if _is_bot(user):
                continue
            repo = row.get("repo")
            day = row["committed_at"].strftime("%Y-%m-%d")
            additions = int(row.get("additions", 0) or 0)
            deletions = int(row.get("deletions", 0) or 0)
            associated = set()
            raw_associated = row.get("associated_merged_pr_numbers")
            if isinstance(raw_associated, (list, tuple)):
                for number in raw_associated:
                    parsed = _int_or_none(number)
                    if parsed is not None:
                        associated.add((repo, parsed))
            lines_count_via_pr = bool(associated & merged_pr_keys)
            for table in (global_rows[user], repo_rows[repo][user] if repo else None):
                if table is None:
                    continue
                table["commits"] += 1
                if repo:
                    table["repos"].add(repo)
                if not lines_count_via_pr:
                    table["additions"] += additions
                    table["deletions"] += deletions
                table["days_active"].add(day)

    for _, row in new_issues.iterrows():
        created = _to_ts(row.get("created_at"))
        _bump(
            row.get("author_login"), row.get("repo"), "issues_opened",
            day=created.strftime("%Y-%m-%d") if created is not None else None,
        )

    for _, row in opened_prs.iterrows():
        created = _to_ts(row.get("created_at"))
        _bump(
            row.get("author_login"), row.get("repo"), "prs_opened",
            day=created.strftime("%Y-%m-%d") if created is not None else None,
        )

    for _, row in merged_prs.iterrows():
        user = _login_of(row.get("author_login")) or "unknown"
        if _is_bot(user):
            continue
        repo = row.get("repo")
        merged_at = _to_ts(row.get("merged_at"))
        day = merged_at.strftime("%Y-%m-%d") if merged_at is not None else None
        additions = int(row.get("additions", 0) or 0)
        deletions = int(row.get("deletions", 0) or 0)
        for table in (global_rows[user], repo_rows[repo][user] if repo else None):
            if table is None:
                continue
            table["prs_merged"] += 1
            if day:
                table["days_active"].add(day)
            if repo:
                table["repos"].add(repo)
            table["additions"] += additions
            table["deletions"] += deletions
        merger = _login_of(row.get("merged_by_login"))
        if merger and merger != user and not _is_bot(merger) and day:
            rows_to_mark = (global_rows[merger], repo_rows[repo][merger] if repo else None)
            for table in rows_to_mark:
                if table is None:
                    continue
                table["days_active"].add(day)
                if repo:
                    table["repos"].add(repo)

    if not reviews.empty:
        recent_reviews = reviews[(reviews["submitted_at"] >= start) & (reviews["submitted_at"] < end)]
        for _, row in recent_reviews.iterrows():
            user = _login_of(row.get("author_login")) or "unknown"
            if _is_bot(user):
                continue
            repo = row.get("repo")
            pr_number = _int_or_none(row.get("pr_number"))
            if _is_self_review(user, repo, pr_number):
                continue
            key = (repo, pr_number) if pr_number is not None else None
            submitted = _to_ts(row.get("submitted_at"))
            _add_review(
                user, repo, "reviews_submitted", key,
                day=submitted.strftime("%Y-%m-%d") if submitted is not None else None,
            )

    if not review_comments.empty:
        recent_comments = review_comments[(review_comments["created_at"] >= start) & (review_comments["created_at"] < end)]
        for _, row in recent_comments.iterrows():
            user = _login_of(row.get("author_login")) or "unknown"
            if _is_bot(user):
                continue
            repo = row.get("repo")
            pr_number = _int_or_none(row.get("pr_number"))
            if _is_self_review(user, repo, pr_number):
                continue
            key = (repo, pr_number) if pr_number is not None else None
            created = _to_ts(row.get("created_at"))
            _add_review(
                user, repo, "review_comments", key,
                day=created.strftime("%Y-%m-%d") if created is not None else None,
            )

    # Distinct PRs reviewed in the window, with every reviewer attached.
    review_events: list[tuple[str, int, str, Any]] = []
    for frame, date_col in ((reviews, "submitted_at"), (review_comments, "created_at")):
        if frame.empty or date_col not in frame.columns:
            continue
        recent = frame[(frame[date_col] >= start) & (frame[date_col] < end)]
        for _, row in recent.iterrows():
            user = _login_of(row.get("author_login")) or "unknown"
            if _is_bot(user):
                continue
            repo = row.get("repo")
            pr_number = _int_or_none(row.get("pr_number"))
            if not isinstance(repo, str) or pr_number is None:
                continue
            if _is_self_review(user, repo, pr_number):
                continue
            review_events.append((repo, pr_number, user, row.get(date_col)))

    reviewed_map: dict[tuple[str, int], dict[str, Any]] = {}
    for repo, pr_number, user, reviewed_at in review_events:
        key = (repo, pr_number)
        item = reviewed_map.get(key)
        if item is None:
            pr = pr_by_key.get(key, {})
            item = {
                "repo": repo,
                "repo_short": _repo_short(repo),
                "number": pr_number,
                "title": pr.get("title") or f"PR #{pr_number}",
                "url": pr.get("url") or f"https://github.com/{repo}/pull/{pr_number}",
                "author_login": _login_of(pr.get("author_login")),
                "assignee_logins": [
                    a for a in (_login_of(x) for x in _as_list(pr.get("assignee_logins")))
                    if a and not _is_bot(a)
                ],
                "additions": int(pr.get("additions", 0) or 0),
                "deletions": int(pr.get("deletions", 0) or 0),
                "reviewers": set(),
                "last_reviewed_at": reviewed_at,
            }
            reviewed_map[key] = item
        item["reviewers"].add(user)
        if isinstance(reviewed_at, pd.Timestamp) and (
            item["last_reviewed_at"] is None or reviewed_at > item["last_reviewed_at"]
        ):
            item["last_reviewed_at"] = reviewed_at

    reviewed_items: list[dict[str, Any]] = []
    for item in reviewed_map.values():
        last_reviewed = item.pop("last_reviewed_at", None)
        item["reviewers"] = sorted(item["reviewers"], key=lambda value: value.lower())
        item["date_str"] = last_reviewed.strftime("%Y-%m-%d") if hasattr(last_reviewed, "strftime") else ""
        item["is_new"] = bool(last_reviewed is not None and last_reviewed >= new_cutoff)
        reviewed_items.append(item)
    reviewed_items.sort(key=lambda item: str(item.get("date_str") or ""), reverse=True)

    # One row per reviewer per PR per day, so repeat review events collapse to a
    # single reviewed-PR count for that day.
    reviewed_day_rows: dict[tuple[str, int, str, str], dict[str, Any]] = {}
    for repo, pr_number, user, reviewed_at in review_events:
        if not isinstance(reviewed_at, pd.Timestamp):
            continue
        day = reviewed_at.strftime("%Y-%m-%d")
        reviewed_day_rows.setdefault(
            (repo, pr_number, user, day),
            {"repo": repo, "author_login": user, "reviewed_at": pd.Timestamp(day, tz="UTC")},
        )
    reviewed_daily = pd.DataFrame(list(reviewed_day_rows.values()))
    review_days: dict[tuple[str, int, str], list[str]] = defaultdict(list)
    for repo, pr_number, user, day in sorted(reviewed_day_rows):
        review_days[(repo, pr_number, user)].append(day)

    # Assigned open items (current state)
    open_issues = issues[issues["state"] == "OPEN"] if not issues.empty else issues
    open_prs = prs[prs["state"] == "OPEN"] if not prs.empty else prs

    for _, row in open_issues.iterrows():
        item = _assigned_item(row)
        repo = row.get("repo")
        for assignee in _as_list(row.get("assignee_logins")):
            user = _login_of(assignee)
            if not user or _is_bot(user):
                continue
            global_rows[user]["assigned_issues"].append(item)
            repo_rows[repo][user]["assigned_issues"].append(item)
            if isinstance(repo, str):
                global_rows[user]["repos"].add(repo)
                repo_rows[repo][user]["repos"].add(repo)

    for _, row in open_prs.iterrows():
        repo = row.get("repo")
        assignees = [a for a in (_login_of(x) for x in _as_list(row.get("assignee_logins"))) if a and not _is_bot(a)]
        author = _login_of(row.get("author_login"))
        if author and _is_bot(author):
            author = None
        if assignees:
            # Assignee takes priority: the PR is only listed under its assignees.
            for assignee in assignees:
                item = _assigned_item(row, "assigned")
                global_rows[assignee]["assigned_prs"].append(item)
                repo_rows[repo][assignee]["assigned_prs"].append(item)
                if isinstance(repo, str):
                    global_rows[assignee]["repos"].add(repo)
                    repo_rows[repo][assignee]["repos"].add(repo)
        elif author:
            # Unassigned PR: fall back to the author ("authored").
            item = _assigned_item(row, "authored")
            global_rows[author]["assigned_prs"].append(item)
            repo_rows[repo][author]["assigned_prs"].append(item)
            if isinstance(repo, str):
                global_rows[author]["repos"].add(repo)
                repo_rows[repo][author]["repos"].add(repo)

    # Pending review requests on open PRs.
    for _, row in open_prs.iterrows():
        repo = row.get("repo")
        author = _login_of(row.get("author_login"))
        requested = {
            user for user in (_login_of(x) for x in _as_list(row.get("review_request_logins")))
            if user and not _is_bot(user) and user != author
        }
        for reviewer in sorted(requested):
            item = _assigned_item(row, "review_requested")
            global_rows[reviewer]["requested_reviews"].append(item)
            repo_rows[repo][reviewer]["requested_reviews"].append(item)
            if isinstance(repo, str):
                global_rows[reviewer]["repos"].add(repo)
                repo_rows[repo][reviewer]["repos"].add(repo)

    # Mark stale assigned work once; repo lists share the same item dicts.
    _mark_staleness(global_rows, frames, end)

    # By repo
    by_repo: dict[str, dict[str, Any]] = {}
    for repo in [r.full_name for r in REPOS]:
        scoped = {}
        for col_frame, sort_col, name in (
            (new_issues, "created_at", "new_issues"),
            (opened_prs, "created_at", "opened_prs"),
            (merged_prs, "merged_at", "merged_prs"),
            (closed_issues, "closed_at", "closed_issues"),
            (new_releases, "published_at", "releases"),
        ):
            subset = col_frame[col_frame["repo"] == repo] if not col_frame.empty else col_frame
            scoped[name] = _window_records(subset, sort_col, new_cutoff)
        scoped["prs_reviewed"] = [item for item in reviewed_items if item.get("repo") == repo]
        scoped["event_total"] = sum(
            len(scoped[name]) for name in (
                "new_issues", "opened_prs", "merged_prs", "closed_issues", "releases", "prs_reviewed",
            )
        )
        scoped["contributors"] = _finish_contributors(repo_rows.get(repo, {}))
        scoped["assigned_chart"] = _assigned_chart(scoped["contributors"])
        by_repo[repo] = scoped

    combined = {
        "new_issues": _window_records(new_issues, "created_at", new_cutoff),
        "opened_prs": _window_records(opened_prs, "created_at", new_cutoff),
        "merged_prs": _window_records(merged_prs, "merged_at", new_cutoff),
        "closed_issues": _window_records(closed_issues, "closed_at", new_cutoff),
        "releases": _window_records(new_releases, "published_at", new_cutoff),
        "prs_reviewed": reviewed_items,
    }

    new_item_urls = {
        item.get("url")
        for items in combined.values()
        for item in items
        if item.get("is_new")
    }

    by_contributor = _finish_contributors(global_rows)
    assigned_chart = _assigned_chart(by_contributor)

    def _in_last_day(frame: pd.DataFrame, date_col: str) -> pd.DataFrame:
        if frame.empty or date_col not in frame.columns:
            return frame.iloc[0:0]
        return frame[(frame[date_col] >= new_cutoff) & (frame[date_col] < end)]

    last_commits = _in_last_day(commits, "committed_at")
    last_issues = _in_last_day(issues, "created_at")
    last_opened = _in_last_day(prs, "created_at")
    last_merged = _in_last_day(prs, "merged_at")
    last_closed = _in_last_day(issues, "closed_at")
    last_releases = _in_last_day(releases, "published_at")
    last_reviews = _in_last_day(reviews, "submitted_at")
    last_review_comments = _in_last_day(review_comments, "created_at")

    last_logins: set[str] = set()
    for frame in (last_commits, last_issues, last_opened):
        if frame.empty or "author_login" not in frame.columns:
            continue
        last_logins |= {
            login if isinstance(login, str) and login else "unknown"
            for login in frame["author_login"].tolist()
            if not _is_bot(login if isinstance(login, str) else None)
        }

    for frame, date_col in ((last_reviews, "submitted_at"), (last_review_comments, "created_at")):
        if frame.empty or "author_login" not in frame.columns:
            continue
        for _, row in frame.iterrows():
            user = _login_of(row.get("author_login")) or "unknown"
            if _is_bot(user):
                continue
            if _is_self_review(user, row.get("repo"), row.get("pr_number")):
                continue
            last_logins.add(user)

    return {
        "start": start,
        "end": end,
        "by_repo": by_repo,
        "combined": combined,
        "by_contributor": by_contributor,
        "assigned_chart": assigned_chart,
        "review_days": dict(review_days),
        "chart": _daily_chart(chart_days, new_issues, opened_prs, merged_prs, reviewed_daily),
        "summary": {
            "new_issues": len(new_issues),
            "opened_prs": len(opened_prs),
            "merged_prs": len(merged_prs),
            "closed_issues": len(closed_issues),
            "releases": len(new_releases),
            "prs_reviewed": len(reviewed_items),
            "active_contributors": len([c for c in by_contributor if c["is_active"]]),
            "new_items": len(new_item_urls),
            "last_day": {
                "new_issues": len(last_issues),
                "opened_prs": len(last_opened),
                "merged_prs": len(last_merged),
                "closed_issues": len(last_closed),
                "releases": len(last_releases),
                "active_contributors": len(last_logins),
            },
        },
    }


# ---------------------------------------------------------------------------
# Issue / PR aging
# ---------------------------------------------------------------------------


def compute_aging(frames: dict[str, pd.DataFrame], end: datetime) -> dict[str, Any]:
    end = pd.Timestamp(end).tz_convert("UTC")
    issues = frames.get("issues", pd.DataFrame())
    prs = frames.get("pull_requests", pd.DataFrame())

    open_issues = issues[issues["state"] == "OPEN"].copy() if not issues.empty else issues
    open_prs = prs[prs["state"] == "OPEN"].copy() if not prs.empty else prs

    def age_days(created_at: pd.Series) -> pd.Series:
        return (end - pd.to_datetime(created_at, utc=True)).dt.days

    result = {
        "open_issues_count": len(open_issues),
        "open_issues_avg_age": round(age_days(open_issues["created_at"]).mean(), 1) if not open_issues.empty else 0,
        "open_prs_count": len(open_prs),
        "open_prs_avg_age": round(age_days(open_prs["created_at"]).mean(), 1) if not open_prs.empty else 0,
        "oldest_open_issues": [],
        "oldest_open_prs": [],
        "avg_time_to_merge_days": None,
        "avg_time_to_close_issue_days": None,
    }

    if not open_issues.empty:
        open_issues["age_days"] = age_days(open_issues["created_at"])
        oldest_issues = open_issues.sort_values("age_days", ascending=False).head(10).copy()
        oldest_issues["date_str"] = pd.to_datetime(oldest_issues["created_at"], utc=True, errors="coerce").dt.strftime("%Y-%m-%d")
        oldest_issues["repo_short"] = oldest_issues["repo"].map(_repo_short)
        result["oldest_open_issues"] = oldest_issues.to_dict("records")

    if not open_prs.empty:
        open_prs["age_days"] = age_days(open_prs["created_at"])
        oldest_prs = open_prs.sort_values("age_days", ascending=False).head(10).copy()
        oldest_prs["date_str"] = pd.to_datetime(oldest_prs["created_at"], utc=True, errors="coerce").dt.strftime("%Y-%m-%d")
        oldest_prs["repo_short"] = oldest_prs["repo"].map(_repo_short)
        result["oldest_open_prs"] = oldest_prs.to_dict("records")

    merged = prs[prs["merged_at"].notna()].copy() if not prs.empty else prs
    if not merged.empty:
        merged["time_to_merge"] = (merged["merged_at"] - merged["created_at"]).dt.days
        result["avg_time_to_merge_days"] = round(merged["time_to_merge"].mean(), 1)

    closed_issues = issues[issues["closed_at"].notna()].copy() if not issues.empty else issues
    if not closed_issues.empty:
        closed_issues["time_to_close"] = (closed_issues["closed_at"] - closed_issues["created_at"]).dt.days
        result["avg_time_to_close_issue_days"] = round(closed_issues["time_to_close"].mean(), 1)

    return result


# ---------------------------------------------------------------------------
# Growth (stars / forks)
# ---------------------------------------------------------------------------


def compute_growth(snapshot_df: pd.DataFrame) -> dict[str, Any]:
    result: dict[str, Any] = {"latest": {}}
    if snapshot_df.empty:
        return result

    snap = snapshot_df.copy()
    snap["day"] = snap["snapshot_at"].dt.strftime("%Y-%m-%d")
    daily = snap.sort_values("snapshot_at").groupby(["repo", "day"]).last()

    rows: list[dict[str, Any]] = []
    for repo, group in daily.groupby(level=0):
        history = group.droplevel(0).sort_index()
        latest_row = history.iloc[-1]
        previous_row = history.iloc[-2] if len(history) > 1 else None

        def _delta(field: str) -> int | None:
            if previous_row is None:
                return None
            return int(latest_row.get(field, 0)) - int(previous_row.get(field, 0))

        rows.append({
            "repo": repo,
            "short": _repo_short(repo),
            "stars": int(latest_row.get("stars", 0)),
            "forks": int(latest_row.get("forks", 0)),
            "open_issues": int(latest_row.get("open_issues", 0)),
            "stars_delta": _delta("stars"),
            "forks_delta": _delta("forks"),
            "open_issues_delta": _delta("open_issues"),
        })

    rows.sort(key=lambda row: (-row["stars"], row["repo"]))
    for row in rows:
        result["latest"][row["repo"]] = row
    return result


# ---------------------------------------------------------------------------
# Releases
# ---------------------------------------------------------------------------


def compute_release_status(
    snapshot_df: pd.DataFrame, releases_df: pd.DataFrame, end: datetime
) -> list[dict[str, Any]]:
    """Latest stable release per tracked repo and days since publication."""
    end = pd.Timestamp(end).tz_convert("UTC")

    latest_snapshots: dict[str, Any] = {}
    if not snapshot_df.empty:
        for repo, group in snapshot_df.sort_values("snapshot_at").groupby("repo"):
            latest_snapshots[repo] = group.iloc[-1]

    latest_releases: dict[str, Any] = {}
    if not releases_df.empty and "published_at" in releases_df.columns:
        published = releases_df.dropna(subset=["published_at"]).sort_values("published_at")
        for repo, group in published.groupby("repo"):
            latest_releases[repo] = group.iloc[-1]

    def _text(value: Any) -> str | None:
        return value if isinstance(value, str) and value else None

    rows: list[dict[str, Any]] = []
    for repo_cfg in REPOS:
        repo = repo_cfg.full_name
        snap = latest_snapshots.get(repo)
        tag = _text(snap.get("latest_release_tag")) if snap is not None else None
        name = _text(snap.get("latest_release_name")) if snap is not None else None
        url = _text(snap.get("latest_release_url")) if snap is not None else None
        published_raw = snap.get("latest_release_published_at") if snap is not None else None

        if not tag:
            release = latest_releases.get(repo)
            if release is not None:
                tag = _text(release.get("tag_name"))
                name = _text(release.get("name"))
                url = _text(release.get("url"))
                published_raw = release.get("published_at")

        published_ts = pd.to_datetime(published_raw, utc=True, errors="coerce") if published_raw else None
        days_since = None
        published_str = ""
        if published_ts is not None and not pd.isna(published_ts):
            days_since = max(0, (end - published_ts).days)
            published_str = published_ts.strftime("%Y-%m-%d")

        rows.append({
            "repo": repo,
            "short": repo_cfg.display,
            "tag": tag or "",
            "name": name or "",
            "url": url or "",
            "published": published_str,
            "days_since": days_since,
        })
    return rows


# ---------------------------------------------------------------------------
# Rendering
# ---------------------------------------------------------------------------


def compute_report(
    report_date: datetime,
    frames: dict[str, pd.DataFrame],
    snapshot_df: pd.DataFrame,
    mint_changes: list[str],
) -> dict[str, Any]:
    """Everything the HTML report and report.json are written from."""
    start = default_start_date(report_date)
    momentum = compute_momentum(frames, report_date)
    aging = compute_aging(frames, report_date)
    growth = compute_growth(snapshot_df)
    release_status = compute_release_status(
        snapshot_df, frames.get("releases", pd.DataFrame()), report_date
    )

    repo_options = [
        {
            "full_name": r.full_name,
            "display": r.display,
            "event_total": momentum["by_repo"].get(r.full_name, {}).get("event_total", 0),
        }
        for r in REPOS
    ]
    repo_options.sort(key=lambda option: (-option["event_total"], option["display"].lower()))
    all_event_total = sum(
        len(momentum["combined"].get(name, []))
        for name in ("new_issues", "opened_prs", "merged_prs", "closed_issues", "releases", "prs_reviewed")
    )

    return {
        "report_date": report_date,
        "start_date": start,
        "repos": [{"full_name": r.full_name, "display": r.display} for r in REPOS],
        "repo_options": repo_options,
        "all_event_total": all_event_total,
        "stale_days": STALE_AFTER_DAYS,
        "momentum": momentum,
        "aging": aging,
        "growth": growth,
        "release_status": release_status,
        "mint_changes": mint_changes,
    }


def render_report(context: dict[str, Any]) -> str:
    env = Environment(
        loader=FileSystemLoader(TEMPLATE_DIR),
        autoescape=select_autoescape(["html", "xml"]),
    )
    env.globals["repo_url"] = repo_web_url
    env.globals["person_url"] = person_web_url
    return env.get_template("report.html").render(context)


# The query and hash travel along, so links such as #assigned keep working.
REDIRECT_PAGE = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>Cashu War Room has moved</title>
  <link rel="canonical" href="{SITE_URL}">
  <script>location.replace("{SITE_URL}" + location.search + location.hash);</script>
  <meta http-equiv="refresh" content="0; url={SITE_URL}">
</head>
<body>
  <p>Cashu War Room has moved to <a href="{SITE_URL}">{SITE_URL.removeprefix("https://")}</a>.</p>
</body>
</html>
"""


def save_report(html: str, date: datetime | None = None) -> Path:
    """Write the dated report, and send visitors of the index to jakedat.com."""
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    date = date or today()
    dated = REPORT_DIR / f"cashu-war-room-{date.strftime('%Y-%m-%d')}.html"
    latest = REPORT_DIR / "index.html"
    dated.write_text(html, encoding="utf-8")
    latest.write_text(REDIRECT_PAGE, encoding="utf-8")
    return dated


def prune_reports(report_date: datetime, retention_days: int = REPORT_RETENTION_DAYS) -> list[Path]:
    """Delete dated reports older than `retention_days`; index.html is kept."""
    cutoff = (report_date - timedelta(days=retention_days)).date()
    removed: list[Path] = []
    for path in REPORT_DIR.glob("cashu-war-room-*.html"):
        try:
            file_date = datetime.strptime(path.stem.removeprefix("cashu-war-room-"), "%Y-%m-%d").date()
        except ValueError:
            continue
        if file_date < cutoff:
            path.unlink()
            removed.append(path)
    return removed


def default_start_date(end: datetime) -> datetime:
    return end - timedelta(days=7)
