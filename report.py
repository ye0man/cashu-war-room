"""Main entry point: fetch data and generate the Cashu War Room report."""
from __future__ import annotations

import argparse
import logging
import random
import sys
from datetime import datetime, timedelta, timezone

from config import (
    DATA_RETENTION_DAYS,
    MINT_SNAPSHOT_DIR,
    REPORT_RETENTION_DAYS,
    REPOS,
    default_start_date,
    github_token,
    today,
)
from data_store import DataStore
from forgejo_client import ForgejoClient
from github_client import GitHubClient
from mint_tracker import (
    fetch_mint_directory,
    load_snapshot,
    save_snapshot,
    summarize_changes,
)
from report_generator import (
    compute_report,
    load_dataframes,
    load_repo_snapshots,
    prune_reports,
    render_report,
    save_report,
)
from report_json import save_report_json

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate the Cashu War Room report")
    parser.add_argument("--date", type=str, help="Report date as YYYY-MM-DD (default today)")
    parser.add_argument("--sample", action="store_true", help="Generate sample data and report instead of fetching GitHub")
    parser.add_argument("--no-fetch", action="store_true", help="Skip GitHub fetch; use existing local data")
    parser.add_argument("--force-refresh", action="store_true", help="Refetch all data instead of incremental")
    return parser.parse_args()


def _parse_date(date_str: str | None) -> datetime:
    if date_str:
        return datetime.strptime(date_str, "%Y-%m-%d").replace(tzinfo=timezone.utc)
    return today()


def _parse_iso(value: str | None) -> datetime | None:
    if not value:
        return None
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None
    return parsed if parsed.tzinfo else parsed.replace(tzinfo=timezone.utc)


def _generate_sample_data(store: DataStore, end: datetime) -> None:
    """Create plausible sample data so the report can be tested without a token."""
    random.seed(42)
    start = default_start_date(end)
    contributors = ["alice", "bob", "carol", "dave", "eve", "frank", "dependabot[bot]"]
    for repo in REPOS:
        commits = []
        for _ in range(random.randint(50, 200)):
            ts = start + timedelta(seconds=random.randint(0, int((end - start).total_seconds())))
            author = random.choice(contributors)
            commits.append({
                "id": f"{repo.full_name}-{_}",
                "repo": repo.full_name,
                "sha": f"sha{random.randint(100000,999999)}",
                "message": f"Sample commit by {author}",
                "authored_at": ts.isoformat(),
                "committed_at": ts.isoformat(),
                "author_login": author,
                "committer_login": author,
                "additions": random.randint(1, 500),
                "deletions": random.randint(0, 200),
                "changed_files": random.randint(1, 10),
                "associated_merged_pr_numbers": [],
                "url": f"https://github.com/{repo.full_name}/commit/sample",
            })
        store.append_records(repo.full_name, "commits", commits, id_field="id")

        issues = []
        for i in range(random.randint(10, 40)):
            created = start + timedelta(seconds=random.randint(0, int((end - start).total_seconds())))
            closed = created + timedelta(days=random.randint(0, 30)) if random.random() < 0.6 else None
            author = random.choice(contributors)
            issues.append({
                "id": f"issue-{repo.full_name}-{i}",
                "repo": repo.full_name,
                "number": i,
                "title": f"Sample issue {i} in {repo.name}",
                "state": "CLOSED" if closed else "OPEN",
                "created_at": created.isoformat(),
                "closed_at": closed.isoformat() if closed else None,
                "updated_at": (closed or created).isoformat(),
                "author_login": author,
                "assignee_logins": random.sample(contributors, k=random.randint(0, 2)),
                "labels": random.sample(["bug", "enhancement", "NUT", "help wanted"], k=random.randint(0, 2)),
                "comments_count": random.randint(0, 5),
                "url": f"https://github.com/{repo.full_name}/issues/{i}",
                "linked_pull_requests": [],
                "assignment_events": [],
            })
        store.append_records(repo.full_name, "issues", issues, id_field="id")

        prs = []
        for i in range(random.randint(10, 40)):
            created = start + timedelta(seconds=random.randint(0, int((end - start).total_seconds())))
            merged = created + timedelta(days=random.randint(0, 14)) if random.random() < 0.5 else None
            author = random.choice(contributors)
            assignees = random.sample(contributors, k=random.randint(0, 2))
            reviewers = random.sample(
                [c for c in contributors if c != author and not c.endswith("[bot]")],
                k=random.randint(0, 2),
            )
            prs.append({
                "id": f"pr-{repo.full_name}-{i}",
                "repo": repo.full_name,
                "number": i,
                "title": f"Sample PR {i} in {repo.name}",
                "state": "MERGED" if merged else ("CLOSED" if random.random() < 0.3 else "OPEN"),
                "created_at": created.isoformat(),
                "merged_at": merged.isoformat() if merged else None,
                "closed_at": None,
                "updated_at": (merged or created).isoformat(),
                "author_login": author,
                "merged_by_login": random.choice(contributors) if merged else None,
                "assignee_logins": assignees,
                "review_request_logins": reviewers,
                "labels": random.sample(["bug", "enhancement", "NUT"], k=random.randint(0, 2)),
                "additions": random.randint(1, 300),
                "deletions": random.randint(0, 100),
                "changed_files": random.randint(1, 8),
                "comments_count": random.randint(0, 8),
                "reviews_count": random.randint(0, 4),
                "review_threads_count": random.randint(0, 3),
                "url": f"https://github.com/{repo.full_name}/pull/{i}",
                "assignment_events": [
                    {"assignee_login": a, "assigned_at": created.isoformat()} for a in assignees
                ],
                "review_request_events": [
                    {"reviewer_login": r, "requested_at": created.isoformat()} for r in reviewers
                ],
                "recent_commits": [
                    {"author_login": author, "committed_at": created.isoformat()}
                ],
            })
        store.append_records(repo.full_name, "pull_requests", prs, id_field="id")

        merged_pr_numbers = [
            p["number"] for p in prs
            if p["merged_at"] and start <= datetime.fromisoformat(p["merged_at"]) < end
        ]
        if merged_pr_numbers:
            for commit in commits:
                if random.random() < 0.5:
                    commit["associated_merged_pr_numbers"] = [random.choice(merged_pr_numbers)]
            store.append_records(repo.full_name, "commits", commits, id_field="id")

        reviews = []
        for i in range(random.randint(5, 20)):
            ts = start + timedelta(seconds=random.randint(0, int((end - start).total_seconds())))
            pr = random.choice(prs)
            author = pr["author_login"] if i % 5 == 0 else random.choice(contributors)
            reviews.append({
                "id": f"review-{repo.full_name}-{i}",
                "repo": repo.full_name,
                "pr_number": pr["number"],
                "author_login": author,
                "state": random.choice(["APPROVED", "COMMENTED", "CHANGES_REQUESTED"]),
                "submitted_at": ts.isoformat(),
                "url": f"https://github.com/{repo.full_name}/pull/{pr['number']}#review",
            })
        store.append_records(repo.full_name, "pr_reviews", reviews, id_field="id")

        review_comments = []
        for i in range(random.randint(5, 25)):
            ts = start + timedelta(seconds=random.randint(0, int((end - start).total_seconds())))
            pr = random.choice(prs)
            author = pr["author_login"] if i % 6 == 0 else random.choice(contributors)
            review_comments.append({
                "id": f"rc-{repo.full_name}-{i}",
                "repo": repo.full_name,
                "pr_number": pr["number"],
                "review_id": None,
                "author_login": author,
                "created_at": ts.isoformat(),
                "updated_at": ts.isoformat(),
                "url": f"https://github.com/{repo.full_name}/pull/{pr['number']}#discussion_r{i}",
            })
        store.append_records(repo.full_name, "pr_review_comments", review_comments, id_field="id")

        issue_comments = []
        for i in range(random.randint(5, 30)):
            ts = start + timedelta(seconds=random.randint(0, int((end - start).total_seconds())))
            issue_comments.append({
                "id": f"ic-{repo.full_name}-{i}",
                "repo": repo.full_name,
                "issue_number": random.randint(1, len(issues)),
                "author_login": random.choice(contributors),
                "created_at": ts.isoformat(),
                "updated_at": ts.isoformat(),
                "body": "Sample comment",
                "url": f"https://github.com/{repo.full_name}/issues/{i}#issuecomment",
            })
        store.append_records(repo.full_name, "issue_comments", issue_comments, id_field="id")

        releases = []
        for i in range(random.randint(0, 4)):
            ts = start + timedelta(seconds=random.randint(0, int((end - start).total_seconds())))
            releases.append({
                "id": f"rel-{repo.full_name}-{i}",
                "repo": repo.full_name,
                "tag_name": f"v0.{random.randint(1,20)}.{random.randint(0,5)}",
                "name": f"Release {i}",
                "published_at": ts.isoformat(),
                "author_login": random.choice(contributors),
                "prerelease": random.random() < 0.2,
                "url": f"https://github.com/{repo.full_name}/releases/tag/v0.0.{i}",
            })
        store.append_records(repo.full_name, "releases", releases, id_field="id")

        latest_release = max(releases, key=lambda release: release["published_at"]) if releases else None
        snapshot = {
            "id": repo.full_name,
            "repo": repo.full_name,
            "snapshot_at": end.isoformat(),
            "stars": random.randint(20, 600),
            "forks": random.randint(5, 150),
            "open_issues": len(issues) // 2,
            "watchers": random.randint(10, 300),
            "pushed_at": end.isoformat(),
            "default_branch": "main",
            "latest_release_tag": latest_release["tag_name"] if latest_release else None,
            "latest_release_name": latest_release["name"] if latest_release else None,
            "latest_release_published_at": latest_release["published_at"] if latest_release else None,
            "latest_release_url": latest_release["url"] if latest_release else None,
        }
        store.append_records(repo.full_name, "repo_snapshots", [snapshot], id_field="id")

    logger.info("Generated sample data for %d repos", len(REPOS))


def _client_for(
    repo, github_client: GitHubClient, forgejo_clients: dict[str, ForgejoClient]
) -> GitHubClient | ForgejoClient:
    if repo.is_forgejo:
        client = forgejo_clients.get(repo.host)
        if client is None:
            client = ForgejoClient(repo.host)
            forgejo_clients[repo.host] = client
        return client
    return github_client


def _fetch_data(
    github_client: GitHubClient,
    forgejo_clients: dict[str, ForgejoClient],
    store: DataStore,
    end: datetime,
    force: bool,
) -> None:
    start = default_start_date(end)
    retention_start = end - timedelta(days=DATA_RETENTION_DAYS)
    for repo in REPOS:
        logger.info("Fetching %s (%s)", repo.full_name, repo.host)
        client = _client_for(repo, github_client, forgejo_clients)
        try:
            # Commits touched in the window
            since_commits = start if force else (store.get_max_datetime(repo.full_name, "commits", "committed_at") or start)
            if not force:
                stored_commits = store.load_records(repo.full_name, "commits")
                needs_backfill = any(
                    "associated_merged_pr_numbers" not in commit
                    and (ts := _parse_iso(commit.get("committed_at"))) is not None
                    and ts >= start
                    for commit in stored_commits
                )
                if needs_backfill:
                    logger.info("  backfilling commit/PR associations for the lookback window")
                    since_commits = start
            commits = client.fetch_commits(repo.owner, repo.name, since=since_commits)
            store.append_records(repo.full_name, "commits", commits, id_field="id")
            logger.info("  commits: %d", len(commits))

            # Issues: recently-updated (for momentum) plus the full open snapshot
            since_issues = start if force else (store.get_max_datetime(repo.full_name, "issues", "updated_at") or start)
            issues = client.fetch_issues(repo.owner, repo.name, since=since_issues)
            open_issues = client.fetch_issues(
                repo.owner, repo.name, since=None, states=["OPEN"], include_events=True,
            )
            store.append_records(repo.full_name, "issues", issues + open_issues, id_field="id")
            logger.info("  issues: %d recent, %d open", len(issues), len(open_issues))
            store.prune_records(
                repo.full_name, "issues", retention_start,
                ["created_at", "closed_at", "updated_at"], keep_open=True,
            )

            # Pull requests: recently-updated plus the full open snapshot
            since_prs = start if force else (store.get_max_datetime(repo.full_name, "pull_requests", "updated_at") or start)
            prs = client.fetch_pull_requests(repo.owner, repo.name, since=since_prs)
            open_prs = client.fetch_pull_requests(
                repo.owner, repo.name, since=None, states=["OPEN"],
                include_events=True, include_commits=True,
            )
            store.append_records(repo.full_name, "pull_requests", prs + open_prs, id_field="id")
            logger.info("  pull requests: %d recent, %d open", len(prs), len(open_prs))
            store.prune_records(
                repo.full_name, "pull_requests", retention_start,
                ["created_at", "merged_at", "closed_at", "updated_at"], keep_open=True,
            )

            # Issue comments (also PR conversation comments). Keep the whole
            # staleness window so old-but-relevant activity is visible.
            issue_comments = client.fetch_issue_comments(repo.owner, repo.name, since=retention_start)
            store.append_records(repo.full_name, "issue_comments", issue_comments, id_field="id")
            logger.info("  issue comments: %d", len(issue_comments))
            store.prune_records(repo.full_name, "issue_comments", retention_start, ["created_at"])

            # Releases
            releases = client.fetch_releases(repo.owner, repo.name, since=start)
            store.append_records(repo.full_name, "releases", releases, id_field="id")
            logger.info("  releases: %d", len(releases))
            store.prune_records(repo.full_name, "releases", start, ["published_at"])

            # PR reviews and review comments for PRs touched in this run
            touched_prs = {p["number"]: p for p in (prs + open_prs)}
            for pr_number in touched_prs:
                reviews = client.fetch_pr_reviews(repo.owner, repo.name, pr_number)
                store.append_records(repo.full_name, "pr_reviews", reviews, id_field="id")
                review_comments = client.fetch_pr_review_comments(
                    repo.owner, repo.name, pr_number, since=retention_start,
                )
                store.append_records(repo.full_name, "pr_review_comments", review_comments, id_field="id")
            store.prune_records(repo.full_name, "pr_reviews", retention_start, ["submitted_at"])
            store.prune_records(repo.full_name, "pr_review_comments", retention_start, ["created_at"])

            # Snapshot
            snapshot = client.fetch_repo_snapshot(repo.owner, repo.name)
            store.append_records(repo.full_name, "repo_snapshots", [snapshot], id_field="id")
        except Exception as exc:
            logger.error("Failed to fetch %s: %s", repo.full_name, exc, exc_info=True)
            logger.error("If this is a permission error, check the token used for %s.", repo.host)


def _fetch_mint_updates() -> list[str]:
    current = fetch_mint_directory()
    save_snapshot(current)
    all_paths = sorted(MINT_SNAPSHOT_DIR.glob("*_mints.json"), reverse=True)
    # After saving, the first path is today's snapshot; compare against the previous one.
    previous_path = all_paths[1] if len(all_paths) > 1 else None
    if not previous_path:
        return ["No previous mint snapshot available for comparison."]
    previous = load_snapshot(previous_path)
    changes = summarize_changes(current, previous)
    if not changes:
        return ["No updates to any tracked mints since the last snapshot."]
    return changes


def main() -> int:
    args = _parse_args()
    report_date = _parse_date(args.date)
    store = DataStore()

    if args.sample:
        _generate_sample_data(store, report_date)
        mint_changes = ["Sample mint update: no real data fetched."]
    else:
        token = github_token()
        if not token and not args.no_fetch:
            logger.error("GH_TOKEN is required to fetch GitHub data. Set it as an environment variable.")
            logger.error("Run with --sample to test report generation without a token.")
            return 1

        client = GitHubClient(token)
        forgejo_clients: dict[str, ForgejoClient] = {}
        if not args.no_fetch:
            _fetch_data(client, forgejo_clients, store, report_date, args.force_refresh)
        else:
            logger.info("Skipping GitHub fetch; using existing local data.")

        mint_changes = _fetch_mint_updates()

    frames = load_dataframes(store)
    snapshot_df = load_repo_snapshots(store)
    context = compute_report(report_date, frames, snapshot_df, mint_changes)
    report_path = save_report(render_report(context), report_date)
    logger.info("Report saved to %s", report_path)

    removed = prune_reports(report_date)
    if removed:
        logger.info("Pruned %d report(s) older than %d days", len(removed), REPORT_RETENTION_DAYS)

    logger.info("Report data saved to %s", save_report_json(context))
    return 0


if __name__ == "__main__":
    sys.exit(main())
