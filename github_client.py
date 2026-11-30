"""GitHub API client combining GraphQL for bulk data and REST for edge cases."""
from __future__ import annotations

import json
import logging
import time
from datetime import datetime, timezone
from typing import Any

import requests

from config import github_token

logger = logging.getLogger(__name__)

GITHUB_GRAPHQL_URL = "https://api.github.com/graphql"
GITHUB_REST_URL = "https://api.github.com"


class GitHubClient:
    def __init__(self, token: str | None = None) -> None:
        self.token = token or github_token()
        if not self.token:
            logger.warning("No GH_TOKEN provided; GraphQL will fail and REST rate limits are low.")
        self.session = requests.Session()
        self.session.headers.update({
            "Accept": "application/vnd.github+json",
            "X-GitHub-Api-Version": "2022-11-28",
        })
        if self.token:
            self.session.headers["Authorization"] = f"Bearer {self.token}"

    def _graphql(self, query: str, variables: dict[str, Any] | None = None) -> dict[str, Any]:
        payload: dict[str, Any] = {"query": query}
        if variables:
            payload["variables"] = variables
        resp = self.session.post(GITHUB_GRAPHQL_URL, json=payload)
        for attempt in range(3):
            if resp.status_code not in {502, 503, 504}:
                break
            wait = 2 ** attempt
            logger.warning("GitHub GraphQL returned %d; retrying in %ds", resp.status_code, wait)
            time.sleep(wait)
            resp = self.session.post(GITHUB_GRAPHQL_URL, json=payload)
        if resp.status_code == 401:
            raise PermissionError("GitHub GraphQL request unauthorized. Check GH_TOKEN.")
        if resp.status_code == 403:
            # Rate limit or abuse
            reset_at = int(resp.headers.get("x-ratelimit-reset", time.time() + 60))
            wait = max(1, reset_at - int(time.time()) + 1)
            logger.warning("GitHub rate limit hit; sleeping %ds", wait)
            time.sleep(wait)
            resp = self.session.post(GITHUB_GRAPHQL_URL, json=payload)
        resp.raise_for_status()
        data = resp.json()
        if "errors" in data:
            logger.error("GraphQL errors: %s", data["errors"])
            raise RuntimeError(f"GraphQL errors: {data['errors']}")
        return data.get("data", {})

    def _rest_get(self, path: str, params: dict[str, Any] | None = None) -> Any:
        url = path if path.startswith("http") else f"{GITHUB_REST_URL}{path}"
        while True:
            resp = self.session.get(url, params=params)
            if resp.status_code == 403 and resp.headers.get("x-ratelimit-remaining") == "0":
                reset_at = int(resp.headers.get("x-ratelimit-reset", time.time() + 60))
                wait = max(1, reset_at - int(time.time()) + 1)
                logger.warning("REST rate limit hit; sleeping %ds", wait)
                time.sleep(wait)
                continue
            resp.raise_for_status()
            return resp.json()

    def _rest_paginate(
        self, path: str, params: dict[str, Any] | None = None, per_page: int = 100
    ) -> list[dict[str, Any]]:
        params = dict(params or {})
        params["per_page"] = per_page
        params["page"] = 1
        results: list[dict[str, Any]] = []
        while True:
            page = self._rest_get(path, params)
            if not isinstance(page, list):
                break
            results.extend(page)
            if len(page) < per_page:
                break
            params["page"] += 1
        return results

    @staticmethod
    def _iso(dt: datetime) -> str:
        return dt.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    @staticmethod
    def _login(data: dict[str, Any] | None, *keys: str) -> str | None:
        """Safely extract a nested string value (e.g. login) from a possibly-null dict."""
        current: Any = data
        for key in keys:
            if not isinstance(current, dict):
                return None
            current = current.get(key)
        return current if isinstance(current, str) else None

    # ------------------------------------------------------------------
    # GraphQL paginated fetchers
    # ------------------------------------------------------------------

    def fetch_commits(self, owner: str, name: str, since: datetime) -> list[dict[str, Any]]:
        query = """
        query($owner: String!, $name: String!, $since: GitTimestamp!, $after: String) {
          repository(owner: $owner, name: $name) {
            defaultBranchRef {
              target {
                ... on Commit {
                  history(since: $since, after: $after, first: 100) {
                    pageInfo { hasNextPage endCursor }
                    nodes {
                      oid
                      message
                      authoredDate
                      committedDate
                      author { user { login } }
                      committer { user { login } }
                      additions
                      deletions
                      changedFiles
                      associatedPullRequests(first: 10) {
                        nodes { number state }
                      }
                    }
                  }
                }
              }
            }
          }
        }
        """
        records: list[dict[str, Any]] = []
        after: str | None = None
        while True:
            data = self._graphql(query, {"owner": owner, "name": name, "since": self._iso(since), "after": after})
            history = data.get("repository", {}).get("defaultBranchRef", {}).get("target", {}).get("history", {})
            for node in history.get("nodes", []):
                associated = (node.get("associatedPullRequests") or {}).get("nodes") or []
                records.append({
                    "id": node["oid"],
                    "repo": f"{owner}/{name}",
                    "sha": node["oid"],
                    "message": node["message"],
                    "authored_at": node["authoredDate"],
                    "committed_at": node["committedDate"],
                    "author_login": self._login(node.get("author"), "user", "login"),
                    "committer_login": self._login(node.get("committer"), "user", "login"),
                    "additions": node.get("additions", 0),
                    "deletions": node.get("deletions", 0),
                    "changed_files": node.get("changedFiles", 0),
                    "associated_merged_pr_numbers": [
                        p["number"] for p in associated if p.get("state") == "MERGED"
                    ],
                    "url": f"https://github.com/{owner}/{name}/commit/{node['oid']}",
                })
            page_info = history.get("pageInfo", {})
            if not page_info.get("hasNextPage"):
                break
            after = page_info.get("endCursor")
        return records

    def fetch_issues(
        self, owner: str, name: str, since: datetime | None = None,
        states: list[str] | None = None, include_events: bool = False,
    ) -> list[dict[str, Any]]:
        """Fetch issues, optionally updating since `since`.

        When `since` is None the full set for `states` is returned (used to
        capture the current open snapshot); otherwise only issues updated at or
        after `since` are returned, oldest pages stopping at the cutoff.

        `include_events` adds assignment history and linked closing PRs, which
        the staleness calculation needs for currently-open issues.
        """
        states = states or ["OPEN", "CLOSED"]
        state_list = ", ".join(states)
        timeline_block = """
                timelineItems(last: 50, itemTypes: [ASSIGNED_EVENT]) {
                  nodes {
                    ... on AssignedEvent {
                      createdAt
                      assignee {
                        ... on User { login }
                        ... on Bot { login }
                        ... on Mannequin { login }
                      }
                    }
                  }
                }
        """ if include_events else ""
        linked_block = """
                closedByPullRequestsReferences(first: 20, includeClosedPrs: true) {
                  nodes { number state updatedAt mergedAt closedAt }
                }
        """ if include_events else ""
        query = f"""
        query($owner: String!, $name: String!, $after: String) {{
          repository(owner: $owner, name: $name) {{
            issues(first: 100, after: $after, orderBy: {{field: UPDATED_AT, direction: DESC}},
                   states: [{state_list}]) {{
              pageInfo {{ hasNextPage endCursor }}
              nodes {{
                id
                number
                title
                state
                createdAt
                closedAt
                updatedAt
                author {{ login }}
                assignees(first: 10) {{ nodes {{ login }} }}
                labels(first: 20) {{ nodes {{ name }} }}
                comments(first: 1) {{ totalCount }}
                url
                {timeline_block}
                {linked_block}
              }}
            }}
          }}
        }}
        """
        records: list[dict[str, Any]] = []
        after: str | None = None
        cutoff = since.astimezone(timezone.utc) if since else None
        while True:
            data = self._graphql(query, {"owner": owner, "name": name, "after": after})
            issues = data.get("repository", {}).get("issues", {})
            for node in issues.get("nodes", []):
                if cutoff is not None:
                    updated = datetime.fromisoformat(node["updatedAt"].replace("Z", "+00:00"))
                    if updated < cutoff:
                        return records
                assignment_events = []
                for event in (node.get("timelineItems") or {}).get("nodes") or []:
                    if not event:
                        continue
                    assignee = (event.get("assignee") or {}).get("login")
                    if assignee and event.get("createdAt"):
                        assignment_events.append({
                            "assignee_login": assignee,
                            "assigned_at": event["createdAt"],
                        })
                linked_pull_requests = []
                for pr in (node.get("closedByPullRequestsReferences") or {}).get("nodes") or []:
                    if not pr:
                        continue
                    linked_pull_requests.append({
                        "number": pr.get("number"),
                        "state": pr.get("state"),
                        "updated_at": pr.get("updatedAt"),
                        "merged_at": pr.get("mergedAt"),
                        "closed_at": pr.get("closedAt"),
                    })
                records.append({
                    "id": node["id"],
                    "repo": f"{owner}/{name}",
                    "number": node["number"],
                    "title": node["title"],
                    "state": node["state"],
                    "created_at": node["createdAt"],
                    "closed_at": node.get("closedAt"),
                    "updated_at": node["updatedAt"],
                    "author_login": self._login(node.get("author"), "login"),
                    "assignee_logins": [a["login"] for a in node.get("assignees", {}).get("nodes", [])],
                    "labels": [l["name"] for l in node.get("labels", {}).get("nodes", [])],
                    "comments_count": node.get("comments", {}).get("totalCount", 0),
                    "url": node["url"],
                    "linked_pull_requests": linked_pull_requests,
                    "assignment_events": assignment_events,
                })
            page_info = issues.get("pageInfo", {})
            if not page_info.get("hasNextPage"):
                break
            after = page_info.get("endCursor")
        return records

    def fetch_pull_requests(
        self, owner: str, name: str, since: datetime | None = None,
        states: list[str] | None = None, include_events: bool = False,
        include_commits: bool = False,
    ) -> list[dict[str, Any]]:
        """Fetch pull requests, optionally updated since `since`.

        When `since` is None the full set for `states` is returned (used to
        capture the current open snapshot).

        `include_events` adds assignment/review-request history and
        `include_commits` adds recent PR-branch commits, both used by the
        staleness calculation for currently-open PRs.
        """
        states = states or ["OPEN", "CLOSED", "MERGED"]
        state_list = ", ".join(states)
        timeline_block = """
                timelineItems(last: 50, itemTypes: [ASSIGNED_EVENT, REVIEW_REQUESTED_EVENT]) {
                  nodes {
                    __typename
                    ... on AssignedEvent {
                      createdAt
                      assignee {
                        ... on User { login }
                        ... on Bot { login }
                        ... on Mannequin { login }
                      }
                    }
                    ... on ReviewRequestedEvent {
                      createdAt
                      requestedReviewer {
                        ... on User { login }
                        ... on Bot { login }
                        ... on Mannequin { login }
                      }
                    }
                  }
                }
        """ if include_events else ""
        commits_block = """
                commits(last: 30) {
                  nodes {
                    commit {
                      committedDate
                      author { user { login } }
                    }
                  }
                }
        """ if include_commits else ""
        query = f"""
        query($owner: String!, $name: String!, $after: String) {{
          repository(owner: $owner, name: $name) {{
            pullRequests(first: 100, after: $after, orderBy: {{field: UPDATED_AT, direction: DESC}},
                         states: [{state_list}]) {{
              pageInfo {{ hasNextPage endCursor }}
              nodes {{
                id
                number
                title
                state
                createdAt
                mergedAt
                closedAt
                updatedAt
                author {{ login }}
                mergedBy {{ login }}
                assignees(first: 10) {{ nodes {{ login }} }}
                reviewRequests(first: 20) {{
                  nodes {{
                    requestedReviewer {{
                      __typename
                      ... on User {{ login }}
                      ... on Mannequin {{ login }}
                      ... on Team {{ name }}
                    }}
                  }}
                }}
                labels(first: 20) {{ nodes {{ name }} }}
                additions
                deletions
                changedFiles
                comments(first: 1) {{ totalCount }}
                reviews(first: 1) {{ totalCount }}
                reviewThreads(first: 1) {{ totalCount }}
                url
                {timeline_block}
                {commits_block}
              }}
            }}
          }}
        }}
        """
        records: list[dict[str, Any]] = []
        after: str | None = None
        cutoff = since.astimezone(timezone.utc) if since else None
        while True:
            data = self._graphql(query, {"owner": owner, "name": name, "after": after})
            prs = data.get("repository", {}).get("pullRequests", {})
            for node in prs.get("nodes", []):
                if cutoff is not None:
                    updated = datetime.fromisoformat(node["updatedAt"].replace("Z", "+00:00"))
                    if updated < cutoff:
                        return records
                requested_reviewers = (node.get("reviewRequests") or {}).get("nodes") or []
                review_request_logins = []
                review_request_teams = []
                for requested in requested_reviewers:
                    reviewer = requested.get("requestedReviewer") or {}
                    if reviewer.get("__typename") == "Team":
                        if reviewer.get("name"):
                            review_request_teams.append(reviewer["name"])
                    elif reviewer.get("login"):
                        review_request_logins.append(reviewer["login"])
                assignment_events = []
                review_request_events = []
                for event in (node.get("timelineItems") or {}).get("nodes") or []:
                    if not event:
                        continue
                    if event.get("__typename") == "AssignedEvent":
                        assignee = (event.get("assignee") or {}).get("login")
                        if assignee and event.get("createdAt"):
                            assignment_events.append({
                                "assignee_login": assignee,
                                "assigned_at": event["createdAt"],
                            })
                    elif event.get("__typename") == "ReviewRequestedEvent":
                        reviewer = (event.get("requestedReviewer") or {}).get("login")
                        if reviewer and event.get("createdAt"):
                            review_request_events.append({
                                "reviewer_login": reviewer,
                                "requested_at": event["createdAt"],
                            })
                recent_commits = []
                for pull_commit in (node.get("commits") or {}).get("nodes") or []:
                    commit = (pull_commit or {}).get("commit") or {}
                    login = ((commit.get("author") or {}).get("user") or {}).get("login")
                    committed_at = commit.get("committedDate")
                    if login and committed_at:
                        recent_commits.append({
                            "author_login": login,
                            "committed_at": committed_at,
                        })
                records.append({
                    "id": node["id"],
                    "repo": f"{owner}/{name}",
                    "number": node["number"],
                    "title": node["title"],
                    "state": node["state"],
                    "created_at": node["createdAt"],
                    "merged_at": node.get("mergedAt"),
                    "closed_at": node.get("closedAt"),
                    "updated_at": node["updatedAt"],
                    "author_login": self._login(node.get("author"), "login"),
                    "merged_by_login": self._login(node.get("mergedBy"), "login"),
                    "assignee_logins": [a["login"] for a in node.get("assignees", {}).get("nodes", [])],
                    "review_request_logins": review_request_logins,
                    "review_request_teams": review_request_teams,
                    "labels": [l["name"] for l in node.get("labels", {}).get("nodes", [])],
                    "additions": node.get("additions", 0),
                    "deletions": node.get("deletions", 0),
                    "changed_files": node.get("changedFiles", 0),
                    "comments_count": node.get("comments", {}).get("totalCount", 0),
                    "reviews_count": node.get("reviews", {}).get("totalCount", 0),
                    "review_threads_count": node.get("reviewThreads", {}).get("totalCount", 0),
                    "url": node["url"],
                    "assignment_events": assignment_events,
                    "review_request_events": review_request_events,
                    "recent_commits": recent_commits,
                })
            page_info = prs.get("pageInfo", {})
            if not page_info.get("hasNextPage"):
                break
            after = page_info.get("endCursor")
        return records

    # ------------------------------------------------------------------
    # REST fetchers for data GraphQL makes awkward
    # ------------------------------------------------------------------

    def fetch_issue_comments(self, owner: str, name: str, since: datetime) -> list[dict[str, Any]]:
        path = f"/repos/{owner}/{name}/issues/comments"
        params = {"since": self._iso(since), "per_page": 100}
        comments = self._rest_paginate(path, params)
        return [
            {
                "id": str(c["id"]),
                "repo": f"{owner}/{name}",
                "issue_number": c.get("issue_url", "").split("/")[-1],
                "author_login": self._login(c.get("user"), "login"),
                "created_at": c["created_at"],
                "updated_at": c["updated_at"],
                "body": c.get("body", ""),
                "url": c["html_url"],
            }
            for c in comments
        ]

    def fetch_pr_reviews(self, owner: str, name: str, pr_number: int) -> list[dict[str, Any]]:
        path = f"/repos/{owner}/{name}/pulls/{pr_number}/reviews"
        reviews = self._rest_paginate(path)
        return [
            {
                "id": str(r["id"]),
                "repo": f"{owner}/{name}",
                "pr_number": pr_number,
                "author_login": self._login(r.get("user"), "login"),
                "state": r.get("state"),
                "submitted_at": r.get("submitted_at"),
                "url": r.get("html_url"),
            }
            for r in reviews
        ]

    def fetch_pr_review_comments(
        self, owner: str, name: str, pr_number: int, since: datetime | None = None
    ) -> list[dict[str, Any]]:
        path = f"/repos/{owner}/{name}/pulls/{pr_number}/comments"
        params: dict[str, Any] = {"per_page": 100}
        if since:
            params["since"] = self._iso(since)
        comments = self._rest_paginate(path, params)
        return [
            {
                "id": str(c["id"]),
                "repo": f"{owner}/{name}",
                "pr_number": pr_number,
                "review_id": c.get("pull_request_review_id"),
                "author_login": self._login(c.get("user"), "login"),
                "created_at": c["created_at"],
                "updated_at": c["updated_at"],
                "url": c["html_url"],
            }
            for c in comments
        ]

    def fetch_releases(self, owner: str, name: str, since: datetime) -> list[dict[str, Any]]:
        path = f"/repos/{owner}/{name}/releases"
        releases = self._rest_paginate(path)
        records = []
        for r in releases:
            published = r.get("published_at")
            if not published:
                continue
            published_dt = datetime.fromisoformat(published.replace("Z", "+00:00"))
            if published_dt < since.astimezone(timezone.utc):
                continue
            records.append({
                "id": str(r["id"]),
                "repo": f"{owner}/{name}",
                "tag_name": r.get("tag_name"),
                "name": r.get("name"),
                "published_at": published,
                "author_login": self._login(r.get("author"), "login"),
                "prerelease": r.get("prerelease", False),
                "url": r.get("html_url"),
            })
        return records

    def fetch_latest_release(self, owner: str, name: str) -> dict[str, Any] | None:
        """Return the latest stable release, or None when the repo has none."""
        path = f"/repos/{owner}/{name}/releases/latest"
        try:
            data = self._rest_get(path)
        except requests.HTTPError as exc:
            if exc.response is not None and exc.response.status_code == 404:
                return None
            raise
        if not isinstance(data, dict):
            return None
        return {
            "tag_name": data.get("tag_name"),
            "name": data.get("name"),
            "published_at": data.get("published_at"),
            "url": data.get("html_url"),
            "prerelease": data.get("prerelease", False),
        }

    def fetch_repo_snapshot(self, owner: str, name: str) -> dict[str, Any]:
        path = f"/repos/{owner}/{name}"
        data = self._rest_get(path)
        latest_release = self.fetch_latest_release(owner, name)
        snapshot_at = datetime.now(timezone.utc)
        return {
            "id": f"{owner}/{name}@{snapshot_at.strftime('%Y-%m-%d')}",
            "repo": f"{owner}/{name}",
            "snapshot_at": snapshot_at.isoformat(),
            "stars": data.get("stargazers_count", 0),
            "forks": data.get("forks_count", 0),
            "open_issues": data.get("open_issues_count", 0),
            "watchers": data.get("watchers_count", 0),
            "pushed_at": data.get("pushed_at"),
            "default_branch": data.get("default_branch"),
            "latest_release_tag": (latest_release or {}).get("tag_name"),
            "latest_release_name": (latest_release or {}).get("name"),
            "latest_release_published_at": (latest_release or {}).get("published_at"),
            "latest_release_url": (latest_release or {}).get("url"),
        }
