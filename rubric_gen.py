"""vera.rubric_gen — auto-generate Vera rubrics from agent audit-log trajectories.

Pattern lifted from PhoneWorld (arXiv 2605.29486): real trajectories yield both
controllable environments AND auto-generated verifiers. Workloft's audit log
records every action our eight agents take; this module clusters those by
(agent, action) and asks Ruby to draft a Vera rubric per cluster.

The rubric is the `criteria` string fed to vera.poll.evaluate(). v0.1 writes
rubrics to disk as JSON; future v0.2 reads them back at Vera evaluation time.

Usage:
    python3 -m vera.rubric_gen [--lookback-hours 24]
                                [--min-samples 3]
                                [--max-clusters 20]
                                [--dry-run]
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from collections import defaultdict
from dataclasses import dataclass, asdict, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any
from urllib import parse as urlparse, request as urlrequest, error as urlerror

sys.path.insert(0, "/home/workloft")
sys.path.insert(0, "/home/workloft/ruby")

import ruby  # noqa: E402

RUBRICS_DIR = Path(__file__).parent / "rubrics"
RUBRICS_DIR.mkdir(parents=True, exist_ok=True)


def _supabase_creds() -> tuple[str, str]:
    env_path = Path("/home/workloft/conexus/.env")
    base = os.environ.get("NEXT_PUBLIC_SUPABASE_URL", "")
    key = os.environ.get("SUPABASE_SERVICE_ROLE_KEY", "")
    if (not base or not key) and env_path.exists():
        text = env_path.read_text()
        for var, val in re.findall(r"^([A-Z_]+)=(.*)$", text, re.M):
            if not base and var == "NEXT_PUBLIC_SUPABASE_URL":
                base = val.strip('"')
            if not key and var == "SUPABASE_SERVICE_ROLE_KEY":
                key = val.strip('"')
    return base, key


@dataclass
class Trajectory:
    agent: str
    action: str
    tool: str | None
    arguments: Any
    response: Any
    success: bool
    cost_usd: float
    duration_ms: int | None
    created_at: str


@dataclass
class ClusterRubric:
    cluster_key: str
    agent: str
    action: str
    sample_count: int
    rubric: str
    generated_at: str
    generator_model: str
    sample_ids_preview: list[str] = field(default_factory=list)


def fetch_audit_rows(lookback_hours: int) -> list[Trajectory]:
    base, key = _supabase_creds()
    if not base or not key:
        raise RuntimeError("Supabase creds missing — set NEXT_PUBLIC_SUPABASE_URL + SUPABASE_SERVICE_ROLE_KEY")
    cutoff = (datetime.now(timezone.utc) - timedelta(hours=lookback_hours)).isoformat()
    q = [
        "select=id,agent,action,tool,arguments,response,success,cost_usd,duration_ms,created_at",
        f"created_at=gte.{urlparse.quote(cutoff, safe='')}",
        "order=created_at.desc",
        "limit=5000",
    ]
    req = urlrequest.Request(
        f"{base.rstrip('/')}/rest/v1/workloft_audit_log?" + "&".join(q),
        headers={"apikey": key, "Authorization": f"Bearer {key}"},
    )
    with urlrequest.urlopen(req, timeout=15) as r:
        rows = json.loads(r.read())
    out: list[Trajectory] = []
    for row in rows:
        out.append(Trajectory(
            agent=row.get("agent") or "external",
            action=row.get("action") or "",
            tool=row.get("tool"),
            arguments=row.get("arguments"),
            response=row.get("response"),
            success=bool(row.get("success", True)),
            cost_usd=float(row.get("cost_usd") or 0),
            duration_ms=row.get("duration_ms"),
            created_at=row.get("created_at") or "",
        ))
    return out


def cluster(trajectories: list[Trajectory]) -> dict[tuple[str, str], list[Trajectory]]:
    clusters: dict[tuple[str, str], list[Trajectory]] = defaultdict(list)
    for t in trajectories:
        if not t.action:
            continue
        action_norm = t.action.strip()[:80]
        clusters[(t.agent, action_norm)].append(t)
    return clusters


def _summarise_trajectory(t: Trajectory, *, args_max: int = 400, resp_max: int = 400) -> str:
    def _short(obj: Any, n: int) -> str:
        if obj is None:
            return "—"
        if isinstance(obj, str):
            return obj[:n]
        try:
            s = json.dumps(obj, default=str)
        except Exception:
            s = str(obj)
        return s[:n]
    return (
        f"- agent={t.agent} action={t.action} tool={t.tool or '—'} "
        f"success={t.success} cost=${t.cost_usd:.4f}\n"
        f"  args: {_short(t.arguments, args_max)}\n"
        f"  resp: {_short(t.response, resp_max)}"
    )


def sample_for_prompt(rows: list[Trajectory], k: int = 5) -> list[Trajectory]:
    if len(rows) <= k:
        return rows
    rows = sorted(rows, key=lambda r: r.created_at)
    step = max(1, len(rows) // k)
    return rows[::step][:k]


RUBRIC_PROMPT_SYSTEM = (
    "You are designing an evaluation rubric for Workloft's selection-gate "
    "panel (Vera). You will be given several real examples of an agent "
    "performing the same action. Write a rubric — the `criteria` field — "
    "that a panel of LLM evaluators will use to decide if a new instance "
    "of this action was done WELL.\n\n"
    "RULES:\n"
    "1. Be specific and falsifiable. No vibes. Each criterion must be checkable.\n"
    "2. 80-150 words.\n"
    "3. Use the form: 'A PASS means: [list of concrete observable properties].' "
    "Then: 'KILL on: [list of failure modes].'\n"
    "4. Generalise across the samples — do not name specific values from any "
    "single trajectory. The rubric runs on FUTURE actions of the same kind.\n"
    "5. Plain prose. No bullet markdown. No preamble. Output the rubric and "
    "nothing else."
)


def generate_rubric(cluster_key: tuple[str, str],
                    samples: list[Trajectory]) -> tuple[str, str]:
    agent, action = cluster_key
    sample_block = "\n\n".join(_summarise_trajectory(t) for t in samples)
    user = (
        f"AGENT: {agent}\n"
        f"ACTION: {action}\n"
        f"SAMPLE TRAJECTORIES ({len(samples)} of cluster, downsampled across time):\n\n"
        f"{sample_block}\n\n"
        f"Write the rubric now."
    )
    text, model = ruby.chat(
        [
            {"role": "system", "content": RUBRIC_PROMPT_SYSTEM},
            {"role": "user", "content": user},
        ],
        category="reason_med",
        tier="balanced",
        max_tokens=400,
        temperature=0.3,
        session_id="vera-rubric-gen",
    )
    return text.strip(), model["id"]


def _slugify(s: str) -> str:
    s = re.sub(r"[^a-zA-Z0-9._-]+", "_", s)
    return s.strip("_.")[:80]


def write_rubric(cr: ClusterRubric) -> Path:
    filename = f"{_slugify(cr.agent)}__{_slugify(cr.action)}.json"
    out = RUBRICS_DIR / filename
    out.write_text(json.dumps(asdict(cr), indent=2, default=str))
    return out


def load_rubric(agent: str, action: str) -> ClusterRubric | None:
    """v0.2 hook: future Vera calls can load auto-generated rubrics by
    (agent, action) and use them as the `criteria` argument. Returns None
    if no rubric is on disk for that cluster."""
    filename = f"{_slugify(agent)}__{_slugify(action.strip()[:80])}.json"
    p = RUBRICS_DIR / filename
    if not p.exists():
        return None
    data = json.loads(p.read_text())
    return ClusterRubric(**data)


def run(*, lookback_hours: int, min_samples: int, max_clusters: int,
        dry_run: bool) -> int:
    print(f"[rubric-gen] fetching audit log, last {lookback_hours}h…")
    trajectories = fetch_audit_rows(lookback_hours)
    print(f"[rubric-gen] {len(trajectories)} rows")
    clusters_map = cluster(trajectories)
    eligible = sorted(
        ((k, v) for k, v in clusters_map.items() if len(v) >= min_samples),
        key=lambda kv: -len(kv[1]),
    )
    print(f"[rubric-gen] {len(eligible)} clusters ≥{min_samples} samples "
          f"(of {len(clusters_map)} total)")
    if max_clusters:
        eligible = eligible[:max_clusters]
    written = 0
    skipped = 0
    for (agent, action), rows in eligible:
        samples = sample_for_prompt(rows, k=5)
        print(f"\n[rubric-gen] {agent}::{action} ({len(rows)} rows, "
              f"{len(samples)} sampled)")
        if dry_run:
            for s in samples[:2]:
                print("  " + _summarise_trajectory(s).replace("\n", "\n  "))
            skipped += 1
            continue
        try:
            rubric, model_id = generate_rubric((agent, action), samples)
        except Exception as e:
            print(f"  ERROR generating rubric: {e}", file=sys.stderr)
            continue
        cr = ClusterRubric(
            cluster_key=f"{agent}::{action}",
            agent=agent,
            action=action,
            sample_count=len(rows),
            rubric=rubric,
            generated_at=datetime.now(timezone.utc).isoformat(),
            generator_model=model_id,
            sample_ids_preview=[s.created_at for s in samples],
        )
        path = write_rubric(cr)
        print(f"  → {path.name}  ({len(rubric)} chars)")
        print(f"  preview: {rubric[:180]}…")
        written += 1
        time.sleep(0.5)
    print(f"\n[rubric-gen] done: {written} rubric(s) written, "
          f"{skipped} skipped (dry-run)")
    return 0


def main() -> int:
    p = argparse.ArgumentParser(prog="vera.rubric_gen")
    p.add_argument("--lookback-hours", type=int, default=24)
    p.add_argument("--min-samples", type=int, default=3,
                   help="skip clusters below this many trajectories")
    p.add_argument("--max-clusters", type=int, default=20,
                   help="cap on rubrics generated per run (cost control)")
    p.add_argument("--dry-run", action="store_true",
                   help="print clusters + samples, don't call Ruby")
    a = p.parse_args()
    return run(lookback_hours=a.lookback_hours, min_samples=a.min_samples,
               max_clusters=a.max_clusters, dry_run=a.dry_run)


if __name__ == "__main__":
    sys.exit(main())
