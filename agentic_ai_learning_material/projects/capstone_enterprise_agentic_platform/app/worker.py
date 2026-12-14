"""Python RQ Worker Entrypoint for Valkey/Redis Async Job Processing.

Run in production with:
    python3 -m app.worker

Or verify configuration cleanly in zero-dependency mode with:
    python3 -m app.worker --mock --dry-run
"""

from __future__ import annotations

import argparse
import signal
import sys
from typing import List

from app.config import get_settings


def run_worker(queues: List[str], dry_run: bool = False, mock: bool = False) -> int:
    """Connect to Redis/Valkey and start an RQ Worker listening on `queues`."""
    settings = get_settings(mock_override=True if mock else None)
    target_queues = queues or [settings.rq_queue_name]

    if dry_run:
        print(
            f"[worker] dry-run ready: redis_url={settings.redis_url} "
            f"queues={target_queues} mock_mode={settings.mock_mode}"
        )
        return 0

    try:
        import redis  # type: ignore
        from rq import Worker  # type: ignore
    except ImportError as exc:
        print(
            f"[worker] Missing 'redis' or 'rq' package ({exc}). "
            "Install requirements.txt or run with --dry-run.",
            file=sys.stderr,
        )
        return 1

    conn = redis.from_url(settings.redis_url)
    conn.ping()
    worker = Worker(target_queues, connection=conn)

    def _handle_signal(signum: int, _frame: object) -> None:
        print(f"[worker] Received signal {signum}, shutting down gracefully...")
        worker.request_stop(signum, _frame)

    signal.signal(signal.SIGINT, _handle_signal)
    signal.signal(signal.SIGTERM, _handle_signal)
    worker.work(with_scheduler=False)
    return 0


def main() -> None:
    parser = argparse.ArgumentParser(description="Enterprise Agentic AI RQ Worker")
    parser.add_argument(
        "--queues",
        nargs="*",
        default=[],
        help="Queue names to listen on (defaults to RQ_QUEUE_NAME)",
    )
    parser.add_argument("--dry-run", action="store_true", help="Validate worker config and exit")
    parser.add_argument("--mock", action="store_true", help="Run in mock mode")
    args = parser.parse_args()
    raise SystemExit(run_worker(args.queues, dry_run=args.dry_run, mock=args.mock))


if __name__ == "__main__":
    main()
