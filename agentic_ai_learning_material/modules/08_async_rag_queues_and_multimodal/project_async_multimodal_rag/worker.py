"""Custom Python RQ Worker entrypoint with graceful warm shutdown and structured logging."""

from __future__ import annotations

import logging
import os
import platform
import signal
import sys
from typing import Any

from dotenv import load_dotenv
from redis import Redis
from rq import Queue, SimpleWorker, Worker
from rq.job import Job

# Pre-import tasks before fork() so Linux Copy-on-Write shares module pages across jobs
import tasks as _preloaded_tasks  # noqa: F401

load_dotenv()

LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO").upper()
logging.basicConfig(
    level=getattr(logging, LOG_LEVEL, logging.INFO),
    format="%(asctime)s | %(levelname)s | %(name)s | pid=%(process)d | %(message)s",
)
logger = logging.getLogger("rq_worker")


def dlq_exception_handler(
    job: Job,
    exc_type: type[BaseException],
    exc_value: BaseException,
    traceback: Any,
) -> bool:
    """Log rich structured failure context before RQ moves the job into FailedJobRegistry (DLQ).

    Returning True lets RQ continue with its default FailedJobRegistry / Retry handling.
    """
    logger.error(
        "Job failed -> job_id=%s func=%s origin=%s exc=%s: %s",
        job.id,
        job.func_name,
        job.origin,
        exc_type.__name__,
        exc_value,
    )
    return True


def create_redis_connection() -> Redis:
    """Create a resilient Valkey/Redis client tuned for long-lived worker processes."""
    redis_url = os.getenv("REDIS_URL", "redis://localhost:6379/0")
    return Redis.from_url(
        redis_url,
        socket_keepalive=True,
        health_check_interval=30,
        retry_on_timeout=True,
    )


def main() -> None:
    """Boot the RQ worker, attach signal logging, and listen on prioritized queues."""
    queue_names_raw = os.getenv("RQ_QUEUES", "critical,high,default,low")
    queue_names = [q.strip() for q in queue_names_raw.split(",") if q.strip()]
    if not queue_names:
        queue_names = ["default"]

    redis_conn = create_redis_connection()
    redis_conn.ping()
    logger.info("Connected to Valkey/Redis. Listening on queues (priority order): %s", queue_names)

    queues = [Queue(name, connection=redis_conn) for name in queue_names]

    # macOS Objective-C / CoreFoundation safety: use SimpleWorker on Darwin unless overridden,
    # and standard fork()-based CoW Worker on Linux/Docker for full memory isolation.
    use_simple = os.getenv("RQ_SIMPLE_WORKER", "").lower() in ("1", "true", "yes")
    worker_cls = SimpleWorker if (use_simple or platform.system() == "Darwin") else Worker

    worker = worker_cls(
        queues,
        connection=redis_conn,
        exception_handlers=[dlq_exception_handler],
    )

    # Note: RQ's worker.work() installs its own SIGINT/SIGTERM warm-shutdown handlers.
    # Wrapping signal registration lets us log clearly when Docker/ECS requests a stop.
    original_sigterm = signal.getsignal(signal.SIGTERM)

    def _log_sigterm(signum: int, frame: Any) -> None:
        logger.warning("SIGTERM received — initiating warm shutdown after active job completes.")
        if callable(original_sigterm):
            original_sigterm(signum, frame)

    signal.signal(signal.SIGTERM, _log_sigterm)

    try:
        worker.work(with_scheduler=True, logging_level=LOG_LEVEL)
    except KeyboardInterrupt:
        logger.info("Worker interrupted via KeyboardInterrupt; exiting cleanly.")
        sys.exit(0)


if __name__ == "__main__":
    main()
