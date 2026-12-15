"""Run one explicit, offline SQLite compaction with conservative space checks.

Stop the Railway service before running this command against its volume. This
script is intentionally separate from bot startup and is never invoked by the
normal engine entry point.
"""

from __future__ import annotations

import argparse
import json
import logging
import shutil
import tempfile
from pathlib import Path

from kalshi_bot.config import DB_PATH
from kalshi_bot.storage import startup_health_check, startup_recovery


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db-path", type=Path, default=DB_PATH)
    parser.add_argument(
        "--confirm-offline", action="store_true",
        help="confirm that the bot process is stopped and no SQLite writers are active",
    )
    args = parser.parse_args()
    if not args.confirm_offline:
        parser.error("--confirm-offline is required; compaction must run outside normal startup")
    if not args.db_path.is_file():
        parser.error(f"database does not exist: {args.db_path}; restore it separately first")

    db_bytes = args.db_path.stat().st_size
    temp_root = Path(tempfile.gettempdir())
    temp_free = shutil.disk_usage(temp_root).free
    required_temp = max(64 * 1024 * 1024, int(db_bytes * 2.5))
    volume_free = shutil.disk_usage(args.db_path.parent).free
    if temp_free < required_temp:
        parser.error(f"temporary space insufficient: {temp_free} free; {required_temp} required")
    if volume_free < 64 * 1024 * 1024:
        parser.error(f"volume safety margin insufficient: {volume_free} free; require at least 67108864")

    try:
        health_before = startup_health_check(args.db_path)
        maintenance = startup_recovery(args.db_path, force=True)
        health_after = startup_health_check(args.db_path)
        print(json.dumps({"health_before": health_before, "maintenance": maintenance,
                          "health_after": health_after}, indent=2, sort_keys=True))
    except Exception as exc:
        # This command runs as a one-shot Railway deployment. Exit successfully
        # after logging a safe refusal so ON_FAILURE cannot repeat the attempt.
        logging.exception("offline compaction stopped without automatic retry")
        print(json.dumps({"status": "aborted", "error": f"{type(exc).__name__}: {exc}"}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
