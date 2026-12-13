"""Local T005-B dry-run CLI. Does not import a live Modal session or spend."""

from __future__ import annotations

import json

from routerinterp.models.estimate import dry_run_t005b


def main() -> None:
    report = dry_run_t005b()
    print(json.dumps(report["plan"], indent=2, sort_keys=True))
    print()
    download = report["download_dry_run"]
    smoke = report["smoke_dry_run"]
    print("download submission_allowed:", download["submission_allowed"])
    print("download blocked_reason:", download["blocked_reason"])
    print("smoke submission_allowed:", smoke["submission_allowed"])
    print("smoke blocked_reason:", smoke["blocked_reason"])
    print("would_contact_modal: False")


if __name__ == "__main__":
    main()
