"""Local T005-B dry-run CLI. Does not import a live Modal session or spend."""

from __future__ import annotations

import json

from routerinterp.models.estimate import dry_run_t005b


def main() -> None:
    report = dry_run_t005b()
    print(json.dumps(report["plan"], indent=2, sort_keys=True))
    print()
    for name in (
        "image_build_dry_run",
        "volume_create_dry_run",
        "download_dry_run",
        "smoke_dry_run",
    ):
        block = report[name]
        print(f"{name} submission_allowed:", block["submission_allowed"])
        print(f"{name} blocked_reason:", block["blocked_reason"])
    print("would_contact_modal: False")
    print(
        "proposed_cumulative_budget_usd:",
        report["plan"]["proposed_cumulative_budget_usd"],
    )


if __name__ == "__main__":
    main()
