"""Local dry-run CLI. Does not import or contact Modal."""

from __future__ import annotations

from routerinterp.execution.budget import (
    Authorization,
    default_resource_spec,
    dry_run,
    format_dry_run,
)


def main() -> None:
    authorization = Authorization(
        task_id="T003",
        run_id="local-dry-run",
        authorized_budget_usd=0.0,
        remaining_budget_usd=0.0,
        gpu_authorized=False,
    )
    report = dry_run(authorization, default_resource_spec())
    print(format_dry_run(report))


if __name__ == "__main__":
    main()
