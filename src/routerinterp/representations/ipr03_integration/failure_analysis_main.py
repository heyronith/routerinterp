"""CLI for offline IPR-03 scientific failure analysis."""

from routerinterp.representations.ipr03_integration.failure_analysis import (
    run_failure_analysis,
)


def main() -> None:
    result = run_failure_analysis()
    print(result["amendment"]["proposed_grid"])


if __name__ == "__main__":
    main()
