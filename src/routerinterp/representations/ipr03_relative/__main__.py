"""CLI for offline IPR-03 relative-dose preparation."""

from routerinterp.representations.ipr03_relative.build import run_relative_prep


def main() -> None:
    result = run_relative_prep()
    print(result["cost"]["proposed_ceiling_usd"])


if __name__ == "__main__":
    main()
