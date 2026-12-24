"""CLI for offline IPR-03 prospective-evaluation preparation."""

from routerinterp.representations.ipr03_prospective.build import run_prospective_prep


def main() -> None:
    result = run_prospective_prep()
    print(result["cost"]["proposed_ceiling_usd"])


if __name__ == "__main__":
    main()
