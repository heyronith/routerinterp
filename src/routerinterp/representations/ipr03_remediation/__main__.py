"""CLI for the offline IPR-03 remediation package."""

from routerinterp.representations.ipr03_remediation.build import run_remediation


def main() -> None:
    result = run_remediation()
    print(result["design"]["compute_estimates"]["projected_usd_total"])


if __name__ == "__main__":
    main()
