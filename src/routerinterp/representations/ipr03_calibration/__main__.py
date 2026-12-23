"""CLI for offline IPR-03 calibration-campaign preparation."""

from routerinterp.representations.ipr03_calibration.build import run_calibration_prep


def main() -> None:
    result = run_calibration_prep()
    print(result["cost"]["proposed_ceiling_usd"])


if __name__ == "__main__":
    main()
