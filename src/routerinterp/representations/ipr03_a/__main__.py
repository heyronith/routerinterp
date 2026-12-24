"""Write IPR-03-A preparation evidence."""

from __future__ import annotations

from routerinterp.representations.ipr03_a.build import run_ipr03_a_prep


def main() -> None:
    summary = run_ipr03_a_prep()
    print(summary["stop"])


if __name__ == "__main__":
    main()
