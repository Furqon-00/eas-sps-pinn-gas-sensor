"""Antarmuka starter-compatible untuk menjalankan Bagian 2, 3, 4, atau Bonus."""

from __future__ import annotations

import argparse

from src.parts.bonus_drift import run_bonus
from src.parts.part2_sysid import run_part2
from src.parts.part3_inverse import run_part3
from src.parts.part4_continuous_pinn import run_part4


def main() -> None:
    parser = argparse.ArgumentParser(description="Runner PINN EAS SPS (Bagian 2-4 dan Bonus).")
    parser.add_argument(
        "--part",
        required=True,
        choices=["2", "3", "4", "bonus"],
        help="Pilih bagian yang ingin dijalankan: 2, 3, 4, atau bonus.",
    )
    args = parser.parse_args()

    if args.part == "2":
        run_part2()
    elif args.part == "3":
        run_part3()
    elif args.part == "4":
        run_part4()
    elif args.part == "bonus":
        run_bonus()


if __name__ == "__main__":
    main()
