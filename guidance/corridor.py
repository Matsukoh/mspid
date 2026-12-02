"""Create a corridor scene: python -m guidance.corridor --width 2 --length 12."""

import argparse
import json
import math
from pathlib import Path


def corridor_walls(width=2.0, length=12.0, *, open_ends=False):
    """World-space corridor centered at (0, 0), running along the y axis.

    Width is the distance between walls, before subtracting robot diameter.
    End walls prevent leaving the corridor and bypassing its side walls.
    """
    if not all(math.isfinite(value) and value > 0 for value in (width, length)):
        raise ValueError("width and length must be finite and positive")
    x, y = width / 2, length / 2
    walls = [
        [[-x, -y], [-x, y]],
        [[x, -y], [x, y]],
    ]
    if not open_ends:
        walls.extend(
            [
                [[-x, -y], [x, -y]],
                [[-x, y], [x, y]],
            ]
        )
    return walls


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--width", type=float, default=2.0, help="Wall-to-wall width [m]"
    )
    parser.add_argument(
        "--length", type=float, default=12.0, help="Corridor length [m]"
    )
    parser.add_argument("--open-ends", action="store_true", help="Omit end walls")
    parser.add_argument(
        "--output", type=Path, default=Path("guidance/walls.corridor.custom.json")
    )
    args = parser.parse_args()
    try:
        walls = corridor_walls(args.width, args.length, open_ends=args.open_ends)
    except ValueError as exc:
        parser.error(str(exc))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({"walls": walls}, indent=2) + "\n")
    print(
        f"Saved corridor ({args.width:g} m wide, {args.length:g} m long) to {args.output}"
    )


if __name__ == "__main__":
    main()
