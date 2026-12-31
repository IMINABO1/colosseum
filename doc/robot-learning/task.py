"""What it means that the rover stopped at the wall. For the frames of a run, whoever drove it."""
WALL, NOSE = 1600, 116          # mm: from the start of the lane to the wall, and from the rover's cells, whose place is in the dataset, to its front
LEFT = 200, 400                 # mm that may be left to the wall
STILL = .1                      # rad/s of a wheel that has stopped


def left(row: dict) -> float:
    """mm between the rover's front and the wall."""
    return WALL - NOSE - row["cells.x"] * 1000


def worked(rows: list[dict]) -> bool:
    """It drove, came to rest between 200 and 400 mm before the wall, and was never closer."""
    end = rows[-1]
    return LEFT[0] <= left(end) <= LEFT[1] and min(map(left, rows)) >= LEFT[0] and left(rows[0]) - left(end) >= 300 and max(abs(end["l.vel"]), abs(end["r.vel"])) < STILL
