"""Turn a timelapse_*.bin.gz (one 20x10 board per placed piece) into an mp4.

    python timelapse_to_video.py timelapse_X.bin.gz            # ~60 s video
    python timelapse_to_video.py timelapse_X.bin.gz --every 1 --fps 30 --start 0 --end 5000

Needs the ffmpeg binary on PATH; no extra Python packages.
"""

import argparse
import gzip
import subprocess

import numpy as np

# Index = value stored by MLPlayable.py (0 empty, 1-7 = shape_colors in order).
PALETTE = np.array(
    [(0, 0, 0), (0, 255, 0), (255, 0, 0), (0, 255, 255), (255, 255, 0),
     (255, 165, 0), (0, 0, 255), (128, 0, 128)],
    dtype=np.uint8,
)  # fmt: skip
ROWS, COLS, FRAME_BYTES = 20, 10, 200


def render(boards, cell):
    """(n,20,10) uint8 -> (n, 20*cell, 10*cell, 3) RGB with a dark line between cells."""
    rgb = PALETTE[boards]
    rgb = rgb.repeat(cell, axis=1).repeat(cell, axis=2)
    rgb[:, ::cell, :] = 40
    rgb[:, :, ::cell] = 40
    return rgb


def read_boards(path, chunk=20000):
    """Yield (first_frame_index, boards) chunks; tolerates a truncated gzip tail."""
    idx = 0
    with gzip.open(path) as f:
        while True:
            try:
                data = f.read(chunk * FRAME_BYTES)
            except EOFError:  # run was killed before the gzip stream was closed
                return
            data = data[: len(data) // FRAME_BYTES * FRAME_BYTES]
            if not data:
                return
            boards = np.frombuffer(data, np.uint8).reshape(-1, ROWS, COLS)
            yield idx, boards
            idx += len(boards)


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("path")
    p.add_argument("-o", "--out", default=None, help="default: <path>.mp4")
    p.add_argument("--fps", type=int, default=30)
    p.add_argument("--every", type=int, default=0, help="keep every Nth frame; 0 = auto for ~60 s")
    p.add_argument("--seconds", type=int, default=60, help="target length when --every is 0")
    p.add_argument("--start", type=int, default=0, help="first frame (piece) to include")
    p.add_argument("--end", type=int, default=None, help="stop before this frame")
    p.add_argument("--cell", type=int, default=24, help="pixels per cell (keep even)")
    a = p.parse_args()

    end = a.end
    if a.every <= 0:  # need the total length to pick the step
        total = sum(len(b) for _, b in read_boards(a.path))
        end = total if end is None else min(end, total)
        a.every = max(1, (end - a.start) // (a.fps * a.seconds))
    out = a.out or a.path.removesuffix(".bin.gz") + ".mp4"

    ff = subprocess.Popen(
        ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
         "-s", f"{COLS * a.cell}x{ROWS * a.cell}", "-r", str(a.fps), "-i", "-",
         "-c:v", "libx264", "-pix_fmt", "yuv420p", out],
        stdin=subprocess.PIPE,
    )  # fmt: skip
    written = 0
    for first, boards in read_boards(a.path):
        if end is not None and first >= end:
            break
        idx = np.arange(first, first + len(boards))
        keep = (idx >= a.start) & ((idx - a.start) % a.every == 0)
        if end is not None:
            keep &= idx < end
        if keep.any():
            ff.stdin.write(render(boards[keep], a.cell).tobytes())
            written += int(keep.sum())
    ff.stdin.close()
    if ff.wait() != 0:
        raise SystemExit("ffmpeg failed")
    print(f"{out}: {written} frames, every {a.every}, {written / a.fps:.1f}s at {a.fps} fps")


if __name__ == "__main__":
    main()
