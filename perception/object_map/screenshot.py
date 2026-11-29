"""Optional: save a picture of the Viewer for one frame of a recording, with no display.

Plain words. A headless Viewer opens the .rrd file, moves the time cursor to a frame and saves a PNG.
It uses `rerun.experimental.ViewerClient`. That API is experimental and can change
(third_party/rerun/docs/content/viewer/extend/export-screenshots.md:16-27).
The Viewer needs a GPU or a software renderer. A node of the partition maxcpu may have none.

Usage (from the repository root, with the python of the Rerun venv):
    python -m perception.object_map.screenshot RECORDING.rrd --frame 88 --out figures/05_viewer_frame088.png
    python -m perception.object_map.screenshot RECORDING.rrd --frame 88 --view Map --out figures/06_map_frame088.png
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

from rerun.experimental import ViewerClient

from perception.object_map.rerun_log import FRAME


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("recording", type=Path)
    parser.add_argument("--frame", type=int, default=0)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--view", default=None, help="name of one view; default: the whole window")
    parser.add_argument("--port", type=int, default=9881)
    parser.add_argument("--wait", type=float, default=6.0, help="seconds to wait for the data and for the frame")
    parser.add_argument("--rerun", type=Path, default=Path(sys.executable).parent / "rerun", help="the rerun program")
    args = parser.parse_args()

    client = ViewerClient.spawn(headless=True, port=args.port, hide_welcome_screen=True, executable_path=str(args.rerun))
    try:
        client.open(str(args.recording.resolve()))
        time.sleep(args.wait)
        client.set_time(FRAME, sequence=args.frame, play_state="paused")
        time.sleep(args.wait)
        views = client.get_state().views
        for view in views:  # a view reports what it cannot show; an empty list means that the view is healthy
            print(f"[screenshot] view '{view.name}': {len(view.reports)} reports {[str(r)[:160] for r in view.reports[:2]]}")
        view_id = None
        if args.view:
            matches = [view for view in views if view.name == args.view]
            if not matches:
                parser.error(f"no view with the name '{args.view}'")
            view_id = matches[0].view_id
        args.out.parent.mkdir(parents=True, exist_ok=True)
        client.save_screenshot(str(args.out.resolve()), view_id=view_id)
    finally:
        client.quit()
    print(f"[screenshot] frame {args.frame} of {args.recording.name} -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
