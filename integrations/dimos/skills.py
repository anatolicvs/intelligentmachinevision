"""The six skills of the table robot, written once for two hosts.

    TableRobot    the work: it moves the SO-101 of `world.py` and reports what it measured.
    TableSkills   the same work as six skills for `mechanism.Endpoint` (no DimOS needed).

`dimos_app.So101Skills` exposes the work of `TableRobot` through the real DimOS. The two
hosts use the same names, the same texts and the same arguments, and a test compares the
tool records of both.

A skill returns a plain statement of what it did and measured. It does not judge whether
that is what the agent wanted: the agent reads the statement and decides. This is the
rule of upstream (dimos/agents/skill_result.py:15-20 of third_party/dimos).
"""

import threading
import time

from integrations.dimos.mechanism import CAP_MOVEMENT, Report, skill
from integrations.dimos.world import SWEEP_AMPLITUDE, TableWorld

SWEEP_TICK = 0.05  # s; the sweep thread steps this much simulated time, then sleeps as long


class TableRobot:
    """One SO-101 with one box. Each method returns (statement, values).

    threaded  True: a thread steps the physics while the sweep runs, in real time. This
              is the form for a live host. False: the sweep moves only while another
              motion steps the physics. This is the form for tests that must repeat exactly.
    on_step   optional callback(world), called about 20 times in one simulated second.
    """

    def __init__(self, box_azimuth_deg=0.0, threaded=False, on_step=None):
        self.world = TableWorld(box_azimuth_deg)
        self.world.on_step = on_step
        self.threaded = threaded
        self._stop = threading.Event()
        self._thread = None

    def look(self):
        seen = self.world.observe()
        if seen["holding"]:
            where = f"The jaw holds the box at height {seen['box_height_m']:.3f} m."
        else:
            where = f"The box lies on the table at azimuth {seen['box_azimuth_deg']:.1f} degrees."
        return where + (" A sweep is running." if seen["sweeping"] else ""), seen

    def pick(self):
        result = self.world.pick()
        if "reason" in result:
            return f"Did not start the pick: {result['reason']}.", result
        if result["ok"]:
            return (f"Picked the box at azimuth {result['box_azimuth_deg']:.1f} degrees. "
                    f"It is at height {result['box_height_m']:.3f} m."), result
        return (f"The jaw closed and the arm rose, but the box is at height "
                f"{result['box_height_m']:.3f} m. The jaw does not hold it."), result

    def place(self, azimuth_deg):
        result = self.world.place(float(azimuth_deg))
        if "reason" in result:
            return f"Did not start the place: {result['reason']}.", result
        return (f"Put the box down. It lies at azimuth {result['box_azimuth_deg']:.1f} degrees, "
                f"{result['azimuth_error_deg']:+.1f} degrees from the target."), result

    def home(self):
        result = self.world.home()
        return "The arm is at home." + (" The jaw holds the box." if result["holding"] else ""), result

    def start_sweep(self):
        if self.world.sweeping:
            return "The sweep is running already.", {"sweeping": True}
        self.world.start_sweep()
        if self.threaded:
            self._stop.clear()
            self._thread = threading.Thread(target=self._sweep_loop, name="table-sweep", daemon=True)
            self._thread.start()
        return f"The sweep started. The pan joint turns {SWEEP_AMPLITUDE} rad to each side.", {"sweeping": True}

    def stop_sweep(self):
        was_running = bool(self.world.sweeping)
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=5.0)
            self._thread = None
        self.world.stop_sweep()
        if was_running:
            self.world.advance(0.5)  # the pan joint returns to its target
        return ("The sweep stopped." if was_running else "No sweep was running."), {"sweeping": False}

    def close(self):
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=5.0)

    def _sweep_loop(self):
        while not self._stop.is_set():
            self.world.advance(SWEEP_TICK)
            time.sleep(SWEEP_TICK)


class TableSkills:
    """The six skills of the table robot for `mechanism.Endpoint`."""

    def __init__(self, robot=None):
        self.robot = robot or TableRobot()
        self.host = None  # the endpoint sets this; a background skill reports to it

    @skill
    def look(self) -> Report:
        """Report where the box is, whether the jaw holds it and whether a sweep runs.

        Azimuth 0 is a fixed direction from the base. Positive angles turn counterclockwise, seen from above.
        `box_on_grasp_circle` must be true before `pick` can work.
        This tool moves nothing, so it also works during a sweep.
        """
        return Report(*self.robot.look())

    @skill(uses=[CAP_MOVEMENT])
    def pick(self) -> Report:
        """Grasp the box where it lies on the table and lift it.

        It does not start when the jaw holds the box already, when the box lies off the grasp circle, or when the
        azimuth of the box is outside -100 to 100 degrees. The answer says whether the jaw holds the box after the lift.
        """
        return Report(*self.robot.pick())

    @skill(uses=[CAP_MOVEMENT])
    def place(self, azimuth_deg: float) -> Report:
        """Carry the held box to the azimuth in degrees (-100 to 100), put it down and open the jaw.

        It does not start when the jaw holds no box or when the azimuth is out of range. The answer gives the measured
        azimuth of the box and its error from the target.
        """
        return Report(*self.robot.place(azimuth_deg))

    @skill(uses=[CAP_MOVEMENT])
    def home(self) -> Report:
        """Move the arm to its home pose. A held box stays in the jaw."""
        return Report(*self.robot.home())

    @skill(uses=[CAP_MOVEMENT], lifecycle="background")
    def start_sweep(self) -> Report:
        """Start a slow sweep of the pan joint that runs until stop_sweep.

        The sweep holds the arm. Until stop_sweep, a call of pick, place or home is refused.
        """
        self.host.start_tool("start_sweep")
        return Report(*self.robot.start_sweep())

    @skill
    def stop_sweep(self) -> Report:
        """Stop the sweep of the pan joint, so that pick, place and home can run again."""
        answer = self.robot.stop_sweep()
        self.host.stop_tool("start_sweep")
        return Report(*answer)
