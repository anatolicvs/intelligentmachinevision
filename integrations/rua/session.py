"""One RUA server with our MuJoCo plant behind it, for the time of a `with` block.

    with Session() as rua:
        rua.cli("enable", "arm")
        code, answer = rua.cli("move-joints", "arm", "--joints-degrees", "17,-23,34,6,0")

The session starts the upstream server (`hebbian-rua-server serve`) in simulator mode,
connects the Menagerie SO-101 of plant.py to its plant socket and waits for joint feedback.
Motion goes through the upstream command-line client (`hebbian-rua`): it takes and returns
the control lease for each call. Reads go to the HTTP interface directly.

Both programs come from a source build of third_party/rua. Tell the session where they are:

    export RUA_SERVER=/path/to/target/debug/hebbian-rua-server
    export RUA_CLI=/path/to/target/debug/hebbian-rua
"""

import json
import os
import shutil
import subprocess
import tempfile
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

from . import plant

HERE = Path(__file__).resolve().parent
UPSTREAM = plant.REPO / "third_party/rua"
SERVER_CONFIG = HERE / "server.json"
SOCKET_PATH_LIMIT = 100  # bytes; a Unix socket path is short on every system


def binaries():
    """Paths of the server and the client, or None when one is missing."""
    server = os.environ.get("RUA_SERVER") or shutil.which("hebbian-rua-server")
    client = os.environ.get("RUA_CLI") or shutil.which("hebbian-rua")
    if server and client and Path(server).is_file() and Path(client).is_file():
        return Path(server), Path(client)
    return None


def assets_ready():
    """The robot description that the server profile needs (`uv run rua-dev setup` writes it)."""
    return (UPSTREAM / "robots/so101/robot.urdf").is_file()


def available():
    return binaries() is not None and assets_ready() and plant.MENAGERIE_SCENE.is_file()


class Session:
    def __init__(self, work_directory=None, start_pose=plant.REST_POSE, startup_seconds=60.0):
        found = binaries()
        if found is None:
            raise RuntimeError("set RUA_SERVER and RUA_CLI to the built upstream programs")
        self.server_binary, self.client_binary = found
        self.own_directory = work_directory is None
        self.work = Path(work_directory or tempfile.mkdtemp(prefix="rua-"))
        if len(str(self.work / "arm.plant.sock").encode()) > SOCKET_PATH_LIMIT:
            raise RuntimeError(f"the work directory path is too long for a Unix socket: {self.work}")
        self.start_pose = tuple(start_pose)
        self.startup_seconds = startup_seconds
        self.arm_name = None
        self.arm_config = None
        self.url = None

    # ------------------------------------------------------------ start and stop

    def __enter__(self):
        self.work.mkdir(parents=True, exist_ok=True)
        self.stderr = open(self.work / "server.err", "w+")
        self.process = subprocess.Popen(
            [str(self.server_binary), "serve", "--local-only-no-remote-cameras",
             "--config", str(SERVER_CONFIG), "--work-directory", str(self.work),
             "--http-address", "127.0.0.1:0", "--media-address", "127.0.0.1:0",
             "--trace-directory", str(self.work / "traces"),
             "--recordings-directory", str(self.work / "recordings")],
            cwd=UPSTREAM, stdout=subprocess.DEVNULL, stderr=self.stderr,
        )
        try:
            self.url = self._wait(self._announced_url, "the server did not announce its HTTP address")
            self._wait(lambda: (self.work / ".simulator-arms.json").is_file(), "no arm list from the server")
            self.arm_name, self.arm_config = plant.read_arm_config(self.work)
            self.arm = plant.MenagerieArm(
                start_pose=self.start_pose,
                load_slopes=self.arm_config.get("reported_load_percent_per_radian_of_lead"),
            )
            self.link = plant.PlantLink.connect(self.work, self.arm_name, step_timeout=30.0)
            self.plant_thread = threading.Thread(target=self._serve_plant, daemon=True)
            self.plant_thread.start()
            self._wait(self._has_feedback, "the server got no joint feedback from the plant")
        except BaseException:
            self.__exit__(None, None, None)
            raise
        return self

    def __exit__(self, *_):
        if self.process.poll() is None:
            self.process.terminate()
            try:
                self.process.wait(15)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait()
        thread = getattr(self, "plant_thread", None)
        if thread is not None:
            thread.join(10)
        self.stderr.close()
        if self.own_directory:
            shutil.rmtree(self.work, ignore_errors=True)

    def _serve_plant(self):
        try:
            self.plant_steps = plant.serve(self.link, self.arm)
        finally:
            self.link.close()

    def _wait(self, ready, message):
        deadline = time.monotonic() + self.startup_seconds
        while time.monotonic() < deadline:
            if self.process.poll() is not None:
                raise RuntimeError(f"the server stopped: {self.server_log()[-800:]}")
            value = ready()
            if value:
                return value
            time.sleep(0.05)
        raise TimeoutError(f"{message}: {self.server_log()[-800:]}")

    def _announced_url(self):
        for line in self.server_log().splitlines():
            if line.startswith("HTTP on "):
                return line.removeprefix("HTTP on ").strip()
        return None

    def _has_feedback(self):
        try:
            return all(arm["sampled_unix_nano"] is not None for arm in self.get("/state")["arms"])
        except (urllib.error.URLError, ConnectionError):
            return False

    def server_log(self):
        return (self.work / "server.err").read_text(errors="replace")

    # ------------------------------------------------------------ the HTTP interface

    def get(self, path):
        with urllib.request.urlopen(self.url + path, timeout=30) as response:
            return json.loads(response.read() or b"null")

    def post(self, path, body):
        """Returns (HTTP status, answer). An error status does not raise."""
        request = urllib.request.Request(
            self.url + path, data=json.dumps(body).encode(), headers={"content-type": "application/json"})
        try:
            with urllib.request.urlopen(request, timeout=30) as response:
                return response.status, json.loads(response.read() or b"null")
        except urllib.error.HTTPError as error:
            text = error.read().decode(errors="replace")
            try:
                return error.code, json.loads(text)
            except json.JSONDecodeError:
                return error.code, text

    def state(self):
        """The arm state as the server reports it, in radians and meters."""
        return self.get("/state")["arms"][0]

    # ------------------------------------------------------------ the upstream client

    def cli(self, *arguments, stdin=None, timeout=180.0):
        """Runs one command of the upstream client. Returns (exit code, answer).

        Exit codes of the client: 0 completed, 1 refused or not completed, 2 usage,
        3 connection, 4 the lease is held elsewhere (third_party/rua/cli/README.md).
        The answer is the JSON of stdout, or the JSON of stderr after a failure.
        """
        done = subprocess.run(
            [str(self.client_binary), "--server", self.url, *map(str, arguments)],
            input=None if stdin is None else json.dumps(stdin), capture_output=True, text=True, timeout=timeout,
        )
        for text in (done.stdout, done.stderr):
            text = text.strip()
            if text:
                try:
                    return done.returncode, json.loads(text)
                except json.JSONDecodeError:
                    return done.returncode, text
        return done.returncode, None

    def run_job(self, job, purpose, *options):
        """Sends a job in model units (millimeters, degrees) and waits for its end."""
        return self.cli("job", "run", "-", "--purpose", purpose, *options, stdin=job)

    # ------------------------------------------------------------ the plant

    def mark(self):
        """A position in the plant log: use it to cut out the part of one command."""
        return len(self.arm.log)

    def log_since(self, mark):
        return list(self.arm.log[mark:])
