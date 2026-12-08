"""Log one live SO-101 episode to Rerun while it runs (ours): the streaming form of write_rrd.py.

The entity paths, the meshes, the goal spheres, the plots, the episode card and the layout are those of
write_rrd.py (same helpers, same blueprint), so a live episode looks like a recorded one. Three changes:
- the time panel follows the newest data (play_state "following") instead of looping;
- the states arrive one by one; LiveEpisode buffers `flush_every` states and sends each entity as one column
  (RecordingStream.send_columns): about 40 calls for each flush instead of about 40 for each state;
- the recording goes to a gRPC server (GrpcSink) and, if asked, to an .rrd file (FileSink) at the same time.

Runs in the backend environment (rerun-sdk 0.37.1, pins_backend.txt).
"""

from __future__ import annotations

import struct
import time

import numpy as np

from integrations.rerun_web import write_rrd

APP_ID = "imv_so101_live"

# The .rrd byte layout of Rerun 0.37.1 (crates/store/re_log_encoding/src/rrd/frames.rs): a 12-byte stream header
# ("RRF2", version, options), then messages, each a 16-byte header (kind u64 LE, length u64 LE) and its payload.
# Kind 0 ("End") closes the stream; a footer follows it.
STREAM_HEADER_BYTES = 12
MESSAGE_HEADER_BYTES = 16
END_KIND = 0


class RrdReframer:
    """Cuts a growing .rrd byte stream into small .rrd files that each decode on their own.

    The web viewer decodes every WebViewer channel send as one complete .rrd stream (re_viewer/src/web.rs,
    send_rrd_to_channel calls decode_rrd on each piece). A tail of a growing file starts in the middle of a message,
    so feed() keeps the stream header and returns `header + whole messages` for each batch of complete messages.
    The End message and the footer are not sent: the channel stays open for the next batch.
    """

    def __init__(self):
        self.buf = bytearray()
        self.header: bytes | None = None
        self.ended = False

    def feed(self, data: bytes) -> bytes | None:
        """New file bytes in; one self-contained .rrd piece out (None: no complete message yet)."""
        if self.ended:
            return None
        self.buf += data
        if self.header is None:
            if len(self.buf) < STREAM_HEADER_BYTES:
                return None
            self.header = bytes(self.buf[:STREAM_HEADER_BYTES])
            if not self.header.startswith(b"RRF2"):
                raise ValueError(f"not an .rrd stream of Rerun 0.37: {self.header[:4]!r}")
            del self.buf[:STREAM_HEADER_BYTES]
        end = 0
        while len(self.buf) - end >= MESSAGE_HEADER_BYTES:
            kind, n = struct.unpack_from("<QQ", self.buf, end)
            if kind == END_KIND:
                self.ended = True
                break
            if len(self.buf) - end < MESSAGE_HEADER_BYTES + n:
                break
            end += MESSAGE_HEADER_BYTES + n
        if end == 0:
            return None
        piece = self.header + bytes(self.buf[:end])
        del self.buf[:end]
        return piece


def live_blueprint(cameras: list[str]):
    """The layout of write_rrd.blueprint, with a time panel that follows the stream."""
    import rerun.blueprint as rrb
    bp = write_rrd.blueprint(cameras)
    bp.time_panel = rrb.TimePanel(state="collapsed", timeline=write_rrd.TIMELINE, play_state="following")
    return bp


class SceneStatic:
    """The static part of every live recording, built once from the simulator's hello message.

    Each mesh is decimated once (write_rrd.simplify, quadric decimation), so a session pays no decimation time.
    """

    def __init__(self, meta: dict, arrays: dict[str, np.ndarray], reduction: float = 0.8):
        self.meta = meta
        geo = meta["geometry"]
        self.bodies = geo["bodies"]
        self.cameras = geo["cameras"]
        self.geoms, self.triangles = [], 0
        meshes = {}
        for g in geo["geoms"]:
            path = f"{write_rrd.body_path(g['body'])}/{g['name'].split('/')[-1]}"
            if g["kind"] == "mesh":
                if g["mesh"] not in meshes:
                    v, f = write_rrd.simplify(arrays[f"mesh_vert_{g['index']}"], arrays[f"mesh_face_{g['index']}"],
                                              reduction)
                    meshes[g["mesh"]] = (v, f, write_rrd.vertex_normals(v, f))
                v, f, n = meshes[g["mesh"]]
            elif g["kind"] == "box":
                v, f, n = write_rrd.box_mesh(np.array(g["size"]))
            elif g["kind"] == "cylinder":
                v, f, n = write_rrd.cylinder_mesh(g["size"][0], g["size"][1])
            else:
                continue
            self.triangles += len(f)
            rgba = (np.array(g["rgba"]) * 255).round().astype(np.uint8)
            self.geoms.append((path, g["pos"], np.array(g["quat_wxyz"]), v, f, n, rgba))


class LiveEpisode:
    """One recording that grows while the episode runs. add() for each state, finish() at the end."""

    def __init__(self, static: SceneStatic, recording_id: str, card: dict, grpc_url: str | None,
                 rrd_path=None, flush_every: int = 5):
        import rerun as rr

        self.rr, self.static, self.card = rr, static, dict(card)
        self.dt = float(static.meta["control_dt"])
        self.goals = static.meta["goals"]
        self.cam_names = [c["name"] for c in static.cameras]
        self.flush_every = max(1, int(flush_every))
        self.buffer: list[tuple[int, dict, np.ndarray | None]] = []
        self.cube_path: list[np.ndarray] = []
        self.log_seconds: list[float] = []
        self.rec = rr.RecordingStream(APP_ID, recording_id=recording_id)
        sinks = []
        if grpc_url:
            sinks.append(rr.GrpcSink(grpc_url))
        if rrd_path is not None:
            sinks.append(rr.FileSink(str(rrd_path)))
        self.rec.set_sinks(*sinks)
        self.rec.send_blueprint(live_blueprint(self.cam_names), make_active=True, make_default=True)
        self.rec.send_recording_name(card.get("name") or recording_id)
        self._static()

    # -- static scene --------------------------------------------------------------------------------------
    def _static(self) -> None:
        rr, rec, meta = self.rr, self.rec, self.static.meta
        rec.log("world", rr.ViewCoordinates.RIGHT_HAND_Z_UP, static=True)
        rec.log("world/floor", rr.Boxes3D(centers=[[0.15, 0.0, -0.002]], half_sizes=[[0.35, 0.3, 0.002]],
                                          colors=[(70, 70, 75)], fill_mode="solid"), static=True)
        goal = self.card.get("goal")
        for name, pos in self.goals.items():
            on = name == goal
            label = f"{name} goal" + (" (meant)" if on else "")
            rec.log(f"world/goals/{name}", rr.Ellipsoids3D(centers=[pos], radii=[meta["success_radius"]],
                                                            colors=[write_rrd.GOAL_COLORS[on]],
                                                            fill_mode="majorwireframe", labels=[label],
                                                            show_labels=True), static=True)
        for path, pos, quat, v, f, n, rgba in self.static.geoms:
            rec.log(path, rr.Transform3D(translation=pos, quaternion=write_rrd.wxyz_to_xyzw(quat)), static=True)
            rec.log(path, rr.Mesh3D(vertex_positions=v, triangle_indices=f, vertex_normals=n, albedo_factor=rgba),
                    static=True)
        size = int(meta["image_size"])
        for cam in self.static.cameras:
            rec.log(f"world/cameras/{cam['name']}",
                    rr.Pinhole(focal_length=write_rrd.focal_length(cam["fovy_deg"], size), width=size, height=size,
                               camera_xyz=rr.ViewCoordinates.RUB, image_plane_distance=0.05), static=True)
        for j, joint in enumerate(meta["joint_names"]):
            style = rr.SeriesLines(names=[joint], colors=[write_rrd.JOINT_COLORS[j % 6]])
            rec.log(f"plots/joints/{joint}", style, static=True)
            rec.log(f"plots/actions/{joint}", style, static=True)
        for name in self.goals:
            rec.log(f"plots/distance/{name}", rr.SeriesLines(names=[f"to {name} goal"],
                                                             colors=[write_rrd.GOAL_DIST_COLORS[name]]), static=True)
        rec.log("plots/distance/success_radius", rr.SeriesLines(names=["success radius"], colors=[(120, 120, 120)]),
                static=True)
        rec.log("episode", rr.TextDocument(self.running_card(), media_type=rr.MediaType.MARKDOWN), static=True)

    def running_card(self) -> str:
        c = self.card
        return "\n".join([
            f"# SO-101 live: {c.get('policy_label', c.get('policy', 'VLA'))}",
            "",
            f"**Instruction:** {c.get('instruction', '')}",
            "",
            "| Item | Value |",
            "|---|---|",
            f"| Text vector | {c.get('vector_source', '')} |",
            f"| Meant goal | {c.get('goal') or 'not given'} |",
            f"| Seed | {c.get('seed')} |",
            "| Result | running |",
        ])

    # -- per state -------------------------------------------------------------------------------------------
    def add(self, k: int, state: dict, action: np.ndarray | None) -> None:
        """State k and the action taken in it (None for the last state)."""
        self.buffer.append((k, state, None if action is None else np.asarray(action, np.float32)))
        if len(self.buffer) >= self.flush_every:
            self.flush()

    def flush(self) -> None:
        if not self.buffer:
            return
        rr, rec = self.rr, self.rec
        t = time.perf_counter()
        ks = np.array([b[0] for b in self.buffer])
        times = [rr.TimeColumn(write_rrd.STEP, sequence=ks), rr.TimeColumn(write_rrd.TIMELINE, duration=ks * self.dt)]
        states = [b[1] for b in self.buffer]
        body_pos = np.stack([s["body_pos"] for s in states])
        body_quat = np.stack([s["body_quat_wxyz"] for s in states])
        for i, body in enumerate(self.static.bodies):
            rec.send_columns(write_rrd.body_path(body), indexes=times,
                             columns=rr.Transform3D.columns(translation=body_pos[:, i],
                                                            quaternion=write_rrd.wxyz_to_xyzw(body_quat[:, i])))
        cam_pos = np.stack([s["cam_pos"] for s in states])
        cam_mat = np.stack([s["cam_mat"] for s in states])
        for c, name in enumerate(self.cam_names):
            path = f"world/cameras/{name}"
            rec.send_columns(path, indexes=times,
                             columns=rr.Transform3D.columns(translation=cam_pos[:, c], mat3x3=cam_mat[:, c].reshape(-1, 9)))
            blobs = [s["jpeg"][name] for s in states]
            rec.send_columns(path, indexes=times,
                             columns=rr.EncodedImage.columns(blob=blobs, media_type=["image/jpeg"] * len(blobs)))
        qpos = np.stack([s["qpos"] for s in states]).astype(np.float64)
        for j, joint in enumerate(self.static.meta["joint_names"]):
            rec.send_columns(f"plots/joints/{joint}", indexes=times, columns=rr.Scalars.columns(scalars=qpos[:, j]))
        acted = [(b[0], b[2]) for b in self.buffer if b[2] is not None]
        if acted:
            ak = np.array([a[0] for a in acted])
            a_times = [rr.TimeColumn(write_rrd.STEP, sequence=ak),
                       rr.TimeColumn(write_rrd.TIMELINE, duration=ak * self.dt)]
            actions = np.stack([a[1] for a in acted]).astype(np.float64)
            for j, joint in enumerate(self.static.meta["joint_names"]):
                rec.send_columns(f"plots/actions/{joint}", indexes=a_times,
                                 columns=rr.Scalars.columns(scalars=actions[:, j]))
        cube = np.stack([s["cube"] for s in states]).astype(np.float64)
        for name, pos in self.goals.items():
            d = np.linalg.norm(cube - np.asarray(pos)[None], axis=1)
            rec.send_columns(f"plots/distance/{name}", indexes=times, columns=rr.Scalars.columns(scalars=d))
        rec.send_columns("plots/distance/success_radius", indexes=times,
                         columns=rr.Scalars.columns(scalars=np.full(len(ks), self.static.meta["success_radius"])))
        # The cube path up to the newest state of this flush (one strip for each flush).
        self.cube_path.extend(cube)
        rec.set_time(write_rrd.STEP, sequence=int(ks[-1]))
        rec.set_time(write_rrd.TIMELINE, duration=float(ks[-1] * self.dt))
        rec.log("world/cube_path", rr.LineStrips3D([np.array(self.cube_path)], radii=[0.0015], colors=[(40, 200, 80)]))
        self.buffer.clear()
        self.log_seconds.append(time.perf_counter() - t)

    def finish(self, outcome: dict, verdict: str, timings: dict) -> None:
        """The last flush, the final episode card and the verdict event; then close the sinks."""
        rr, rec = self.rr, self.rec
        self.flush()
        c = self.card
        k = int(outcome["steps"])
        rec.set_time(write_rrd.STEP, sequence=k)
        rec.set_time(write_rrd.TIMELINE, duration=float(k * self.dt))
        ok = verdict == "success"
        rec.log("events", rr.TextLog(f"{verdict.upper()}: cube nearest to the {outcome['nearest']} goal "
                                     f"({outcome['dist'][outcome['nearest']]:.3f} m); meant: {c.get('goal')}",
                                     level="INFO" if ok else "WARN"))
        lines = self.running_card().split("\n")[:-1] + [
            f"| Result | **{verdict}** |",
            f"| Cube at the last step | {outcome['cube']} m |",
            f"| Distance to the left goal | {outcome['dist']['left']:.3f} m |",
            f"| Distance to the right goal | {outcome['dist']['right']:.3f} m |",
            f"| Steps | {k} at {self.dt} s |",
            f"| Embedding (vLLM) | {timings.get('embed_ms', 0):.1f} ms |",
            f"| Action, median | {timings.get('action_p50_ms', 0):.1f} ms |",
            f"| Episode | {timings.get('episode_s', 0):.2f} s |",
        ]
        rec.log("episode", rr.TextDocument("\n".join(lines), media_type=rr.MediaType.MARKDOWN), static=True)
        rec.flush()
        rec.disconnect()

    def abort(self, reason: str) -> None:
        try:
            self.flush()
            self.rec.log("events", self.rr.TextLog(f"STOPPED: {reason}", level="ERROR"))
            self.rec.flush()
        finally:
            self.rec.disconnect()
