# SPDX-License-Identifier: Apache-2.0
"""Figures of perception/: the testbed overview and the object map lesson.

Regenerate: python3 -m tools.readme_figures all --area perception
"""
from __future__ import annotations

from tools.readme_figures.core import E, Entry, G, S, grid, row
from tools.readme_figures.render import Loop

PER = "perception/README.md"
OM = "perception/object_map/README.md"

ENTRIES = [
    Entry(
        PER,
        grid(
            "per-perception-four-stacks", "Four spatial vision stacks feed one arm policy",
            "1. MetricTrail (metrictrail_lab.py) runs streaming local bundle adjustment with soft metric depth and a "
            "zero-init DINOv3 fusion. 3. Click3R takes 1 to 8 sparse clicks and corrects specular and symmetric 3D "
            "errors in a single pass. Both feed 2. Isaac ROS Nvblox (nvblox_lab.py): a 1/z^2 weighted TSDF with "
            "dynamic and people decay, and a 3D ESDF for arm collision optimization. Nvblox and 4. the selective "
            "G-Bispectrum (SO2onDisk wrist-roll invariance, CnonCn 360 degree LiDAR invariance) feed the "
            "collision-free and roll-equivariant B601-DM policy execution.",
            (
                S("mt", "1. MetricTrail", "input", "camera", "BA, metric depth, DINOv3",
                  sub2="metrictrail_lab.py", col=0, row=0),
                S("c3r", "3. Click3R", "input", "pin", "1 to 8 clicks, one pass",
                  sub2="click3r_and_bispectrum_lab.py", col=0, row=1),
                S("bsp", "4. G-Bispectrum", "input", "refresh", "wrist roll, 360° LiDAR",
                  sub2="click3r_and_bispectrum_lab.py", col=0, row=2),
                S("nv", "2. Isaac ROS Nvblox", "step", "layers", "1/z² TSDF, ESDF collision",
                  sub2="nvblox_lab.py", col=1, row=0),
                S("pol", "B601-DM policy", "step", "arm", "collision-free, roll-equivariant", col=2, row=1),
            ),
            (E("mt", "nv"), E("c3r", "nv"), E("nv", "pol"), E("bsp", "pol")),
            pitch=330, margin=190,
        ),
        caption="Read from left to right: MetricTrail and Click3R feed the Nvblox map; the map and the "
                "G-Bispectrum feed the arm policy.",
        note="Mermaid block 0",
    ),
    Entry(
        OM,
        grid(
            "per-object-map-data-flow", "Data flow of the object map lesson",
            "Stage 1, the world (scene.py), gives the truth, the camera pose, the depth and the object ids. Stage 2, "
            "the detector (detector.py), makes noisy detections. The surface map (fundamentals/tsdf_mapping) turns "
            "the depth into a TSDF and a mesh. Stage 3, the object map (tracker.py), keeps tracks with a state. "
            "Stage 4, the logger (rerun_log.py), takes the world, the detections, the tracks and the surface map and "
            "writes one .rrd file with the recording and the blueprint. The Viewer (native or web) shows the file, "
            "stage 5 (query.py) reads it into dataframes, JSON and figures, and compare.py puts two runs into one "
            "recording.",
            (
                S("w", "1. World", "input", "box", "truth, pose, depth, ids", sub2="scene.py", col=0, row=1),
                S("d", "2. Detector", "step", "eye", "noisy detections", sub2="detector.py", col=1, row=1),
                S("m", "Surface map", "step", "layers", "TSDF, mesh", sub2="fundamentals/tsdf_mapping", col=1, row=2),
                S("t", "3. Object map", "step", "track", "tracks with state", sub2="tracker.py", col=2, row=1),
                S("l", "4. Logger", "step", "file_out", "", sub2="rerun_log.py", col=3, row=1),
                S("f", ".rrd file", "data", "film", "recording, blueprint", col=4, row=1),
                S("v", "Viewer", "step", "browser", "native or web", col=5, row=0),
                S("q", "5. Query", "step", "table", "dataframes, JSON, figures", sub2="query.py", col=5, row=1),
                S("c", "Compare", "step", "chart", "two runs, one recording", sub2="compare.py", col=5, row=2),
            ),
            (
                E("w", "d"), E("w", "m", bend="src"), E("d", "t"), E("t", "l"), E("m", "l"),
                E("l", "f"), E("f", "v"), E("f", "q"), E("f", "c"),
            ),
            margin=150,
        ),
        caption="Read from left to right. The arrows above the middle row carry the world and the detections "
                "straight to the logger; one .rrd file feeds the Viewer, the query and the comparison.",
        note="Mermaid block 0",
        loops=(Loop("w", "l", dashed=False, lane=1, via="above"), Loop("d", "l", dashed=False, via="above")),
    ),
    Entry(
        OM,
        grid(
            "per-object-map-entity-tree", "The entity tree of a recording",
            "The root / is the map frame with z up; it holds an AnnotationContext and ViewCoordinates. Its children "
            "are /seen, /map/mesh (Mesh3D), /belief, /eval/ghosts (Points3D), /truth, /metrics/... (Scalars) and "
            "/log/tracks (TextLog). /seen has /seen/camera (Transform3D and Pinhole) with the depth (DepthImage), "
            "the segmentation (SegmentationImage) and the boxes (Boxes2D), and /seen/detections (Points3D and "
            "confidence). /belief has /belief/objects/007 (Transform3D, ObjectTrack, StateChange) with its shape "
            "(Boxes3D, Ellipsoids3D or Cylinders3D), its uncertainty (Ellipsoids3D) and its tag (Points3D with the "
            "label), and /belief/associations (LineStrips3D). /truth has its own AnnotationContext (white) and "
            "/truth/objects/box_a (Transform3D, ObjectTruth) with a wireframe shape.",
            (
                S("r", "/ (root)", "input", "map", "map frame, z up", sub2="AnnotationContext, ViewCoordinates",
                  col=0, row=3),
                S("seen", "/seen", "step", "eye", "the robot, one frame", col=1, row=0),
                S("mesh", "/map/mesh", "data", "layers", "", sub2="Mesh3D", col=1, row=1),
                S("bel", "/belief", "step", "track", "the robot, over time", col=1, row=2),
                S("ev", "/eval/ghosts", "data", "points", "", sub2="Points3D", col=1, row=3),
                S("tru", "/truth", "step", "cube_check", "own context: white", sub2="AnnotationContext",
                  col=1, row=4),
                S("met", "/metrics/...", "data", "chart", "", sub2="Scalars", col=1, row=5),
                S("log", "/log/tracks", "data", "doc", "", sub2="TextLog", col=1, row=6),
                S("cam", "/seen/camera", "step", "camera", "", sub2="Transform3D, Pinhole", col=2, row=0),
                S("img", "Image layers", "data", "layers", "depth, segmentation, boxes",
                  sub2="DepthImage, SegmentationImage, Boxes2D", col=3, row=0),
                S("det", "/seen/detections", "data", "points", "with confidence", sub2="Points3D", col=2, row=1),
                S("obj", "/belief/objects/007", "step", "box", "one track",
                  sub2="Transform3D, ObjectTrack, StateChange", col=2, row=2),
                S("parts", "Shape, uncertainty, tag", "data", "cube_check", "tag: Points3D, the label",
                  sub2="Boxes3D, Ellipsoids3D, Cylinders3D", col=3, row=2),
                S("asc", "/belief/associations", "data", "graph", "", sub2="LineStrips3D", col=2, row=3),
                S("box", "/truth/objects/box_a", "step", "box", "", sub2="Transform3D, ObjectTruth", col=2, row=4),
                S("wire", "Shape", "data", "cube_check", "wireframe", col=3, row=4),
            ),
            (
                E("r", "seen", bend="src"), E("r", "mesh", bend="src"), E("r", "bel", bend="src"),
                E("r", "ev", bend="src"), E("r", "tru", bend="src"), E("r", "met", bend="src"),
                E("r", "log", bend="src"),
                E("seen", "cam"), E("cam", "img"), E("seen", "det"),
                E("bel", "obj"), E("obj", "parts"), E("bel", "asc"),
                E("tru", "box"), E("box", "wire"),
            ),
            pitch=380, margin=190,
        ),
        caption="Read from left to right: each arrow goes from an entity to its child. The blue lines name the "
                "Rerun types that the entity holds.",
        note="Mermaid block 1",
    ),
    Entry(
        OM,
        grid(
            "per-object-map-tracker-step", "The five steps of the tracker in each frame",
            "The detections of the frame first pass a filter: a detection with a score below 0.25, cut by the image "
            "border, or outside the workspace is ignored. 1. Predict: each track gets a little more uncertain. "
            "2. Gate and associate: pairs need a squared distance below 11.34; the Hungarian algorithm finds the "
            "smallest total. Then three branches: 3. update the paired tracks (position, size, class belief); 4. a "
            "track with no detection counts a miss only if the object is in view; 5. a detection with no track "
            "starts a new tentative track. All three go to the state machine.",
            (
                S("a", "Detections", "input", "points", "of the frame", col=0, row=1),
                S("i", "Ignore", "guard", "funnel", "score < 0.25, cut, outside", col=1, row=1),
                S("p", "1. Predict", "step", "clock", "a bit more uncertain", col=2, row=1),
                S("g", "2. Gate, associate", "step", "matrix", "d² < 11.34, Hungarian", col=3, row=1),
                S("u", "3. Update", "step", "refresh", "position, size, class", col=4, row=0),
                S("m", "4. No detection", "step", "eye", "a miss only if in view", col=4, row=1),
                S("n", "5. No track", "step", "flag", "new tentative track", col=4, row=2),
                S("s", "State machine", "step", "graph", "tentative, confirmed, lost", col=5, row=1),
            ),
            (
                E("a", "i"), E("i", "p"), E("p", "g"), E("g", "u"), E("g", "m"), E("g", "n"),
                E("u", "s"), E("m", "s"), E("n", "s"),
            ),
            pitch=270,
        ),
        caption="Read from left to right: the filter, the prediction and the association, then three branches "
                "that all feed the state machine.",
        note="Mermaid block 2",
    ),
    Entry(
        OM,
        grid(
            "per-object-map-track-states", "The life of a track",
            "A detection with no track starts a tentative track. 3 hits in the first 5 chances confirm it; 3 "
            "misses, or no hit for 20 frames, end it. A confirmed track becomes lost after 3 misses in a row while "
            "the object is in view. One hit makes a lost track confirmed again; 8 misses in a row, in view, end it.",
            (
                S("s0", "start", "data", "flag", col=0, row=0),
                S("ten", "Tentative", "step", "exercise", "a pencil entry", col=1, row=0),
                S("con", "Confirmed", "step", "cube_check", "an ink entry", col=2, row=0),
                S("lost", "Lost", "step", "search", col=3, row=0),
                S("e1", "end", "data", "lock", col=1, row=1),
                S("e2", "end", "data", "lock", col=3, row=1),
            ),
            (
                E("s0", "ten", "detection with no track"), E("ten", "con", "3 hits in the first 5 chances"),
                E("con", "lost", "3 misses in a row, in view"),
            ),
            pitch=400, margin=250,
        ),
        caption="Read from left to right: the labels on the arrows are the rules that move a track from one "
                "state to the next.",
        note="Mermaid block 3",
        loops=(
            Loop("lost", "con", "one hit", dashed=False, via="above"),
            Loop("ten", "e1", "3 misses, or no hit for 20 frames", dashed=False),
            Loop("lost", "e2", "8 misses in a row, in view", dashed=False),
        ),
    ),
    Entry(
        OM,
        row(
            "per-object-map-laptop-tunnel", "From the laptop browser to the recording server",
            "The browser on the laptop opens http://127.0.0.1:PORT. An ssh -N -L PORT:localhost:PORT tunnel "
            "carries it through the jump host, a login node, to the server node, which accepts sshd only while your "
            "job runs there. The server listens on 127.0.0.1:PORT, way A or way B.",
            S("b", "Browser", "input", "browser", "http://127.0.0.1:PORT"),
            S("t", "Tunnel", "step", "lock", "ssh -N -L PORT:localhost:PORT"),
            S("j", "Jump host", "step", "cloud", "a login node"),
            S("n", "Server node", "step", "cpu", "sshd, only with your job"),
            S("s", "Server", "step", "server", "127.0.0.1:PORT, way A or B"),
            pitch=300,
        ),
        caption="Read from left to right: the request goes from the laptop through one tunnel to the server.",
        note="Mermaid block 4",
    ),
]
