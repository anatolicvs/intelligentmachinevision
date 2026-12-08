"""Tests of the pure functions of check_web_viewer.py. They start no browser and no server."""

from __future__ import annotations

import numpy as np

from perception.object_map import check_web_viewer as cw
from perception.object_map.rerun_log import CLASS_COLORS, FRAME, STATE_COLORS


def test_the_way_b_url_is_the_url_that_rerun_prints():
    # the line of the rerun log, measured: third_party/_digests/rerun.md, section 5.2
    assert cw.way_b_url(9190, 9877) == "http://127.0.0.1:9190?url=rerun%2Bhttp%3A%2F%2Flocalhost%3A9877%2Fproxy"
    # a tunnel with other local ports changes the two numbers and nothing else
    assert cw.way_b_url(19190, 19877) == "http://127.0.0.1:19190?url=rerun%2Bhttp%3A%2F%2Flocalhost%3A19877%2Fproxy"


def test_the_way_a_url_quotes_the_path_of_the_recording():
    assert cw.way_a_url(9100) == "http://127.0.0.1:9100/"
    assert cw.way_a_url(9100, "object_map_seed0.rrd") == "http://127.0.0.1:9100/?rrd=object_map_seed0.rrd"
    assert cw.way_a_url(9100, "sweep/m3/a b.rrd") == "http://127.0.0.1:9100/?rrd=sweep%2Fm3%2Fa%20b.rrd"


def test_only_loopback_urls_need_no_network():
    assert cw.is_loopback_url("http://127.0.0.1:9100/viewer/index.js")
    assert cw.is_loopback_url("http://localhost:9877/rerun.sdk_comms.v1alpha1.MessageProxyService/ReadMessages")
    assert cw.is_loopback_url("data:image/png;base64,AAAA")
    assert not cw.is_loopback_url("https://us.i.posthog.com/batch")
    assert not cw.is_loopback_url("http://gpu-node-1.example.org:9100/")


def test_listening_ports_reads_ss():
    text = ("State  Recv-Q Send-Q Local Address:Port  Peer Address:Port\n"
            "LISTEN 0      5          127.0.0.1:9100       0.0.0.0:*\n"
            "LISTEN 0      1024         0.0.0.0:9877       0.0.0.0:*\n"
            "LISTEN 0      128             [::]:22            [::]:*\n")
    ports = cw.listening_ports(text)
    assert ports[9100] == {"127.0.0.1"}
    assert ports[9877] == {"0.0.0.0"}
    assert ports[22] == {"[::]"}
    assert 9190 not in ports


def test_the_constants_are_the_constants_of_the_lab():
    assert cw.FRAME == FRAME
    assert cw.MAP_COLORS == {"box blue": CLASS_COLORS[1], "ball orange": CLASS_COLORS[2], "can aqua": CLASS_COLORS[3],
                             "confirmed green": STATE_COLORS[11]}
    assert cw.NATIVE_MAP.is_file() and cw.NATIVE_WINDOW.is_file()


def test_protobuf_requests_have_the_bytes_of_the_proto_file():
    # ViewerControlRequest: get_state = 3, save_screenshot = 5, set_time_cursor = 6 (viewer_control.proto)
    assert cw.encode_get_state() == bytes([0x1A, 0x00])
    assert cw.encode_screenshot() == bytes([0x2A, 0x00])
    assert cw.encode_screenshot("ab") == bytes([0x2A, 0x04, 0x0A, 0x02]) + b"ab"
    # set_time_cursor{timeline{name "frame"}, time{88}, play_state paused}
    expected = bytes([0x32, 0x0F, 0x12, 0x07, 0x0A, 0x05]) + b"frame" + bytes([0x1A, 0x02, 0x08, 88, 0x28, 0x01])
    assert cw.encode_set_time(FRAME, 88) == expected
    request = cw.decode_message(cw.decode_message(cw.encode_set_time(FRAME, 300, paused=False))[6][0])
    assert cw.decode_message(request[3][0])[1] == [300]  # a varint with two bytes
    assert 5 not in request


def _state_response(cursor: int, last: int, loading: bool = False, report: str = "") -> bytes:
    """A ViewerControlResponse{get_state} as the Viewer sends it, built with the same field numbers."""
    f = cw._field
    timeline = f(1, f(1, b"frame")) + f(2, 1) + f(3, f(1, 0) + f(2, last))
    time_cursor = f(1, f(1, b"frame")) + f(2, 1) + f(3, f(1, cursor) if cursor else b"")
    recording = f(1, b"recording:object_map:abc") + f(2, timeline) + f(3, time_cursor) + f(5, 1)
    view = f(1, b"view-1") + f(2, b"3D") + f(3, b"Map") + f(5, 1)
    if report:
        view += f(6, f(1, b"error") + f(2, report.encode()))
    state = f(1, b"about:recording") + f(2, b"recording:object_map:abc") + f(3, recording) + f(5, view) + f(6, b"0.44.0")
    if loading:
        state += f(7, f(1, b"object_map_seed0.rrd") + f(2, b"loading"))
    return f(3, state)


def test_parse_state_reads_recording_cursor_and_views():
    state = cw.parse_state(_state_response(cursor=88, last=119))
    rec = cw.active_recording(state)
    assert state["viewer_version"] == "0.44.0"
    assert rec["timelines"] == {"frame": [0, 119]}
    assert (rec["cursor_timeline"], rec["cursor_time"], rec["play_state"]) == ("frame", 88, "paused")
    assert state["views"] == [{"view_id": "view-1", "class": "3D", "name": "Map", "visible": True, "reports": []}]
    assert cw.has_data(state, FRAME, 119)
    assert not cw.has_data(state, FRAME, 120)  # the timeline is too short: the data is not complete
    assert not cw.has_data(cw.parse_state(_state_response(88, 119, loading=True)), FRAME, 119)
    # proto3 sends no zero: a cursor at frame 0 has an empty time message
    assert cw.active_recording(cw.parse_state(_state_response(cursor=0, last=119)))["cursor_time"] == 0


def test_a_negative_time_is_a_ten_byte_varint():
    assert cw._int64(cw.decode_message(cw._field(1, -5))[1][0]) == -5


def test_the_js_state_of_way_a_gets_the_same_form():
    js = {"activeStoreId": "recording:object_map:abc", "viewerVersion": "0.44.0", "loading": [],
          "recordings": [{"storeId": "recording:object_map:abc", "playState": "paused",
                          "currentTime": {"timeline": "frame", "time": 88},
                          "timelines": [{"name": "frame", "timeRange": {"start": 0, "end": 119}},
                                        {"name": "sim_time"}]}],
          "views": [{"viewId": "view-1", "class": "3D", "name": "Map", "visible": True, "reports": []}]}
    state = cw.normalize_js_state(js)
    proto = cw.parse_state(_state_response(cursor=88, last=119))
    assert state["views"] == proto["views"]
    assert cw.active_recording(state)["timelines"]["frame"] == [0, 119]
    assert cw.active_recording(state)["timelines"]["sim_time"] is None
    assert cw.active_recording(state)["cursor_time"] == 88


def _scene(shift: int = 0, background: int = 12) -> np.ndarray:
    """A dark picture with a gray table and one patch of each lab color."""
    picture = np.full((180, 280, 3), background, dtype=np.uint8)
    picture[60:140, 60 + shift:220 + shift] = (150, 150, 160)
    for index, color in enumerate([CLASS_COLORS[1], CLASS_COLORS[2], CLASS_COLORS[3], STATE_COLORS[11]]):
        picture[80:100, 80 + shift + 30 * index:95 + shift + 30 * index] = color
    return picture


def test_a_flat_picture_and_a_drawn_picture():
    flat = np.full((90, 160, 3), 13, dtype=np.uint8)
    assert cw.is_flat(cw.image_stats(flat))
    stats = cw.image_stats(flat)
    assert (stats["width"], stats["height"], stats["distinct_colors"], stats["top_color_share"]) == (160, 90, 1, 1.0)
    noise = np.random.default_rng(0).integers(0, 255, size=(90, 160, 3), dtype=np.uint8)
    assert not cw.is_flat(cw.image_stats(noise))
    # a picture with one small label on a flat background is still "flat"
    label = flat.copy()
    label[40:44, 70:90] = 200
    assert cw.is_flat(cw.image_stats(label))


def test_color_share_counts_the_pixels_near_a_color():
    picture = _scene()
    assert cw.color_share(picture, CLASS_COLORS[1]) == (20 * 15) / (180 * 280)
    assert cw.color_share(picture, (255, 0, 255)) == 0.0


def test_the_same_scene_matches_and_an_empty_view_does_not():
    native = _scene()
    assert cw.view_similarity(native, native) > 0.999
    brighter = _scene(shift=4, background=30)  # another renderer: other gray, a few pixels of shift
    result = cw.compare_with_native(brighter, native)
    assert result["ok"] and result["similarity"] > 0.9
    empty = np.full_like(native, 12)
    assert not cw.compare_with_native(empty, native)["ok"]
    no_objects = native.copy()
    no_objects[80:100] = (150, 150, 160)  # the table with no object on it: the layout matches, the colors do not
    result = cw.compare_with_native(no_objects, native)
    assert result["similarity"] > 0.8 and not result["ok"]


def test_error_screens_are_found():
    assert cw.find_failure_text("The viewer did not start: Error: webgl2 not available") == \
        ["webgl2 not available", "The viewer did not start"]
    assert cw.find_failure_text("Robot Recordings\nRerun web viewer 0.44.0\nobject_map_seed0.rrd") == []


def _report(**changes) -> dict:
    report = {"graphics": {"webgl2": "ANGLE (SwiftShader)", "webgpu": None}, "page_text": "Robot Recordings",
              "console_errors": [], "canvas_stats": {"distinct_colors": 9000, "top_color_share": 0.4},
              "state": cw.parse_state(_state_response(cursor=88, last=119)), "compare": {"ok": True, "similarity": 0.95}}
    report.update(changes)
    return report


def test_judge_passes_a_good_run_and_names_each_failure():
    assert all(ok for _, ok, _ in cw.judge(_report(), 88))

    def failed(report: dict, frame: int = 88) -> list[str]:
        return [name for name, ok, _ in cw.judge(report, frame) if not ok]

    assert failed(_report(), frame=40) == ["the time cursor is at frame 40, paused"]
    assert failed(_report(graphics={"webgl2": None, "webgpu": None})) == ["the browser gives WebGL2 or WebGPU"]
    assert failed(_report(page_text="Rerun has crashed.")) == ["the page is no error screen"]
    assert failed(_report(canvas_stats={"distinct_colors": 3, "top_color_share": 0.99})) == \
        ["the canvas is not one flat color"]
    assert failed(_report(state=cw.parse_state(_state_response(88, 119, report="no data")))) == \
        ["each view reports no problem"]
    assert failed(_report(compare={"ok": False, "similarity": 0.1})) == ["the 3D view matches the native screenshot"]
    assert len(failed(_report(state={}, compare=None))) == 4  # no recording, no cursor, no views, no comparison
