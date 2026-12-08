"""A map from lidar scans at known poses, and the upstream rule that compares two maps.

Upstream builds its map with slam_toolbox (tutorial 14): that tool also finds the pose of each
scan. This module does the half that is left when the poses are known: each scan end marks a
cell, and each beam clears the cells that it crosses. The comparison rule is the rule of
upstream `isaac/14_slam.py:147-162`.
"""

import numpy as np

from . import room, sensors


class ScanMap:
    def __init__(self, resolution=room.MAP_RESOLUTION, origin=room.MAP_ORIGIN, shape=room.MAP_SHAPE):
        self.resolution, self.origin, self.shape = resolution, origin, shape
        self.hits, self.passes = np.zeros(shape, dtype=int), np.zeros(shape, dtype=int)

    def _cells(self, xy):
        col = np.floor((xy[:, 0] - self.origin[0]) / self.resolution).astype(int)
        row = np.floor((xy[:, 1] - self.origin[1]) / self.resolution).astype(int)
        inside = (row >= 0) & (col >= 0) & (row < self.shape[0]) & (col < self.shape[1])
        return row[inside], col[inside]

    def add_scan(self, ranges, lidar_pose, naive=False):
        """Adds one scan taken at lidar_pose = (x, y, yaw).

        naive=True reads each finite number as a distance, also the -1 of a beam without return.
        """
        ends = sensors.scan_points(ranges, lidar_pose, naive=naive)
        np.add.at(self.hits, self._cells(ends), 1)
        start = np.array(lidar_pose[:2])
        length = np.linalg.norm(ends - start, axis=1)
        steps = np.arange(0.0, 1.0, self.resolution / 2.0 / max(length.max(), 1e-6))[:, None, None]
        along = start + steps * (ends - start)  # points on each beam, before its end
        keep = np.linalg.norm(along - start, axis=2) < (length - self.resolution)[None, :]
        crossed = np.zeros(self.shape, dtype=bool)
        crossed[self._cells(along[keep])] = True
        self.passes += crossed

    def occupied(self, min_hits=3, share=0.3):
        """A cell is occupied when beams ended there often, and not only passed through."""
        return (self.hits >= min_hits) & (self.hits > share * (self.hits + self.passes))

    def free(self):
        return (self.passes > 0) & ~self.occupied()


def dilate(mask, cells):
    out = mask.copy()
    for dy in range(-cells, cells + 1):
        for dx in range(-cells, cells + 1):
            out |= np.roll(np.roll(mask, dy, axis=0), dx, axis=1)
    return out


def compare_maps(built, truth, truth_free, tolerance=0.10, resolution=room.MAP_RESOLUTION, origin=room.MAP_ORIGIN):
    """(precision, recall) of the occupied cells of `built` against `truth`.

    precision  share of the built wall cells that are on a true wall, within the tolerance
    recall     share of the true wall faces that the built map has, within the tolerance.
               A wall face is an occupied cell next to free space inside the room.
    """
    n = int(round(tolerance / resolution))
    precision = float(dilate(truth, n)[built].mean()) if built.any() else 0.0
    rows, cols = np.indices(truth.shape)
    x, y = origin[0] + (cols + 0.5) * resolution, origin[1] + (rows + 0.5) * resolution
    inside = (x > room.ROOM_X[0]) & (x < room.ROOM_X[1]) & (y > room.ROOM_Y[0]) & (y < room.ROOM_Y[1])
    faces = truth & dilate(truth_free & inside, 1)
    recall = float(dilate(built, n)[faces].mean())
    return precision, recall
