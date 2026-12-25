"""A map file that is damaged must stop the start, or a part of the walls is not filtered."""

import numpy as np
import pytest

from nuuops_perception.detection.map_file_reader import MapFileReader

HEADER = "2D-Map-Ex4\nMinPos: -40 0\nNumPoints: {count}\nResolution: 20\n"
# The object list can hold any text, and the lines are not points.
OBJECTS = 'Cairn: Goal 100 200 0.0 "" ICON "Lab"\nLineNumPoints: 7\nLINES\n0 0 100 0\n'


def write_map(directory, count, points):
    path = directory / "test.map"
    path.write_text(HEADER.format(count=count) + OBJECTS + "DATA\n" + points)
    return path


def test_points_of_the_data_section_are_returned(tmp_path):
    path = write_map(tmp_path, 3, "-40 0\n20 60\n40 -80\n")

    points_mm = MapFileReader(path).read_points_mm()

    np.testing.assert_array_equal(points_mm, [[-40, 0], [20, 60], [40, -80]])


@pytest.mark.parametrize(
    ("count", "points"),
    [
        (3, "0 0\n20 0\n"),
        (1, "0 0\n20 0\n"),
        (0, ""),
        (2, "0 0\n20 x\n"),
        (2, "0 0\n20 0 5\n"),
        (2, "0 0\n20 nan\n"),
        ("many", "0 0\n"),
    ],
    ids=["cut off", "too many", "no points", "not a number", "three values", "nan", "bad count"],
)
def test_damaged_points_are_refused(tmp_path, count, points):
    path = write_map(tmp_path, count, points)

    with pytest.raises(ValueError, match=str(path)):
        MapFileReader(path).read_points_mm()


@pytest.mark.parametrize(
    "content",
    [b"", b"NumPoints: 1\nDATA\n0 0\n", b"2D-Map-Ex4\nDATA\n0 0\n", b"2D-Map-Ex4\nNumPoints: 1\n"],
    ids=["empty", "other file type", "no point count", "no data section"],
)
def test_file_without_the_map_format_is_refused(tmp_path, content):
    path = tmp_path / "test.map"
    path.write_bytes(content)

    with pytest.raises(ValueError, match=str(path)):
        MapFileReader(path).read_points_mm()


def test_file_that_cannot_be_read_is_refused(tmp_path):
    path = tmp_path / "missing.map"

    with pytest.raises(ValueError, match=str(path)):
        MapFileReader(path).read_points_mm()


def test_text_in_another_encoding_does_not_stop_the_read(tmp_path):
    path = tmp_path / "test.map"
    path.write_bytes(b'2D-Map-Ex4\nNumPoints: 1\nCairn: "K\xe4yt\xe4v\xe4"\nDATA\n20 40\n')

    np.testing.assert_array_equal(MapFileReader(path).read_points_mm(), [[20, 40]])
