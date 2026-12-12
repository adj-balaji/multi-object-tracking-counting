from src.motcount.counting import LineCounter

A, B = (0, 100), (200, 100)   # horizontal line y=100


def test_crossing_counted_once_with_direction():
    c = LineCounter(A, B)
    assert c.update(1, (50, 80)) is None
    assert c.update(1, (50, 120)) == "in"
    assert c.total == 1 and c.count_in == 1


def test_jitter_back_and_forth_not_double_counted():
    c = LineCounter(A, B)
    for y in (80, 120, 90, 130, 95, 110):
        c.update(7, (50, y))
    assert c.total == 1


def test_fast_object_skipping_over_line_is_counted():
    c = LineCounter(A, B)
    c.update(2, (10, 10)); c.update(2, (10, 190))
    assert c.total == 1 and c.count_out == 1 or c.count_in == 1


def test_crossing_outside_segment_ignored():
    c = LineCounter((0, 100), (100, 100))
    c.update(3, (150, 80)); c.update(3, (150, 120))
    assert c.total == 0


def test_distinct_ids_counted_separately():
    c = LineCounter(A, B)
    for tid in (1, 2, 3):
        c.update(tid, (50, 80)); c.update(tid, (50, 120))
    assert c.total == 3
