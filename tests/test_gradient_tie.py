# SPDX-License-Identifier: MIT
from __future__ import annotations

import numpy as np


def _fill(rows):
    m = np.zeros((40, 40), bool)
    m[rows, 5:35] = True
    return m


def _entry(key, seed, fill, gradient):
    members = [seed, seed + 1] if gradient else None
    return ((key, 10.0), seed, fill, None, None, [[0, 0, 8]], members, [])


def test_a_gradient_that_holds_the_plain_fill_and_scores_as_well_is_chosen() -> None:
    from telopscope.layers import _prefer_gradient_of_seed

    plain = _entry(1000.0, 3, _fill(slice(12, 30)), False)
    gradient = _entry(990.0, 3, _fill(slice(8, 30)), True)
    other = _entry(500.0, 7, _fill(slice(0, 5)), False)
    out = _prefer_gradient_of_seed([plain, other, gradient])
    assert out[0] is gradient, "明るい端まで含むグラデの塗りを選んでいない"
    assert out[1:] == [plain, other]


def test_a_plain_fill_stays_when_the_gradient_is_weaker_apart_from_another_seed_or_adds_only_crumbs() -> None:
    from telopscope.layers import _prefer_gradient_of_seed

    plain = _entry(1000.0, 3, _fill(slice(12, 30)), False)
    weaker = _entry(900.0, 3, _fill(slice(8, 30)), True)
    apart = _entry(995.0, 3, _fill(slice(14, 34)), True)
    other_seed = _entry(999.0, 4, _fill(slice(8, 30)), True)
    edge = _fill(slice(12, 30))
    edge[11, 5:8] = True
    crumbs = _entry(999.0, 3, edge, True)
    for cand in (weaker, apart, other_seed, crumbs):
        assert _prefer_gradient_of_seed([plain, cand])[0] is plain


def test_a_border_the_plain_fill_found_sharp_stays_a_border_of_its_gradient() -> None:
    from telopscope.layers import _with_plain_sharp

    runs = [[1, 0, 8], [0, 9, 25]]
    assert _with_plain_sharp([], runs, {1}) == [[1, 0, 8]]
    assert _with_plain_sharp([], runs, set()) == []
    assert _with_plain_sharp([], runs, {0}) == []
