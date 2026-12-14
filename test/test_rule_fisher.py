# -*- encoding: utf-8 -*-
"""W3 Phase 3 Fisher 2×2 向量化用例：数值等价、边界、rule_cut_search 调用点。

数值门槛（docs/plans/w3-rule-mining.md §6.2）：
* |p_vec − p_scipy| ≤ 1e-9；
* p_scipy > 1e-6 时相对误差 ≤ 1e-8；
* 决策 p<t 在 |p_scipy−t|≤1e-9 带外 100% 一致；
* 退化/边界逐位相等（1.0）。
"""

import inspect

import numpy as np
import pytest
from scipy.stats import fisher_exact

from syriskmodels.scorecard.core.kernels import (
    _fisher_two_sided_vec,
    rule_cut_search,
)

#: #11 spike 用 woebin(lift=0) 捕获的 114 张真实候选表，四格按
#: [[good_left, bad_left], [good_right, bad_right]] 展开成 (a,b,c,d)。
REAL_TABLES = [
    (1257, 1246, 23816, 23681), (2522, 2479, 22551, 22448), (3790, 3707, 21283, 21220), (5043, 4959, 20030, 19968),
    (6272, 6227, 18801, 18700), (7478, 7521, 17595, 17406), (8725, 8775, 16348, 16152), (9948, 10052, 15125, 14875),
    (11217, 11283, 13856, 13644), (12485, 12515, 12588, 12412), (13717, 13782, 11356, 11145), (14973, 15027, 10100, 9900),
    (16245, 16254, 8828, 8673), (17458, 17543, 7615, 7384), (18726, 18773, 6347, 6154), (20019, 19981, 5054, 4946),
    (21324, 21178, 3749, 3749), (22571, 22431, 2502, 2496), (23842, 23652, 1231, 1275), (1268, 1233, 23805, 23694),
    (2505, 2494, 22568, 22433), (3732, 3768, 21341, 21159), (5000, 5001, 20073, 19926), (6291, 6207, 18782, 18720),
    (7546, 7453, 17527, 17474), (8739, 8762, 16334, 16165), (10004, 9997, 15069, 14930), (11282, 11217, 13791, 13710),
    (12558, 12442, 12515, 12485), (13802, 13697, 11271, 11230), (15081, 14919, 9992, 10008), (16332, 16166, 8741, 8761),
    (17612, 17390, 7461, 7537), (18854, 18645, 6219, 6282), (20118, 19881, 4955, 5046), (21348, 21146, 3725, 3781),
    (22575, 22423, 2498, 2504), (23839, 23659, 1234, 1268), (1235, 1267, 23838, 23660), (2532, 2471, 22541, 22456),
    (3781, 3720, 21292, 21207), (5063, 4938, 20010, 19989), (6323, 6178, 18750, 18749), (7538, 7462, 17535, 17465),
    (8782, 8719, 16291, 16208), (9994, 10009, 15079, 14918), (11283, 11216, 13790, 13711), (12528, 12472, 12545, 12455),
    (13773, 13726, 11300, 11201), (15004, 14996, 10069, 9931), (16285, 16215, 8788, 8712), (17540, 17460, 7533, 7467),
    (18837, 18660, 6236, 6267), (20044, 19956, 5029, 4971), (21276, 21227, 3797, 3700), (22511, 22492, 2562, 2435),
    (23837, 23660, 1236, 1267), (1245, 1255, 23828, 23672), (2437, 2566, 22636, 22361), (3691, 3812, 21382, 21115),
    (4958, 5040, 20115, 19887), (6186, 6314, 18887, 18613), (7462, 7539, 17611, 17388), (8685, 8812, 16388, 16115),
    (9980, 10020, 15093, 14907), (11240, 11260, 13833, 13667), (12514, 12486, 12559, 12441), (13776, 13724, 11297, 11203),
    (15016, 14985, 10057, 9942), (16284, 16215, 8789, 8712), (17518, 17482, 7555, 7445), (18841, 18658, 6232, 6269),
    (20091, 19910, 4982, 5017), (21364, 21139, 3709, 3788), (22574, 22427, 2499, 2500), (23836, 23660, 1237, 1267),
    (1240, 1262, 23833, 23665), (2493, 2503, 22580, 22424), (3791, 3713, 21282, 21214), (5073, 4927, 20000, 20000),
    (6340, 6162, 18733, 18765), (7558, 7442, 17515, 17485), (8793, 8708, 16280, 16219), (10025, 9975, 15048, 14952),
    (11306, 11195, 13767, 13732), (12527, 12473, 12546, 12454), (13758, 13740, 11315, 11187), (14984, 15016, 10089, 9911),
    (16276, 16224, 8797, 8703), (17521, 17479, 7552, 7448), (18798, 18703, 6275, 6224), (20093, 19907, 4980, 5020),
    (21348, 21150, 3725, 3777), (22585, 22413, 2488, 2514), (23819, 23681, 1254, 1246), (1255, 1248, 23818, 23679),
    (2518, 2477, 22555, 22450), (3707, 3788, 21366, 21139), (4985, 5015, 20088, 19912), (6232, 6267, 18841, 18660),
    (7479, 7520, 17594, 17407), (8759, 8738, 16314, 16189), (10010, 9989, 15063, 14938), (11245, 11256, 13828, 13671),
    (12491, 12509, 12582, 12418), (13743, 13756, 11330, 11171), (14995, 15004, 10078, 9923), (16257, 16243, 8816, 8684),
    (17514, 17487, 7559, 7440), (18776, 18724, 6297, 6203), (20016, 19985, 5057, 4942), (21278, 21223, 3795, 3704),
    (22548, 22452, 2525, 2475), (23796, 23704, 1277, 1223),

]

BOUNDARY_TABLES = [
    (0, 5, 5, 5), (5, 0, 5, 5), (5, 5, 0, 5), (5, 5, 5, 0),
    (1, 0, 0, 1), (0, 1, 1, 0), (54, 0, 37, 17), (19, 60, 1, 2),
    (0, 0, 5, 5), (5, 5, 0, 0), (0, 5, 0, 5), (5, 0, 5, 0),
    (1, 999, 999, 1), (1, 5000, 50, 1), (2, 0, 0, 5000),
    (1257, 1246, 23816, 23681), (2522, 2479, 22551, 22448),
    (1000, 4000, 10000, 35000), (20000, 5000, 3000, 22000),
    (25000, 0, 0, 25000),
    (100, 4900, 4900, 100), (50, 9950, 9950, 50), (10, 9990, 9990, 10),
    (500, 4500, 4500, 500), (1, 99999, 99999, 1),
]


def _random_tables(seed=20261214):
    rng = np.random.default_rng(seed)
    rows = []
    for cnt, hi in ((600, 20), (600, 200), (600, 5000), (300, 50000), (100, 200000)):
        for _ in range(cnt):
            while True:
                n = int(rng.integers(4, hi + 1))
                a = int(rng.integers(0, n + 1))
                b = int(rng.integers(0, n - a + 1))
                rest = n - a - b
                c = int(rng.integers(0, rest + 1))
                d = rest - c
                if min(a + b, c + d, a + c, b + d) > 0:
                    rows.append((a, b, c, d))
                    break
    return np.asarray(rows, dtype=np.int64)


def _vs_scipy(tabs):
    t = np.asarray(tabs, dtype=np.int64)
    vec = _fisher_two_sided_vec(t[:, 0], t[:, 1], t[:, 2], t[:, 3])
    ref = np.array([fisher_exact([[int(a), int(b)], [int(c), int(d)]]).pvalue
                    for a, b, c, d in t])
    return vec, ref


def test_fisher_vec_matches_scipy_random():
    tabs = _random_tables()
    assert len(tabs) >= 2000
    vec, ref = _vs_scipy(tabs)
    diff = np.abs(vec - ref)
    assert diff.max() <= 1e-9
    big = ref > 1e-6
    assert (diff[big] / ref[big]).max() <= 1e-8
    assert ((vec == 0) == (ref == 0)).all()
    for t in (0.01, 0.05, 0.1, 0.2, 0.3, 0.5):
        band = np.abs(ref - t) <= 1e-9
        assert int((((vec < t) != (ref < t)) & ~band).sum()) == 0


def test_fisher_vec_matches_scipy_boundary():
    vec, ref = _vs_scipy(BOUNDARY_TABLES)
    assert np.abs(vec - ref).max() <= 1e-9
    big = ref > 1e-6
    assert (np.abs(vec - ref)[big] / ref[big]).max() <= 1e-8
    assert ((vec == 0) == (ref == 0)).all()


def test_fisher_vec_real_candidate_tables():
    assert len(REAL_TABLES) == 114
    vec, ref = _vs_scipy(REAL_TABLES)
    assert np.abs(vec - ref).max() <= 1e-9
    assert (np.abs(vec - ref) / ref).max() <= 1e-8


def test_fisher_vec_degenerate_and_edges():
    degen = [(0, 0, 5, 5), (5, 5, 0, 0), (0, 5, 0, 5), (5, 0, 5, 0)]
    t = np.asarray(degen, dtype=np.int64)
    got = _fisher_two_sided_vec(t[:, 0], t[:, 1], t[:, 2], t[:, 3])
    assert (got == 1.0).all()
    assert all(fisher_exact([[a, b], [c, d]]).pvalue == 1.0 for a, b, c, d in degen)
    empty = _fisher_two_sided_vec([], [], [], [])
    assert empty.shape == (0,)
    ext = np.asarray([(100, 4900, 4900, 100), (1, 99999, 99999, 1)], dtype=np.int64)
    pv = _fisher_two_sided_vec(ext[:, 0], ext[:, 1], ext[:, 2], ext[:, 3])
    assert np.isfinite(pv).all() and (pv < 1e-10).all()


def test_rule_cut_search_vec_matches_scipy():
    rng = np.random.default_rng(7)
    compared = 0
    for _ in range(30):
        good = rng.integers(1, 300, 20).astype(np.int64)
        bad = rng.integers(1, 200, 20).astype(np.int64)
        ratios = (good + bad) / (good.sum() + bad.sum())
        a = rule_cut_search(good, bad, ratios, 1e-8, 0.0, 0, 0.05, 'bad', 'vec')
        b = rule_cut_search(good, bad, ratios, 1e-8, 0.0, 0, 0.05, 'bad', 'scipy')
        assert a == b
        compared += 1
    assert compared == 30


def test_rule_cut_search_backend_default_and_validation():
    sig = inspect.signature(rule_cut_search)
    assert sig.parameters['fisher_backend'].default == 'vec'
    good = np.array([100, 50, 30, 20, 10], dtype=np.int64)
    bad = np.array([5, 10, 30, 60, 90], dtype=np.int64)
    ratios = (good + bad) / (good.sum() + bad.sum())
    with pytest.raises(ValueError):
        rule_cut_search(good, bad, ratios, 1e-8, 0.0, 0, 0.05, 'bad', 'bogus')
