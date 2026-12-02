import importlib.util
from pathlib import Path

spec = importlib.util.spec_from_file_location("m84", Path(__file__).resolve().parents[1] / "scripts" / "84_answer_mask_necessity.py")
m84 = importlib.util.module_from_spec(spec); spec.loader.exec_module(m84)


def test_merge_handles_none_and_lists():
    a = {"close_within_256": 0.5, "close_latency": [3, None], "g_rel_mean_at_0": -10.0, "g_rel_mean_at_128": None}
    b = {"close_within_256": 1.0, "close_latency": [7, 9], "g_rel_mean_at_0": None, "g_rel_mean_at_128": None}
    c = {"close_within_256": 0.0, "close_latency": [None, None], "g_rel_mean_at_0": -20.0, "g_rel_mean_at_128": -5.0}
    out = m84.merge_chunks([a, b, c])
    assert out["close_within_256"] == 0.5
    assert out["close_latency"] == [3, None, 7, 9, None, None]
    assert out["g_rel_mean_at_0"] == -15.0
    assert out["g_rel_mean_at_128"] == -5.0
    assert m84.merge_chunks([a]) is a
    assert m84.merge_chunks([b, b])["g_rel_mean_at_0"] is None


if __name__ == "__main__":
    test_merge_handles_none_and_lists(); print("ok")
