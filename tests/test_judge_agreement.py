"""人工校准裁判的单元测试：抽样、页面不泄露答案键、一致性指标。不访问网络。"""

from __future__ import annotations

import json
import re

import pytest

from ragqa.judge import ClaimLabel, FaithfulnessVerdict
from ragqa.judge_agreement import (
    agreement_report,
    bootstrap_kappa_ci,
    compare,
    compose_label_set,
    key_of,
    load_judged,
    render_agreement,
    render_page,
)


def verdict(faithful: bool) -> dict:
    claims = (ClaimLabel("ok", True, (1,), "r"),) + (() if faithful else (ClaimLabel("SECRET-CLAIM", False, (), "r"),))
    return FaithfulnessVerdict(claims=claims, judge="j").to_dict()


def item(qid: str, variant: str, faithful: bool, edit_type: str | None = None) -> dict:
    out = {
        "qid": qid, "variant": variant, "question": f"question {qid}?", "answer": f"answer {qid} [1].",
        "passages": [{"number": 1, "title": "T", "text": f"passage for {qid}"}], "verdict": verdict(faithful),
    }
    if edit_type:
        out["edit_type"] = edit_type
    return out


@pytest.fixture
def pools() -> tuple[list[dict], list[dict]]:
    originals = [item(f"o{i:03d}", "original", faithful=i >= 4) for i in range(60)]  # 前 4 个被裁判判为不忠实
    types = ["number_or_date", "name_or_entity", "added_claim"]
    perturbed = [item(f"o{i:03d}", "perturbed", False, types[i % 3]) for i in range(60)]
    return originals, perturbed


def test_label_set_composition(pools):
    originals, perturbed = pools
    items = compose_label_set(originals, perturbed, 25, 25, seed=0)
    assert len(items) == 50
    picked_originals = [i for i in items if i["variant"] == "original"]
    assert len(picked_originals) == 25
    assert sum(1 for i in picked_originals if not i["verdict"]["faithful"]) == 4  # 被判不忠实的全进来
    kinds = [i["edit_type"] for i in items if i["variant"] == "perturbed"]
    assert len(kinds) == 25 and {kinds.count(t) for t in set(kinds)} <= {8, 9}
    # 同一个问题只出现一次
    assert len({i["qid"] for i in items}) == 50
    assert [i["id"] for i in items] == [f"item-{n:02d}" for n in range(1, 51)]
    # 固定种子可复现，打乱过（不是原始在前、扰动在后）
    assert [i["qid"] for i in compose_label_set(originals, perturbed, 25, 25, seed=0)] == [i["qid"] for i in items]
    assert [i["variant"] for i in items] != sorted(i["variant"] for i in items)


def test_page_hides_the_key_and_cannot_be_broken_by_passage_text(pools):
    originals, perturbed = pools
    items = compose_label_set(originals, perturbed, 5, 5, seed=0)
    items[0]["passages"][0]["text"] = "evil </script><script>alert(1)</script>"
    page = render_page(items)
    for hidden in ("SECRET-CLAIM", "verdict", "is_perturbed", "edit_type", "number_or_date", "\"qid\""):
        assert hidden not in page
    assert "</script><script>alert" not in page
    data = re.search(r'<script type="application/json" id="data">(.*?)</script>', page, re.S).group(1)
    assert json.loads(data)[0]["passages"][0]["text"].startswith("evil </script>")
    assert "http" not in page  # 不加载任何外部资源
    assert "localStorage" in page and "labels.json" in page


def test_key_records_ground_truth_and_judge(pools):
    originals, perturbed = pools
    items = compose_label_set(originals, perturbed, 5, 5, seed=0)
    key = key_of(items)
    flagged = [k for k in key.values() if not k["is_perturbed"] and not k["judge_faithful"]]
    assert len(flagged) == 4 and flagged[0]["judge_unsupported"] == ["SECRET-CLAIM"]


def test_load_judged_reads_the_caches(tmp_path):
    def write(name, rows):
        (tmp_path / name).write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    passages = [{"number": 1, "title": "T", "text": "x", "pid": 3}]
    write("judge-answers.jsonl", [{"qid": "a", "question": "q?", "passages": passages, "answer": "orig"}])
    write("judge-perturbed.jsonl", [{"qid": "a", "edit_type": "added_claim"}])
    base = {"qid": "a", "judge_model": "m", "judge_effort": "medium", "error": None}
    write("judge-verdicts.jsonl", [
        {**base, "variant": "original", "answer": "orig", "verdict": verdict(True)},
        {**base, "variant": "perturbed", "answer": "pert", "verdict": verdict(False)},
        {**base, "variant": "original", "judge_effort": "low", "answer": "orig", "verdict": verdict(False)},
    ])
    originals, perturbed = load_judged(tmp_path, "m", "medium")
    assert [o["answer"] for o in originals] == ["orig"] and originals[0]["verdict"]["faithful"]
    assert perturbed[0]["edit_type"] == "added_claim" and "pid" not in perturbed[0]["passages"][0]


def test_compare_counts_and_kappa():
    pairs = [(True, True)] * 10 + [(False, False)] * 30 + [(True, False)] * 5 + [(False, True)] * 5
    c = compare(pairs)
    assert c["agreement"]["successes"] == 40 and c["agreement"]["n"] == 50
    # 观察一致 0.8；双方各 30% 判不忠实，碰巧一致 0.3*0.3+0.7*0.7=0.58；kappa=(0.8-0.58)/0.42
    assert c["kappa"] == pytest.approx(0.22 / 0.42)
    assert (c["both_unfaithful"], c["both_faithful"], c["only_first_unfaithful"], c["only_second_unfaithful"]) == (10, 30, 5, 5)
    low, high = c["kappa_ci95"]
    assert low < c["kappa"] < high


def test_high_agreement_can_still_mean_low_kappa():
    """两边几乎都判“忠实”时，一致率高不代表判得准：这正是要看 kappa 的原因。"""
    pairs = [(False, False)] * 45 + [(True, False)] * 3 + [(False, True)] * 2
    c = compare(pairs)
    assert c["agreement"]["rate"] == pytest.approx(0.9)
    assert c["kappa"] < 0.0


def test_bootstrap_ci_is_reproducible_and_handles_empty():
    pairs = [(True, True), (False, False), (True, False)] * 5
    assert bootstrap_kappa_ci(pairs) == bootstrap_kappa_ci(pairs)
    assert bootstrap_kappa_ci([]) == (0.0, 0.0)


def test_agreement_report_and_rendering():
    key = {
        "item-01": {"qid": "a", "is_perturbed": False, "edit_type": None, "question": "q1", "answer": "a1",
                    "judge_faithful": True, "judge_score": 1.0, "judge_unsupported": []},
        "item-02": {"qid": "b", "is_perturbed": True, "edit_type": "added_claim", "question": "q2", "answer": "a2",
                    "judge_faithful": False, "judge_score": 0.5, "judge_unsupported": ["x"]},
        "item-03": {"qid": "c", "is_perturbed": False, "edit_type": None, "question": "q3", "answer": "a3",
                    "judge_faithful": True, "judge_score": 1.0, "judge_unsupported": []},
        "item-04": {"qid": "d", "is_perturbed": True, "edit_type": "number_or_date", "question": "q4", "answer": "a4",
                    "judge_faithful": False, "judge_score": 0.5, "judge_unsupported": ["y"]},
    }
    labels = {
        "item-01": {"label": "faithful", "note": ""},
        "item-02": {"label": "unfaithful", "note": ""},
        "item-03": {"label": "unfaithful", "note": "多说了一句"},  # 和裁判不一致
        "item-99": {"label": "faithful", "note": ""},  # 答案键里没有
        # item-04 没标
    }
    report = agreement_report(labels, key)
    assert report["labelled"] == 3 and report["unknown_ids"] == ["item-99"]
    assert report["judge_vs_human"]["agreement"]["successes"] == 2
    assert report["human_vs_perturbation"]["agreement"]["successes"] == 2
    assert report["judge_vs_perturbation"]["agreement"]["successes"] == 3
    assert report["originals_human_unfaithful"]["successes"] == 1
    (d,) = report["disagreements"]
    assert d["id"] == "item-03" and d["human"] == "unfaithful" and d["judge"] == "faithful"
    text = render_agreement(report)
    assert "人 vs 裁判" in text and "多说了一句" in text and "item-99" in text
