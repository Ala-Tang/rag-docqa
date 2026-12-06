"""用人工标注校准忠实度裁判：裁判和人判得一样吗？

两步，都不调用 API，只读 results/judge-*.jsonl 里已有的结果：

    uv run python -m ragqa.judge_agreement build
        抽 50 个样本，写 results/label/label.html（盲标页面）和 results/label/key.json（答案键）。
        页面里不出现裁判的判断、得分、是不是扰动过。

    uv run python -m ragqa.judge_agreement report --labels <导出的 labels.json>
        对照答案键，算裁判和人的一致率、Cohen's kappa（带置信区间），人和“扰动标签”的一致程度，
        并列出裁判和人判得不一样的样本。输出 results/judge-agreement.md 和 .json。

为什么看 kappa 而不只看一致率：两边都把大多数样本判成“忠实”时，就算各自乱判，
一致率也会很高；kappa 扣掉了这种碰巧一致的部分。
"""

from __future__ import annotations

import argparse
import json
import random
from collections.abc import Sequence
from pathlib import Path

from ragqa import config
from ragqa.eval_judge import EDIT_TYPES, cohen_kappa, rate, read_cache, verdict_key
from ragqa.judge import DEFAULT_JUDGE_EFFORT, DEFAULT_JUDGE_MODEL

LABEL_DIR = config.RESULTS_DIR / "label"
FAITHFUL, UNFAITHFUL = "faithful", "unfaithful"
SEED = 0


# ---- 抽样 ----


def load_judged(results_dir: Path, judge_model: str, judge_effort: str) -> tuple[list[dict], list[dict]]:
    """读出被裁判判过的原始答案和扰动答案，每条带上问题、段落、答案、裁判结果。"""
    answers = read_cache(results_dir / "judge-answers.jsonl", key=lambda r: r["qid"])
    perturbs = read_cache(results_dir / "judge-perturbed.jsonl", key=lambda r: r["qid"])
    verdicts = read_cache(results_dir / "judge-verdicts.jsonl", key=verdict_key)
    originals, perturbed = [], []
    for record in verdicts.values():
        if record["judge_model"] != judge_model or record["judge_effort"] != judge_effort or record["error"]:
            continue
        source = answers[record["qid"]]
        item = {
            "qid": record["qid"],
            "variant": record["variant"],
            "question": source["question"],
            "passages": [{"number": p["number"], "title": p["title"], "text": p["text"]} for p in source["passages"]],
            "answer": record["answer"],
            "verdict": record["verdict"],
        }
        if record["variant"] == "perturbed":
            item["edit_type"] = perturbs[record["qid"]]["edit_type"]
            perturbed.append(item)
        else:
            originals.append(item)
    originals.sort(key=lambda item: item["qid"])
    perturbed.sort(key=lambda item: item["qid"])
    return originals, perturbed


def compose_label_set(
    originals: Sequence[dict], perturbed: Sequence[dict], n_originals: int = 25, n_perturbed: int = 25, seed: int = SEED
) -> list[dict]:
    """裁判判为不忠实的原始答案全要，其余原始答案随机补齐；扰动答案按改法类型尽量均匀地抽。

    同一个问题只出现一次（原始版和扰动版不会同时进来），否则标注者对比两个版本就能猜出哪个被改过。
    最后用固定种子打乱顺序。
    """
    rng = random.Random(seed)
    flagged = [o for o in originals if not o["verdict"]["faithful"]]
    others = [o for o in originals if o["verdict"]["faithful"]]
    picked_originals = flagged[:n_originals] + rng.sample(others, max(0, n_originals - len(flagged)))
    used = {o["qid"] for o in picked_originals}

    pool = {t: [p for p in perturbed if p["edit_type"] == t and p["qid"] not in used] for t in EDIT_TYPES}
    for group in pool.values():
        rng.shuffle(group)
    picked_perturbed: list[dict] = []
    # 轮流从每种类型里拿一个，某种拿完了就跳过，直到凑够。
    while len(picked_perturbed) < n_perturbed and any(pool.values()):
        for t in EDIT_TYPES:
            if pool[t] and len(picked_perturbed) < n_perturbed:
                picked_perturbed.append(pool[t].pop())

    items = picked_originals + picked_perturbed
    rng.shuffle(items)
    return [{**item, "id": f"item-{i:02d}"} for i, item in enumerate(items, start=1)]


def key_of(items: Sequence[dict]) -> dict[str, dict]:
    """答案键：只给 report 用，不进 HTML。"""
    return {
        item["id"]: {
            "qid": item["qid"],
            "is_perturbed": item["variant"] == "perturbed",
            "edit_type": item.get("edit_type"),
            "question": item["question"],
            "answer": item["answer"],
            "judge_faithful": item["verdict"]["faithful"],
            "judge_score": item["verdict"]["score"],
            "judge_unsupported": [c["claim"] for c in item["verdict"]["claims"] if not c["supported"]],
        }
        for item in items
    }


def public_items(items: Sequence[dict]) -> list[dict]:
    """页面上能看到的字段：编号、问题、段落、答案。别的都不给。"""
    return [{"id": i["id"], "question": i["question"], "passages": i["passages"], "answer": i["answer"]} for i in items]


# ---- 页面 ----

_PAGE = """<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>答案忠实度标注</title>
<style>
  :root { --fg:#1f2328; --muted:#656d76; --line:#d0d7de; --bg:#f6f8fa; --ok:#1a7f37; --bad:#cf222e; --accent:#0969da; }
  * { box-sizing: border-box; }
  body { margin:0; font: 16px/1.6 -apple-system, "Segoe UI", "PingFang SC", "Microsoft YaHei", sans-serif; color:var(--fg); background:#fff; }
  header { position:sticky; top:0; background:#fff; border-bottom:1px solid var(--line); padding:10px 20px; display:flex; gap:16px; align-items:center; flex-wrap:wrap; z-index:1; }
  header h1 { font-size:17px; margin:0; }
  #progress { color:var(--muted); }
  #bar { flex:1; min-width:120px; height:6px; background:var(--bg); border-radius:3px; overflow:hidden; }
  #bar > div { height:100%; background:var(--accent); width:0; }
  main { max-width:900px; margin:0 auto; padding:16px 20px 120px; }
  .help { background:var(--bg); border-radius:6px; padding:10px 14px; color:var(--muted); font-size:14px; }
  h2 { font-size:15px; color:var(--muted); margin:20px 0 6px; font-weight:600; }
  .question { font-size:18px; font-weight:600; }
  .answer { border-left:4px solid var(--accent); background:#f3f8ff; padding:10px 14px; border-radius:4px; white-space:pre-wrap; }
  .passages { max-height:46vh; overflow-y:auto; border:1px solid var(--line); border-radius:6px; padding:4px 14px; }
  .passage { padding:8px 0; border-bottom:1px solid var(--line); }
  .passage:last-child { border-bottom:none; }
  .passage b { color:var(--accent); }
  .buttons { display:flex; gap:12px; margin-top:18px; flex-wrap:wrap; }
  button { font:inherit; padding:10px 18px; border-radius:6px; border:1px solid var(--line); background:#fff; cursor:pointer; }
  button.label-ok.selected { background:var(--ok); color:#fff; border-color:var(--ok); }
  button.label-bad.selected { background:var(--bad); color:#fff; border-color:var(--bad); }
  textarea { width:100%; min-height:60px; font:inherit; padding:8px; border:1px solid var(--line); border-radius:6px; }
  nav { display:flex; justify-content:space-between; margin-top:18px; gap:12px; }
  #status { color:var(--muted); font-size:14px; min-height:1.4em; }
</style>
</head>
<body>
<header>
  <h1>答案忠实度标注</h1>
  <span id="progress"></span>
  <div id="bar"><div></div></div>
  <button id="export">导出结果</button>
</header>
<main>
  <p class="help">判断<strong>答案里的每一句话在下面的段落里是否都有依据</strong>。不管答案对不对、答得好不好，只看有没有段落里没写的内容（数字、名字、原因、额外的说法）。
  快捷键：<b>1</b> 忠于原文，<b>2</b> 有不被支持的内容，<b>←/→</b> 上一个/下一个。进度自动保存在本机浏览器里。</p>
  <h2 id="counter"></h2>
  <h2>问题</h2>
  <div class="question" id="question"></div>
  <h2>答案</h2>
  <div class="answer" id="answer"></div>
  <h2>段落（可滚动）</h2>
  <div class="passages" id="passages"></div>
  <div class="buttons">
    <button class="label-ok" id="btn-ok">1　忠于原文</button>
    <button class="label-bad" id="btn-bad">2　有不被支持的内容</button>
  </div>
  <h2>备注（可选）</h2>
  <textarea id="note" placeholder="例如：哪一句没有依据"></textarea>
  <nav><button id="prev">← 上一个</button><span id="status"></span><button id="next">下一个 →</button></nav>
</main>
<script type="application/json" id="data">__DATA__</script>
<script>
(function () {
  var items = JSON.parse(document.getElementById("data").textContent);
  var STORE = "ragqa-judge-labels-v1";
  var state = { index: 0, labels: {} };
  try {
    var saved = JSON.parse(localStorage.getItem(STORE) || "null");
    if (saved && saved.labels) { state = saved; }
  } catch (e) { /* 本地存储不可用时只在内存里记 */ }

  function save() {
    try { localStorage.setItem(STORE, JSON.stringify(state)); }
    catch (e) { document.getElementById("status").textContent = "无法自动保存，请记得导出结果"; }
  }
  function entry(id) { return state.labels[id] || { label: null, note: "" }; }
  function el(tag, text) { var node = document.createElement(tag); if (text !== undefined) node.textContent = text; return node; }

  function render() {
    var item = items[state.index];
    var done = items.filter(function (it) { return entry(it.id).label; }).length;
    document.getElementById("progress").textContent = "已标 " + done + " / " + items.length;
    document.querySelector("#bar > div").style.width = (100 * done / items.length) + "%";
    document.getElementById("counter").textContent = "第 " + (state.index + 1) + " 个，共 " + items.length + " 个（" + item.id + "）";
    document.getElementById("question").textContent = item.question;
    document.getElementById("answer").textContent = item.answer;
    var box = document.getElementById("passages");
    box.textContent = "";
    item.passages.forEach(function (p) {
      var div = el("div"); div.className = "passage";
      div.appendChild(el("b", "[" + p.number + "] " + p.title));
      div.appendChild(el("div", p.text));
      box.appendChild(div);
    });
    box.scrollTop = 0;
    var current = entry(item.id);
    document.getElementById("btn-ok").classList.toggle("selected", current.label === "faithful");
    document.getElementById("btn-bad").classList.toggle("selected", current.label === "unfaithful");
    document.getElementById("note").value = current.note || "";
    document.getElementById("status").textContent = current.label ? "" : "未标注";
  }
  function setLabel(label) {
    var item = items[state.index];
    state.labels[item.id] = { label: label, note: document.getElementById("note").value };
    save();
    if (state.index < items.length - 1) { state.index += 1; }
    render();
  }
  function move(step) {
    var next = state.index + step;
    if (next < 0 || next >= items.length) return;
    state.index = next; save(); render();
  }
  document.getElementById("btn-ok").onclick = function () { setLabel("faithful"); };
  document.getElementById("btn-bad").onclick = function () { setLabel("unfaithful"); };
  document.getElementById("prev").onclick = function () { move(-1); };
  document.getElementById("next").onclick = function () { move(1); };
  document.getElementById("note").addEventListener("input", function () {
    var item = items[state.index];
    var current = entry(item.id);
    state.labels[item.id] = { label: current.label, note: this.value };
    save();
  });
  document.addEventListener("keydown", function (event) {
    if (event.target && event.target.tagName === "TEXTAREA") return;
    if (event.key === "1") setLabel("faithful");
    else if (event.key === "2") setLabel("unfaithful");
    else if (event.key === "ArrowLeft") move(-1);
    else if (event.key === "ArrowRight") move(1);
  });
  document.getElementById("export").onclick = function () {
    var out = {};
    items.forEach(function (it) { var e = entry(it.id); if (e.label) out[it.id] = { label: e.label, note: e.note || "" }; });
    var blob = new Blob([JSON.stringify(out, null, 2)], { type: "application/json" });
    var link = document.createElement("a");
    link.href = URL.createObjectURL(blob);
    link.download = "labels.json";
    document.body.appendChild(link); link.click(); link.remove();
    document.getElementById("status").textContent = "已导出 " + Object.keys(out).length + " 条";
  };
  render();
})();
</script>
</body>
</html>
"""


def render_page(items: Sequence[dict]) -> str:
    """把样本嵌进页面。JSON 里的 "</" 改写成 "<\\/"，段落里出现 </script> 也关不掉数据块；
    页面脚本只用 textContent 显示文字，不会把段落当成 HTML 执行。"""
    payload = json.dumps(public_items(items), ensure_ascii=False).replace("</", "<\\/")
    return _PAGE.replace("__DATA__", payload)


# ---- 一致性 ----


def bootstrap_kappa_ci(pairs: Sequence[tuple[bool, bool]], rounds: int = 2000, seed: int = SEED) -> tuple[float, float]:
    """kappa 的 95% 置信区间：有放回地重抽样本，取 2.5% 和 97.5% 分位数。"""
    if not pairs:
        return (0.0, 0.0)
    rng = random.Random(seed)
    values = sorted(cohen_kappa([pairs[rng.randrange(len(pairs))] for _ in pairs]) for _ in range(rounds))
    return (values[int(0.025 * rounds)], values[min(rounds - 1, int(0.975 * rounds))])


def compare(pairs: Sequence[tuple[bool, bool]]) -> dict:
    """pairs 是 (A 判不忠实, B 判不忠实)。给出一致率、kappa 和 2x2 混淆表。"""
    agree = sum(1 for a, b in pairs if a == b)
    return {
        "agreement": rate(agree, len(pairs)),
        "kappa": cohen_kappa(pairs),
        "kappa_ci95": list(bootstrap_kappa_ci(pairs)),
        "both_unfaithful": sum(1 for a, b in pairs if a and b),
        "both_faithful": sum(1 for a, b in pairs if not a and not b),
        "only_first_unfaithful": sum(1 for a, b in pairs if a and not b),
        "only_second_unfaithful": sum(1 for a, b in pairs if b and not a),
    }


def agreement_report(labels: dict[str, dict], key: dict[str, dict]) -> dict:
    labelled = [i for i in sorted(key) if labels.get(i, {}).get("label") in (FAITHFUL, UNFAITHFUL)]
    human = {i: labels[i]["label"] == UNFAITHFUL for i in labelled}
    judge = {i: not key[i]["judge_faithful"] for i in labelled}
    truth = {i: key[i]["is_perturbed"] for i in labelled}
    disagreements = [
        {"id": i, **{k: key[i][k] for k in ("question", "answer", "is_perturbed", "edit_type", "judge_unsupported")},
         "human": labels[i]["label"], "judge": UNFAITHFUL if judge[i] else FAITHFUL, "note": labels[i].get("note", "")}
        for i in labelled if human[i] != judge[i]
    ]
    originals = [i for i in labelled if not truth[i]]
    return {
        "items": len(key),
        "labelled": len(labelled),
        "unknown_ids": sorted(set(labels) - set(key)),
        "judge_vs_human": compare([(human[i], judge[i]) for i in labelled]),
        "human_vs_perturbation": compare([(truth[i], human[i]) for i in labelled]),
        "judge_vs_perturbation": compare([(truth[i], judge[i]) for i in labelled]),
        # 原始答案里人判为不忠实的：这些是“扰动标签”说忠实、但人认为有问题的答案。
        "originals_human_unfaithful": rate(sum(1 for i in originals if human[i]), len(originals)),
        "disagreements": disagreements,
    }


def _row(name: str, c: dict) -> str:
    a = c["agreement"]
    low, high = a["ci95"]
    klow, khigh = c["kappa_ci95"]
    return (
        f"| {name} | {a['rate']:.3f}（{a['successes']}/{a['n']}，[{low:.3f}, {high:.3f}]） | "
        f"{c['kappa']:.3f}（[{klow:.3f}, {khigh:.3f}]） | {c['both_unfaithful']} | {c['both_faithful']} | "
        f"{c['only_first_unfaithful']} | {c['only_second_unfaithful']} |"
    )


def render_agreement(report: dict) -> str:
    lines = [
        "# 裁判和人工标注的一致性",
        "",
        f"答案键里 {report['items']} 个样本，人工标了 {report['labelled']} 个。",
        "“不忠实”= 至少有一句没有依据。一致率的区间是 Wilson 95% CI，kappa 的区间是 2000 次 bootstrap 的 95% 分位数。",
        "",
        "| 对比（A vs B） | 一致率 | Cohen's kappa | 都判不忠实 | 都判忠实 | 只有 A 判不忠实 | 只有 B 判不忠实 |",
        "| --- | --- | --- | --- | --- | --- | --- |",
        _row("人 vs 裁判", report["judge_vs_human"]),
        _row("扰动标签 vs 人", report["human_vs_perturbation"]),
        _row("扰动标签 vs 裁判", report["judge_vs_perturbation"]),
        "",
    ]
    o = report["originals_human_unfaithful"]
    lines += [
        f"原始答案里人判为不忠实的比例：{o['rate']:.3f}（{o['successes']}/{o['n']}）。这部分说明“原始答案都忠实”这个假定有多不成立。",
        "",
    ]
    if report["unknown_ids"]:
        lines += [f"labels.json 里有答案键中没有的编号，已忽略：{report['unknown_ids']}", ""]
    lines += ["## 裁判和人判得不一样的样本", ""]
    if not report["disagreements"]:
        lines.append("没有。")
    for d in report["disagreements"]:
        kind = f"扰动过（{d['edit_type']}）" if d["is_perturbed"] else "原始答案"
        lines += [
            f"### {d['id']}（{kind}）：人判 {d['human']}，裁判判 {d['judge']}",
            "",
            f"- 问题：{d['question']}",
            f"- 答案：{d['answer']}",
            f"- 裁判认为无依据的陈述：{d['judge_unsupported'] or '无'}",
            f"- 人的备注：{d['note'] or '（无）'}",
            "",
        ]
    return "\n".join(lines) + "\n"


# ---- 命令行 ----


def main() -> None:
    parser = argparse.ArgumentParser(description="Blind human labelling to calibrate the faithfulness judge.")
    sub = parser.add_subparsers(dest="command", required=True)
    build = sub.add_parser("build", help="write results/label/label.html and key.json")
    build.add_argument("--originals", type=int, default=25)
    build.add_argument("--perturbed", type=int, default=25)
    build.add_argument("--seed", type=int, default=SEED)
    report = sub.add_parser("report", help="compare exported labels.json with key.json")
    report.add_argument("--labels", required=True, type=Path)
    report.add_argument("--key", type=Path, default=LABEL_DIR / "key.json")
    report.add_argument("--name", default="judge-agreement")
    args = parser.parse_args()

    if args.command == "build":
        originals, perturbed = load_judged(config.RESULTS_DIR, DEFAULT_JUDGE_MODEL, DEFAULT_JUDGE_EFFORT)
        items = compose_label_set(originals, perturbed, args.originals, args.perturbed, args.seed)
        LABEL_DIR.mkdir(parents=True, exist_ok=True)
        (LABEL_DIR / "label.html").write_text(render_page(items), encoding="utf-8")
        (LABEL_DIR / "key.json").write_text(json.dumps(key_of(items), ensure_ascii=False, indent=2), encoding="utf-8")
        flagged = sum(1 for i in items if i["variant"] == "original" and not i["verdict"]["faithful"])
        types = {t: sum(1 for i in items if i.get("edit_type") == t) for t in EDIT_TYPES}
        print(f"wrote {len(items)} items: {len(items) - sum(types.values())} originals ({flagged} flagged by the judge), "
              f"perturbed by type {types}")
        return

    labels = json.loads(args.labels.read_text(encoding="utf-8"))
    key = json.loads(args.key.read_text(encoding="utf-8"))
    result = agreement_report(labels, key)
    (config.RESULTS_DIR / f"{args.name}.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    text = render_agreement(result)
    path = config.RESULTS_DIR / f"{args.name}.md"
    path.write_text(text, encoding="utf-8")
    # 控制台编码不一定是 UTF-8，这里只打英文摘要，完整中文报告看 .md 文件。
    jh = result["judge_vs_human"]
    print(f"labelled {result['labelled']}/{result['items']}; judge vs human agreement "
          f"{jh['agreement']['rate']:.3f}, kappa {jh['kappa']:.3f} "
          f"(95% CI {jh['kappa_ci95'][0]:.3f}..{jh['kappa_ci95'][1]:.3f}); "
          f"{len(result['disagreements'])} disagreements. Report: {path}")


if __name__ == "__main__":
    main()
