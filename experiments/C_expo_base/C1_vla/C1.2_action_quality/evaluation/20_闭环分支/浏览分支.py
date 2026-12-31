"""读取本目录的 plan.json、逐对.csv，校验全部配对后生成可离线浏览的中文页面。"""

import csv
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
COLUMNS = "j t rep gpu log_ok sft_ok log_end sft_end log_in sft_in".split()
PHASES = ("接近", "近物", "搬运", "关屉")


def load_blocks(folder):
    plan = json.loads((folder / "plan.json").read_text(encoding="utf-8"))
    blocks = {}
    expected = set()
    for row in plan:
        key = row["j"], row["t"]
        if key in blocks or row["phase"] not in PHASES:
            raise ValueError(f"清单存在重复起点或未知阶段 {key}")
        blocks[key] = {k: row[k] for k in
                       ("j", "t", "init", "phase", "anchor", "skip", "low", "b130", "b264")}
        blocks[key]["pairs"] = []
        expected.update((*key, rep) for rep in range(18 if row["anchor"] else 3))
    if not blocks:
        raise ValueError("清单为空")

    with (folder / "逐对.csv").open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.reader(stream)
        if next(reader, None) != COLUMNS:
            raise ValueError("逐对.csv 的表头应为 " + ",".join(COLUMNS))
        for fields in reader:
            line = reader.line_num
            if len(fields) != len(COLUMNS):
                raise ValueError(f"第 {line} 行的列数异常")
            try:
                j, t, rep, gpu, a, b, end_a, end_b = map(int, fields[:8])
                in_a, in_b = (int(s) if s.strip() else None for s in fields[8:])
            except ValueError as exc:
                raise ValueError(f"第 {line} 行包含无效整数") from exc
            key = j, t, rep
            if key not in expected:
                raise ValueError(f"第 {line} 行配对重复或超出清单 {key}")
            expected.remove(key)
            for ok, end, first in ((a, end_a, in_a), (b, end_b, in_b)):
                if (ok not in (0, 1) or not t < end <= 200 or (not ok and end != 200)
                        or (first is not None and not t <= first <= end)):
                    raise ValueError(f"第 {line} 行成功标记或步数异常 {key}")
            blocks[j, t]["pairs"].append([rep, gpu, a, b, end_a, end_b, in_a, in_b])

    if expected:
        raise ValueError(f"尚缺 {len(expected)} 对，首个缺失项为 {min(expected)}")
    for block in blocks.values():
        block["pairs"].sort()
    return [blocks[key] for key in sorted(blocks)]


PAGE = r"""<!doctype html>
<html lang="zh-CN">
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>任务 5 同状态闭环分支浏览</title>
<style>
:root {
  color-scheme:light dark;
  --paper:#f6f7f9; --surface:#fff; --ink:#192938; --soft:#526374; --line:#dbe1e8;
  --highlight:#edf3f8; --active:#163951; --letter:#fff;
  --a:#116c86; --b:#904428; --win:#678579; --lose:#b9c1ce;
}
@media (prefers-color-scheme:dark) {
  :root {
    --paper:#11171d; --surface:#192229; --ink:#e6edf4; --soft:#afbfce; --line:#354552;
    --highlight:#253645; --active:#c4deec; --letter:#102331;
    --a:#6fcade; --b:#ffab83; --win:#94ac95; --lose:#616e7c;
  }
}
* {box-sizing:border-box}
body {margin:0; background:var(--paper); color:var(--ink); font:15px/1.6 system-ui,"PingFang SC",sans-serif; font-variant-numeric:tabular-nums}
main {max-width:1100px; margin:auto; padding:32px 24px 48px}
h1,h2,p {margin:0}
h1 {font-size:clamp(23px,3vw,32px); font-weight:650; letter-spacing:.02em}
h2 {font-size:18px; font-weight:600; margin:18px 0 3px}
p,small {color:var(--soft); font-size:14px}
button,select {font:inherit; color:inherit; background:var(--surface); cursor:pointer; border:1px solid var(--line); border-radius:7px; padding:7px 12px}
button:hover,select:hover {background:var(--highlight)}
button[aria-pressed="true"] {background:var(--active); border-color:var(--active); color:var(--letter)}
nav,.filters,.tally,.rates,.meta {display:flex; align-items:center; flex-wrap:wrap; gap:10px 16px}
nav {margin:22px 0 10px; gap:6px}
.filters {margin:17px 0 11px; color:var(--soft); font-size:14px}
select {margin-left:7px; color:var(--ink); padding-block:5px}
.panel {background:var(--surface); border:1px solid var(--line); border-radius:12px; overflow:hidden}
#summary {padding:18px 22px}
#volume {color:var(--soft); font-size:14px}
.rates {gap:4px 26px; margin-top:6px}
.rates b {font-size:22px; font-weight:600}
.a {color:var(--a)}
.b {color:var(--b)}
.band {display:flex; height:12px; margin:14px 0 9px; overflow:hidden; border-radius:3px}
.tally {gap:4px 24px; font-size:14px}
.tally i {display:inline-block; width:10px; height:10px; border-radius:2px; margin-right:6px}
.tally b {margin-left:6px}
#listing {margin-top:12px; overflow-x:auto}
table {width:100%; border-collapse:collapse; white-space:nowrap; font-size:14px}
td,th {padding:11px 12px; text-align:center; border-bottom:1px solid var(--line)}
th {font-weight:500; background:var(--highlight)}
td:first-child,th:first-child {text-align:left; padding-left:18px}
tbody:last-child tr:last-child td {border-bottom:0}
.block {cursor:pointer}
.block:hover,.open {background:var(--highlight)}
.block button {padding:0; color:var(--a); border:0; background:none; text-align:left}
.block button::before {content:"▸"; margin-right:7px}
.block button[aria-expanded=true]::before {content:"▾"}
.anchor {display:inline-block; color:var(--soft); margin-left:8px; font-size:12px}
.compact {display:none}
.detail>td {padding:14px 20px 20px; background:var(--highlight)}
.meta {font-size:13px; color:var(--soft); margin-bottom:10px}
.detail table {background:var(--surface); font-size:13px}
.detail td td,.detail th {padding:6px 10px}
.detail th {background:var(--surface); color:var(--soft)}
footer {margin-top:15px}
footer p+p {margin-top:4px}
@media(max-width:650px){
  main {padding:18px 12px 30px}
  nav {display:grid; grid-template-columns:1fr 1fr}
  nav button {font-size:14px; padding:9px 2px}
  #summary {padding:14px}
  .tally {display:grid; grid-template-columns:1fr 1fr; gap:6px}
  .rates {display:grid; grid-template-columns:1fr 1fr; gap:8px; font-size:14px}
  .rates span:last-child {grid-column:1 / -1}
  .rates span:not(:last-child) b {display:block}
  .rates b {font-size:19px}
  .filters {gap:8px; justify-content:space-between}
  .filters label {display:grid; gap:2px}
  select {margin:0; padding:7px; font-size:16px}
  td,th {padding:9px}
}
@media(max-width:820px){
  #listing>table,#blocks {display:block}
  #listing>table>thead,.block>td:nth-child(2),.block>td:nth-child(3),.block>td:last-child {display:none}
  .block {display:grid; grid-template-columns:repeat(4,1fr); border-bottom:1px solid var(--line); padding:6px}
  .block>td {border:0; padding:3px 1px; font-size:15px}
  .block>td:first-child {grid-column:1 / -1; padding-left:6px; font-size:14px}
  .compact {display:block; color:var(--soft); font-size:12px}
  .block button {min-height:30px}
  .detail,.detail>td {display:block}
  .detail>td {padding:8px}
  .meta {white-space:normal; gap:5px 12px}
  .pairs {overflow-x:auto}
  .detail small {display:block; white-space:normal; margin-top:8px}
}
</style>
<main>
<header>
  <h1>任务 5 同状态闭环分支</h1>
  <p>从同一仿真状态分叉，一路执行原轨迹的五步动作，另一路执行 SFT 采样的五步动作。之后两路都由固定的 SFT 策略接管，共用后续采样噪声。</p>
</header>
<nav aria-label="样本范围">
  <button data-mode="main" aria-pressed="true">主样本 · 每块 3 次</button>
  <button data-mode="six" aria-pressed="false">原六块 · 前 3 次</button>
  <button data-mode="extra" aria-pressed="false">原六块 · 独立 15 次</button>
  <button data-mode="all" aria-pressed="false">原六块 · 全部 18 次</button>
</nav>
<p id="scope"></p>
<div class="filters">
  <label>阶段<select id="phase"></select></label>
  <label>初态<select id="init"></select></label>
  <label>训练局<select id="j"></select></label>
</div>
<section class="panel" id="summary" aria-live="polite" aria-label="筛选结果"></section>
<h2>逐块配对</h2>
<p>点击动作步区间查看每次配对。B130 统计前 130 次更新的十步监督窗覆盖了多少个块内动作位置，重复抽中会重复计数。</p>
<div id="listing" class="panel">
<table aria-label="各动作块配对结果">
  <thead><tr><th>训练局 · 动作步</th><th>初态</th><th>阶段</th><th class="a">仅原动作成功</th><th class="b">仅替代成功</th><th>同成</th><th>同败</th><th>B130 位置</th></tr></thead>
  <tbody id="blocks"></tbody>
</table>
</div>
<footer>
  <p>近物阶段取全部可用五步块。接近、搬运、关屉阶段每局各随机抽一块。原六块按先前的跳过复演结果和监督次数选出。</p>
  <p>这里按配对次数汇总，近物阶段和动作块较多的局权重更高。同局、同初态和同一块的多次配对可能相关。闭环结果只能检验这次动作替换的效果，无法单独解释训练掉点。</p>
</footer>
<noscript>请在浏览器中允许本地脚本运行，以查看配对结果。</noscript>
</main>
<script>
"use strict";
const blocks = __BLOCKS__;
const el = id => document.getElementById(id);
const tabs = [...document.querySelectorAll("nav button")];
const fields = ["phase", "init", "j"];
const phases = ["接近","近物","搬运","关屉"];
const names = ["仅原动作成功","仅替代成功","同成","同败"];
const fills = ["a","b","win","lose"];
const help = {
  main: "所有动作块统一只取前 3 次。原六块的额外 15 次只用于复核。",
  six: "仅看原六块在主样本里的前 3 次，每次都包含在全部 18 次中。",
  extra: "只看原六块新增的 15 次配对。使用独立随机种子，起点仍是原来的六个状态。",
  all: "每块的 18 次已含前 3 次和新增 15 次。各视图有重叠，请勿相加。"
};
let mode = "main", selection = [], expanded = null;

function tally(pairs) {
  const c = [0,0,0,0];
  for (const [,,a,b] of pairs) c[a ? (b ? 2 : 0) : (b ? 1 : 3)]++;
  return c;
}

function summarize() {
  const pairs = selection.flatMap(d => d.pairs);
  const n = pairs.length, c = tally(pairs);
  const count = key => new Set(selection.map(d => d[key])).size;
  const pct = x => (100*x/n).toFixed(1) + "%";
  const diff = c[1] - c[0];
  const rate = (name,x) => `<span>${name} <b>${pct(x)}</b> <small>${x}/${n}</small></span>`;
  el("summary").innerHTML = `
    <div id="volume">${count("init")} 个初态 · ${count("j")} 局 · ${selection.length} 个动作块 · ${n} 对</div>
    <div class="rates">${rate("原动作成功率",c[0]+c[2])}${rate("替代成功率",c[1]+c[2])}
      <span>替代 − 原动作 <b>${diff>0?"+":""}${(100*diff/n).toFixed(1)}</b> 个百分点</span></div>
    <div class="band" aria-hidden="true">${c.map((x,i)=>`<i style="width:${100*x/n}%;background:var(--${fills[i]})"></i>`).join("")}</div>
    <div class="tally">${c.map((x,i)=>`<span><i style="background:var(--${fills[i]})"></i>${names[i]}<b>${x}</b></span>`).join("")}</div>`;
}

function detail(d) {
  const skip = d.skip === null ? "未做跳过复演" : (d.skip ? "跳过后仍完成" : "跳过后未完成");
  const finish = (ok,n) => ok ? n+" 步完成" : "200 步超时";
  const inside = x => x === null ? "—" : x === d.t ? x+"（已在屉内）" : x;
  const rows = d.pairs.map(p => {
    const [rep,gpu,a,b,endA,endB,inA,inB] = p;
    const i = tally([p]).indexOf(1);
    return `<tr><td>${rep+1} · ${rep<3?"主样本":"复核"}</td><td>${gpu}</td>
      <td class="${fills[i]}">${names[i]}</td><td>${finish(a,endA)}</td><td>${finish(b,endB)}</td>
      <td>${inside(inA)}</td><td>${inside(inB)}</td></tr>`;
  }).join("");
  return `<td colspan="8"><div class="meta"><span>已执行 ${d.t} 步</span>
    <span>五步末端路程${d.low?"小于":"至少"} 5 毫米</span><span>${skip}</span>
    <span>B130 / B264 覆盖位置数　${d.b130} / ${d.b264}</span></div>
    <div class="pairs"><table aria-label="每次配对详情"><thead><tr><th>配对序号</th><th>显卡</th><th>结果</th>
    <th>原动作结束</th><th>替代结束</th><th>原动作入屉</th><th>替代入屉</th></tr></thead>
    <tbody>${rows}</tbody></table></div>
    <small>步数从原局起点累计。入屉取分支起点起首次观测到物体在屉内的步数，横线表示未观测到。</small></td>`;
}

function toggle(button) {
  const old = el("blocks").querySelector(".open");
  if (old) {
    old.classList.remove("open");
    old.querySelector("button").setAttribute("aria-expanded","false");
    old.nextElementSibling.remove();
  }
  const i = Number(button.dataset.index);
  if (expanded === i) { expanded = null; return; }
  expanded = i;
  const row = button.closest("tr");
  row.classList.add("open");
  button.setAttribute("aria-expanded","true");
  const child = document.createElement("tr");
  child.className = "detail";
  child.innerHTML = detail(selection[i]);
  row.after(child);
}

function render() {
  el("scope").textContent = help[mode];
  let pool = blocks.filter(d => mode === "main" || d.anchor);
  for (const key of fields) {
    const node = el(key), old = node.value;
    const options = [...new Set(pool.map(d => d[key]))];
    options.sort(key === "phase" ? (a,b) => phases.indexOf(a)-phases.indexOf(b) : (a,b) => a-b);
    node.replaceChildren(new Option("全部",""),...options.map(x=>new Option(String(x),String(x))));
    if (options.some(x => String(x) === old)) {
      node.value = old;
      pool = pool.filter(d => String(d[key]) === old);
    }
  }
  selection = pool.map(d => ({...d, pairs:d.pairs.filter(([rep]) =>
    mode === "all" || (mode === "extra" ? rep>=3 : rep<3))}));
  expanded = null;
  summarize();
  el("blocks").innerHTML = selection.map((d,i) => {
    const [a,b,both,neither] = tally(d.pairs);
    return `<tr class="block"><td><button data-index="${i}" aria-expanded="false">第 ${d.j} 局 · ${d.t+1}–${d.t+5} 步</button>${d.anchor?'<span class="anchor">原六块</span>':""}
      <span class="compact">初态 ${d.init}　${d.phase}　B130 覆盖 ${d.b130} 个位置</span></td>
      <td>${d.init}</td><td>${d.phase}</td><td class="a"><span class="compact">仅原成功</span>${a}</td>
      <td class="b"><span class="compact">仅替代成功</span>${b}</td>
      <td><span class="compact">同成</span>${both}</td><td><span class="compact">同败</span>${neither}</td><td>${d.b130}</td></tr>`;
  }).join("");
}

el("blocks").addEventListener("click", event => {
  const row = event.target.closest("tr.block");
  if (row) toggle(row.querySelector("button"));
});
tabs.forEach(button => button.addEventListener("click", () => {
  mode = button.dataset.mode;
  tabs.forEach(tab => tab.setAttribute("aria-pressed", String(tab === button)));
  render();
}));
fields.forEach(id => el(id).addEventListener("change",render));
render();
</script>
</html>"""


def generate(folder):
    blocks = load_blocks(folder)
    data = json.dumps(blocks, ensure_ascii=False, separators=(",", ":")).replace("<", r"\u003c")
    output = folder / "任务5同状态闭环分支浏览.html"
    output.write_text(PAGE.replace("__BLOCKS__", data), encoding="utf-8")
    return output


if __name__ == "__main__":
    print(generate(HERE))
