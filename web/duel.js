// Shared renderers: one thinking step, a hand-off between steps, and the duel report.
const esc = s => String(s ?? "").replace(/[&<>"']/g, c => ({"&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;"}[c]));
const f2 = x => (x === null || x === undefined) ? "–" : Number(x).toFixed(2);
const pct = x => (x === null || x === undefined) ? "–" : Math.round(100 * x) + "%";
const ROUTE_COLOR = {verbal: "var(--verbal)", snap: "var(--snap)", soft: "var(--soft)", text: "var(--start)", start: "var(--start)"};

// The window where operations live (ComputationalPathAtlas, Qwen3-1.7B): blocks 17-19, the turn at 20.
const WINDOW = [17, 18, 19];

function handoffHTML(r) {
  const inp = r.input || {};
  let what = "";
  if (inp.kind === "text") what = `reads <b>“${esc(inp.word)}”</b> as text`;
  else if (inp.kind === "snap") what = `slot after block 8 ← state of <b>${esc(inp.mix[0][0])}</b>`;
  else if (inp.kind === "soft") what = `slot after block 8 ← mixture <span class="mix">${inp.mix.map(([w, p]) => `<span>${esc(w)} ${f2(p)}</span>`).join("")}</span>`;
  return `<div class="handoff"><span class="pill ${esc(r.route)}">${esc(r.route)}</span><span class="why">${esc(r.reason)}</span><div>${what}</div></div>`;
}

function lensHTML(r, nBlocks) {
  if (!r.lens) return "";
  const cols = `repeat(${nBlocks}, minmax(0, 1fr))`;
  const showWin = nBlocks === 28;
  const cells = r.lens.map(([w, p, pf], l) => {
    const a = Math.round(100 * Math.min(1, pf));
    const cls = ["cell", showWin && WINDOW.includes(l) ? "win" : "", l === r.commit ? "commit" : ""].join(" ");
    const bg = `background-color: color-mix(in srgb, var(--accent) ${a}%, transparent)`;
    return `<div class="${cls}" style="${bg}" title="block ${l}: lens says “${esc(w)}” (${f2(p)}); final answer ${f2(pf)}">${l >= r.commit ? esc(w).slice(0, 4) : ""}</div>`;
  }).join("");
  const axis = r.lens.map((_, l) => `<div>${l % 4 === 0 || l === nBlocks - 1 ? l : ""}</div>`).join("");
  return `<div class="lens"><div class="cells" style="grid-template-columns:${cols}">${cells}</div>
    <div class="axis" style="grid-template-columns:${cols}">${axis}</div>
    ${r.step === 1 ? `<div class="cap">Logit lens: shade = probability of the final answer if the model had to speak at that block. Outlined: the commit block (${r.commit}), after which the answer never changes.${showWin ? " Tinted: blocks 17–19, where the atlas found the operations." : ""}</div>` : ""}</div>`;
}

function stepHTML(r, nBlocks) {
  const v = r.right === true ? `<span class="verdict good">right</span>` : r.right === false
    ? `<span class="verdict bad">wrong${r.answers ? " · wanted " + esc(r.answers.join(" / ")) : ""}</span>` : `<span class="verdict none">no answer key</span>`;
  const tops = (r.top || []).map(([w, p]) => `<div class="w">${esc(w)}</div><div class="bar"><i style="width:${100 * p}%"></i></div><div class="num">${f2(p)}</div>`).join("");
  const stats = [`p1 <b>${f2(r.p1)}</b>`];
  if (r.entropy !== undefined) stats.push(`entropy <b>${f2(r.entropy)}</b>`);
  if (r.commit !== undefined) stats.push(`commit block <b>${r.commit}</b>`);
  if (r.passes !== undefined) stats.push(`forward passes so far <b>${r.passes}</b>`);
  return `<div class="card"><div class="head"><b>Step ${r.step}: ${esc(r.op)}</b><span class="cue">${esc(r.cue)}</span>${v}</div>
    <div class="tops">${tops}</div><div class="stats">${stats.join("")}</div>
    ${r.checked ? `<div class="checked">${esc(r.checked)}</div>` : ""}${lensHTML(r, nBlocks)}</div>`;
}

function traceHTML(steps, nBlocks) {
  return steps.map(r => handoffHTML(r) + stepHTML(r, nBlocks)).join("");
}

// ---------------------------------------------------------------- duel report
function heat(x) {
  if (x === null || x === undefined) return `<td class="heat">–</td>`;
  return `<td class="heat" style="background: color-mix(in srgb, var(--accent) ${Math.round(70 * x)}%, transparent)">${f2(x)}</td>`;
}

function useBar(u) {
  if (!u) return "";
  return `<span class="use">${["snap", "soft", "verbal", "text"].filter(k => u[k]).map(k => `<i style="width:${100 * u[k]}%;background:${ROUTE_COLOR[k]}" title="${k} ${pct(u[k])}"></i>`).join("")}</span>`;
}

function splitTable(S) {
  const ways = Object.keys(S);
  const ks = Object.keys(S[ways[0]].by_k);
  const rows = ways.map(w => {
    const s = S[w];
    return `<tr><td>${esc(w)}</td>${heat(s.final)}<td class="n">${f2(s.passes)}</td>${ks.map(k => heat(s.by_k[k])).join("")}
      <td>${useBar(s.route_use)}</td><td class="n">${s.checks ? `${s.checks_kept}/${s.checks}` : ""}</td></tr>`;
  }).join("");
  return `<div class="scroll"><table><tr><th>way</th><th>right at the end</th><th>passes / task</th>${ks.map(k => `<th>k=${k}</th>`).join("")}
    <th>hand-offs used</th><th>checks kept</th></tr>${rows}</table></div>`;
}

function renderDuel(R) {
  const out = [];
  out.push(`<p class="note">${R.n_blocks} blocks, slot written after block ${R.read_block}. ${R.minutes} min. Lexicon lookups (one pass per new word the latent routes write from, shared by all ways): ${R.lexicon_passes ?? "–"}.</p>`);
  out.push(`<div class="legend"><span><i style="background:var(--snap)"></i>snap</span><span><i style="background:var(--soft)"></i>soft</span><span><i style="background:var(--verbal)"></i>verbal</span><span><i style="background:var(--start)"></i>text in one context</span></div>`);
  const C = R.calibration;
  if (C) {
    out.push(`<h2>Thresholds, chosen on fit sequences only</h2><p class="note">adaptive: snap when p1 ≥ ${C.adaptive.hi}, soft when p1 ≥ ${C.adaptive.lo}, otherwise verbal (fit ${f2(C.adaptive.final)}, ${f2(C.adaptive.passes)} passes). adaptive + check: hi ${C.check.hi}, lo ${C.check.lo}, floor ${C.check.floor} (fit ${f2(C.check.final)}, ${f2(C.check.passes)} passes).${C.aware ? ` aware (verbal when the operation changes, else snap when p1 ≥ hi, else soft): hi ${C.aware.hi}; aware + check: hi ${C.aware_check.hi}, floor ${C.aware_check.floor}.` : ""}</p>`);
  }
  for (const [split, S] of Object.entries(R.splits || {})) {
    out.push(`<h2>${esc(split)}</h2>${splitTable(S)}`);
  }
  if (R.compositions && Object.keys(R.compositions).length) {
    const names = Object.keys(R.compositions);
    const ways = Object.keys(R.compositions[names[0]]);
    const rows = ways.map(w => {
      const vals = names.map(n => R.compositions[n][w] ? R.compositions[n][w].final : null);
      const ps = names.map(n => R.compositions[n][w] ? R.compositions[n][w].passes : null).filter(x => x !== null);
      const mean = vals.filter(x => x !== null);
      return `<tr><td>${esc(w)}</td>${vals.map(heat).join("")}${heat(mean.length ? mean.reduce((a, b) => a + b) / mean.length : null)}<td class="n">${ps.length ? f2(ps.reduce((a, b) => a + b) / ps.length) : "–"}</td></tr>`;
    }).join("");
    out.push(`<h2>Compositions (never used for choosing anything)</h2><div class="scroll"><table><tr><th>way</th>${names.map(n => `<th>${esc(n)}</th>`).join("")}<th>mean</th><th>passes / task</th></tr>${rows}</table></div>`);
  }
  if (R.programs) {
    out.push(`<h2>Mixed programs (never used for choosing anything)</h2><p class="note">Random start word and 2–4 operations, leaning toward changing the operation. Examples: ${(R.programs_examples || []).slice(0, 8).map(esc).join(" · ")}</p>${splitTable(R.programs)}`);
  }
  if (R.signals) {
    const rows = Object.entries(R.signals).map(([w, v]) => `<tr><td>${esc(w)}</td><td class="n">${f2(v.this_step.p1)}</td><td class="n">${f2(v.this_step["early commit"])}</td>
      <td class="n">${f2(v.next_step.p1)}</td><td class="n">${f2(v.next_step["early commit"])}</td><td class="n">${f2(v.commit_when_right)}</td><td class="n">${f2(v.commit_when_wrong)}</td><td class="n">${v.steps}</td></tr>`).join("");
    out.push(`<h2>What tells a step will go right</h2><p class="note">Area under the ROC curve (0.5 = no information) on held-out sequences and compositions together. "Early commit" scores a step higher the earlier its logit-lens answer stops changing.</p>
      <div class="scroll"><table><tr><th>way</th><th>this step: p1</th><th>this step: early commit</th><th>next step: p1</th><th>next step: early commit</th><th>commit block when right</th><th>when wrong</th><th>steps</th></tr>${rows}</table></div>`);
  }
  if (C) {
    const rows = C.grid.map(g => `<tr><td class="n">${g.hi}</td><td class="n">${g.lo}</td><td class="n">${g.floor ?? "–"}</td>${heat(g.final)}<td class="n">${f2(g.passes)}</td><td>${useBar(g.route_use)}</td></tr>`).join("");
    out.push(`<details><summary>The whole threshold grid (${C.tasks} fit tasks)</summary><div class="scroll"><table><tr><th>hi</th><th>lo</th><th>floor</th><th>right at the end</th><th>passes</th><th>hand-offs</th></tr>${rows}</table></div></details>`);
  }
  if (R.traces && R.traces.length) {
    out.push(`<h2>Some tasks, step by step</h2>`);
    for (const t of R.traces) {
      const last = t.steps[t.steps.length - 1];
      out.push(`<details><summary><b>${esc(t.way)}</b>: ${esc(t.start)} → ${t.ops.map(esc).join(" → ")}, wanted ${esc((t.final || []).join(" / "))}, said ${esc(last.top[0][0])} ${last.right ? "✓" : "✗"} · ${last.passes} passes</summary><div class="trace">${traceHTML(t.steps, R.n_blocks)}</div></details>`);
    }
  }
  return out.join("");
}
