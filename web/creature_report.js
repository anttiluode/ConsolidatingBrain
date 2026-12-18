// The creature's habits and its days, as HTML (used by the headless report and the live world).
const cesc = s => String(s ?? "").replace(/[&<>"']/g, c => ({"&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;"}[c]));
const cf = (x, d = 2) => (x === null || x === undefined) ? "–" : Number(x).toFixed(d);
const SERIES = [
  ["creature", "var(--fg)", 3], ["always snap", "var(--snap)", 1.5], ["always verbal", "var(--verbal)", 1.5],
  ["adaptive (p1)", "var(--muted)", 1.5], ["aware (op change)", "var(--good)", 1.5],
];

function curveSVG(history, field = "score") {
  if (!history || !history.length) return `<p class="note">No days yet.</p>`;
  const W = 560, H = 220, P = {l: 44, r: 14, t: 12, b: 30};
  const pts = name => history.map(d => name === "creature" ? d[field] : (d.ghosts && d.ghosts[name] ? d.ghosts[name][field] : null));
  const all = SERIES.flatMap(([n]) => pts(n)).filter(v => v !== null);
  let lo = Math.min(...all), hi = Math.max(...all);
  if (hi - lo < 0.05) { lo -= 0.05; hi += 0.05; }
  const x = i => P.l + (history.length === 1 ? (W - P.l - P.r) / 2 : i * (W - P.l - P.r) / (history.length - 1));
  const y = v => P.t + (hi - v) * (H - P.t - P.b) / (hi - lo);
  const ticks = [lo, (lo + hi) / 2, hi];
  let s = `<svg viewBox="0 0 ${W} ${H}" width="100%" style="max-width:${W}px" role="img" aria-label="daily ${field}">`;
  s += ticks.map(t => `<line x1="${P.l}" x2="${W - P.r}" y1="${y(t)}" y2="${y(t)}" stroke="var(--line)"/><text x="${P.l - 6}" y="${y(t) + 4}" font-size="10" text-anchor="end" fill="var(--muted)">${t.toFixed(2)}</text>`).join("");
  s += history.map((d, i) => `<text x="${x(i)}" y="${H - 10}" font-size="10" text-anchor="middle" fill="var(--muted)">${d.day}</text>`).join("");
  for (const [name, col, w] of SERIES) {
    const v = pts(name);
    if (v.every(q => q === null)) continue;
    const path = v.map((q, i) => q === null ? "" : `${i ? "L" : "M"}${x(i).toFixed(1)},${y(q).toFixed(1)}`).join("");
    s += `<path d="${path}" fill="none" stroke="${col}" stroke-width="${w}"/>`;
    s += v.map((q, i) => q === null ? "" : `<circle cx="${x(i)}" cy="${y(q)}" r="${name === "creature" ? 3.5 : 2.2}" fill="${col}"><title>${cesc(name)}, day ${history[i].day}: ${q.toFixed(3)}</title></circle>`).join("");
  }
  s += `</svg><div class="legend">${SERIES.map(([n, c]) => `<span><i style="background:${c}"></i>${cesc(n)}</span>`).join("")}</div>`;
  return s;
}

function habitTableHTML(st, flash) {
  const keys = Object.keys(st.values || {}).sort();
  if (!keys.length) return `<p class="note">No habits yet: every hand-off uses the p1 rule until the creature has slept.</p>`;
  const routes = ["snap", "soft", "verbal"];
  const rows = keys.map(k => {
    const [chg, op, bin] = k.split("|");
    const d = st.values[k];
    const means = routes.map(r => d[r] ? d[r][0] / d[r][1] : null);
    const best = st.table[k];
    const cells = routes.map((r, i) => {
      const m = means[i];
      const n = d[r] ? d[r][1] : 0;
      const a = m === null ? 0 : Math.max(0, Math.min(1, (m + 0.6) / 1.4));
      return `<td class="heat" style="background: color-mix(in srgb, var(--${r}) ${Math.round(60 * a)}%, transparent);${best === r ? "outline:2px solid var(--fg);outline-offset:-2px" : ""}" title="${cesc(r)}: mean ${cf(m, 3)} over ${n} dreams">${cf(m)}</td>`;
    }).join("");
    return `<tr${flash && flash.includes(k) ? ' class="flash"' : ""}><td>${chg === "change" ? "changes to" : "repeats"}</td><td>${cesc(op)}</td><td>${cesc(bin)}</td>${cells}<td>${best ? `<span class="pill ${best}">${best}</span>` : `<span class="note">p1 rule</span>`}</td><td class="n">${d.snap ? d.snap[1] : 0}</td></tr>`;
  }).join("");
  return `<div class="scroll"><table><tr><th>operation</th><th>next op</th><th>last step</th><th>snap</th><th>soft</th><th>verbal</th><th>habit</th><th>dreams</th></tr>${rows}</table></div>
    <p class="note">Mean dream score (right = 1, minus ${cf(st.cost)} per forward pass) when that route was forced at a hand-off with this key. Outlined: the habit.</p>`;
}

function daysTableHTML(history) {
  if (!history || !history.length) return "";
  const names = SERIES.slice(1).map(s => s[0]);
  const rows = history.map(d => `<tr><td class="n">${d.day}</td><td class="n"><b>${cf(d.score, 3)}</b></td><td class="n">${cf(d.right)}</td><td class="n">${cf(d.passes)}</td><td class="n">${Math.round(100 * (d.from_habit || 0))}%</td>
    ${names.map(n => d.ghosts && d.ghosts[n] ? `<td class="n">${cf(d.ghosts[n].score, 3)}</td>` : `<td>–</td>`).join("")}</tr>`).join("");
  return `<div class="scroll"><table><tr><th>day</th><th>creature score</th><th>right</th><th>passes</th><th>from habits</th>${names.map(n => `<th>${cesc(n)}</th>`).join("")}</tr>${rows}</table></div>`;
}

function renderCreature(R) {
  const st = R.creature;
  const h = st.history;
  const mean = (f, from) => { const v = h.slice(from).map(f).filter(x => x !== null && x !== undefined); return v.length ? v.reduce((a, b) => a + b) / v.length : null; };
  const out = [];
  out.push(`<p class="note">${h.length} days of ${R.settings.per_day} new stones each; a right answer is worth 1 and every forward pass costs ${cf(st.cost)}. ${R.minutes} min.</p>`);
  out.push(`<h2>Daily score</h2>${curveSVG(h, "score")}`);
  if (h.length > 1) {
    out.push(`<p class="note">After the first night (days 2–${h[h.length - 1].day}), mean score: creature ${cf(mean(d => d.score, 1), 3)}; ${SERIES.slice(1).map(([n]) => `${cesc(n)} ${cf(mean(d => d.ghosts[n] ? d.ghosts[n].score : null, 1), 3)}`).join("; ")}.</p>`);
  }
  out.push(`<h2>Right answers per day</h2>${curveSVG(h, "right")}`);
  out.push(`<h2>Days</h2>${daysTableHTML(h)}`);
  out.push(`<h2>Habits after the last night</h2>${habitTableHTML(st)}`);
  return out.join("");
}
