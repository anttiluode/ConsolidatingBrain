// The consolidating brain's days and nights (used by the headless report and the live world).
function lineChart(labels, series, opts = {}) {
  const W = 560, H = opts.h || 220, P = {l: 44, r: 14, t: 12, b: 30};
  const all = series.flatMap(s => s.values).filter(v => v !== null && v !== undefined);
  if (!all.length) return `<p class="note">Nothing yet.</p>`;
  let lo = opts.lo ?? Math.min(...all), hi = opts.hi ?? Math.max(...all);
  if (hi - lo < 0.05) { lo -= 0.05; hi += 0.05; }
  const n = labels.length;
  const x = i => P.l + (n === 1 ? (W - P.l - P.r) / 2 : i * (W - P.l - P.r) / (n - 1));
  const y = v => P.t + (hi - v) * (H - P.t - P.b) / (hi - lo);
  let s = `<svg viewBox="0 0 ${W} ${H}" width="100%" style="max-width:${W}px" role="img">`;
  s += [lo, (lo + hi) / 2, hi].map(t => `<line x1="${P.l}" x2="${W - P.r}" y1="${y(t)}" y2="${y(t)}" stroke="var(--line)"/><text x="${P.l - 6}" y="${y(t) + 4}" font-size="10" text-anchor="end" fill="var(--muted)">${t.toFixed(2)}</text>`).join("");
  s += labels.map((l, i) => `<text x="${x(i)}" y="${H - 10}" font-size="10" text-anchor="middle" fill="var(--muted)">${l}</text>`).join("");
  for (const se of series) {
    const v = se.values;
    if (v.every(q => q === null || q === undefined)) continue;
    let d = "", pen = false;
    v.forEach((q, i) => { if (q === null || q === undefined) { pen = false; return; } d += `${pen ? "L" : "M"}${x(i).toFixed(1)},${y(q).toFixed(1)}`; pen = true; });
    s += `<path d="${d}" fill="none" stroke="${se.color}" stroke-width="${se.width || 1.5}" ${se.dash ? 'stroke-dasharray="5 4"' : ""}/>`;
    s += v.map((q, i) => q === null || q === undefined ? "" : `<circle cx="${x(i)}" cy="${y(q)}" r="${se.width > 2 ? 3.5 : 2.2}" fill="${se.color}"><title>${cesc(se.name)}, ${labels[i]}: ${q.toFixed(3)}</title></circle>`).join("");
  }
  s += `</svg><div class="legend">${series.map(se => `<span><i style="background:${se.color}"></i>${cesc(se.name)}</span>`).join("")}</div>`;
  return s;
}

const GHOST_COLORS = {"always snap": "var(--snap)", "always verbal": "var(--verbal)", "adaptive (p1)": "var(--muted)",
  "aware (op change)": "var(--good)", "always snap, consolidated": "var(--soft)"};

function dayChart(h, field) {
  const series = [{name: "brain (habits + consolidation)", color: "var(--fg)", width: 3, values: h.map(d => d[field])},
    {name: "twin (habits only)", color: "var(--warn)", width: 2, dash: true, values: h.map(d => d.twin ? d.twin[field] : null)}];
  for (const [g, c] of Object.entries(GHOST_COLORS)) series.push({name: g, color: c, values: h.map(d => d.ghosts && d.ghosts[g] ? d.ghosts[g][field] : null)});
  return lineChart(h.map(d => d.day), series);
}

function gapChart(nights) {
  const L = nights.map(n => n.night);
  const g = k => nights.map(n => n.gaps ? n.gaps[k] : null);
  return lineChart(L, [
    {name: "gear shift: snap (adapted)", color: "var(--snap)", width: 2.5, values: g("shift snap")},
    {name: "gear shift: soft", color: "var(--soft)", values: g("shift soft")},
    {name: "gear shift: verbal", color: "var(--verbal)", width: 2.5, values: g("shift verbal")},
    {name: "groove: snap (adapted)", color: "var(--snap)", dash: true, values: g("groove snap")},
    {name: "groove: verbal", color: "var(--verbal)", dash: true, values: g("groove verbal")},
  ], {lo: 0, hi: 1});
}

function nightsTable(nights) {
  if (!nights || !nights.length) return "";
  const rows = nights.map(n => `<tr><td class="n">${n.night}</td><td class="n">${n.dreams}</td><td class="n">${cf(n.gaps["shift snap"])} / ${cf(n.gaps["shift verbal"])}</td><td class="n">${n.gaps["shift n"]}</td>
    <td class="n">${n.buffer ?? "–"} (${n.shift_cases ?? 0})</td><td class="n">${n.trained ? `${cf(n.loss_first, 3)} → ${cf(n.loss_last, 3)}` : "–"}</td>
    <td class="n">${n.trained ? `${cf(n.before.shift_agree)} → ${cf(n.after.shift_agree)}` : "–"}</td><td class="n">${n.trained ? `${cf(n.before.groove_agree)} → ${cf(n.after.groove_agree)}` : "–"}</td>
    <td>${Object.entries(n.changed || {}).map(([k, [a, b]]) => `${cesc(k.replaceAll("|", " · "))}: ${a || "p1"}→<b>${b}</b>`).join("<br>")}</td></tr>`).join("");
  return `<div class="scroll"><table><tr><th>night</th><th>dreams</th><th>gear shifts right: snap / verbal</th><th>n</th><th>buffer (shifts)</th><th>loss</th><th>shift agreement</th><th>groove agreement</th><th>habits changed</th></tr>${rows}</table></div>
  <p class="note">"Gear shifts right" comes from that night's dreams, before its consolidation: new stones, with the adapter from earlier nights. Agreement (does the adapted snap's top token match the target's) is measured on the newest training cases, so it is an in-sample check, not a test.</p>`;
}

function renderBrain(R) {
  const b = R.brain, h = b.history, out = [];
  const mean = (f, from) => { const v = h.slice(from).map(f).filter(x => x !== null && x !== undefined); return v.length ? v.reduce((a, c) => a + c) / v.length : null; };
  out.push(`<p class="note">${h.length} days of ${R.settings.per_day} new stones; right = 1, each forward pass −${cf(b.cost)}. Consolidation: rank ${R.settings.rank}, ${R.settings.steps} steps a night. ${R.minutes} min.</p>`);
  out.push(`<h2>Daily score</h2>${dayChart(h, "score")}`);
  if (h.length > 1) {
    const names = Object.keys(GHOST_COLORS);
    out.push(`<p class="note">Days 2–${h[h.length - 1].day}, mean score: brain ${cf(mean(d => d.score, 1), 3)}, twin ${cf(mean(d => d.twin ? d.twin.score : null, 1), 3)}; ${names.map(n => `${cesc(n)} ${cf(mean(d => d.ghosts[n] ? d.ghosts[n].score : null, 1), 3)}`).join("; ")}.</p>`);
  }
  out.push(`<h2>Gear shifts in the dreams, night by night</h2><p class="note">How often a stone comes out right when each route is forced at a hand-off where the operation changes (solid) or repeats (dashed).</p>${gapChart(b.nights || [])}`);
  out.push(`<h2>Nights</h2>${nightsTable(b.nights)}`);
  out.push(`<h2>Passes per stone</h2>${dayChart(h, "passes")}`);
  out.push(`<h2>Right answers per day</h2>${dayChart(h, "right")}`);
  out.push(`<h2>The brain's habits</h2>${habitTableHTML(b)}`);
  if (R.twin) out.push(`<h2>The twin's habits</h2>${habitTableHTML(R.twin)}`);
  return out.join("");
}
