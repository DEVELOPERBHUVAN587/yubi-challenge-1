
async function runValidationTest() {
  const badPayload = { ...buildPayload(), face_value: -100, coupon_rate: -0.05, frequency: 0 };
  const resp = await fetch("/api/v1/price", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(badPayload)
  });
  const data = await resp.json();
  const errBox = byId("errorBanner");
  const errs = Array.isArray(data.errors) ? data.errors : [String(data.detail || "Validation error")];
  errBox.innerHTML =
    '<div style="display:flex;justify-content:space-between;align-items:center;gap:8px;">' +
    '<strong>HTTP 422 Probe (sample face_value=-100, coupon_rate=-0.05, frequency=0 &mdash; live form preserved):</strong>' +
    '<button type="button" id="btnDismissErr" class="btn-outline" style="padding:2px 8px;font-size:11px;">Dismiss</button>' +
    '</div><ul>' + errs.map((e) => "<li>" + e + "</li>").join("") + "</ul>";
  errBox.style.display = "block";
  byId("btnDismissErr").addEventListener("click", () => { errBox.style.display = "none"; });
}

let latestResult = null;
let latestFlows = [];
let latestCurvePts = [];
let latestSpotCurve = null;
let solveMode = "price";

function byId(id) {
  return document.getElementById(id);
}

function markStale() {
  byId("staleBanner").style.display = "block";
}

function setSolveMode(mode) {
  solveMode = mode;
  byId("solveModePrice").classList.toggle("active", mode === "price");
  byId("solveModeYield").classList.toggle("active", mode === "yield");
  byId("mktPxField").classList.toggle("field-highlight", mode === "yield");
  byId("spreadField").classList.toggle("field-highlight", mode === "price");
  if (mode === "yield" && byId("market_clean_price").value.trim() === "") {
    byId("market_clean_price").value = latestResult ? latestResult.clean_price.toFixed(4) : "101.25";
  }
  if (mode === "price") {
    byId("market_clean_price").value = "";
  }
  runValuation();
}

function applyPreset(kind) {
  const presets = {
    sebi:     ["INE001A07011", "0.0785", "2", "ACT/ACT-SEBI", "MODIFIED_FOLLOWING", "0.0045", "15", "", ""],
    callable: ["INE090A08UC4-CALL", "0.0925", "2", "ACT/ACT-SEBI", "MODIFIED_FOLLOWING", "0.0065", "15", "2028-07-15", "104.25"],
    gsec:     ["IN0020230085", "0.0718", "2", "30E/360", "MODIFIED_FOLLOWING", "0.0000", "0", "", ""],
    ust:      ["US912828YV68", "0.0450", "2", "30/360", "MODIFIED_FOLLOWING", "0.0000", "0", "", ""],
    zcb:      ["IN002026Z019", "0.0000", "0", "ACT/365F", "FOLLOWING", "0.0000", "0", "", ""]
  };
  const p = presets[kind];
  if (!p) return;
  document.querySelectorAll(".preset-pill").forEach((el) => el.classList.toggle("active", el.dataset.preset === kind));
  byId("bond_id").value = p[0];
  byId("coupon_rate").value = p[1];
  byId("frequency").value = p[2];
  byId("day_count").value = p[3];
  byId("bdc").value = p[4];
  byId("credit_spread").value = p[5];
  byId("ex_interest_days").value = p[6];
  byId("call_date").value = p[7];
  byId("market_clean_price").value = p[8];
  solveMode = p[8] !== "" ? "yield" : "price";
  byId("solveModePrice").classList.toggle("active", solveMode === "price");
  byId("solveModeYield").classList.toggle("active", solveMode === "yield");
  byId("activeConvBadge").textContent = p[3];
  runValuation();
}

function buildPayload(spreadOverride = null, settleOverride = null) {
  const mktRaw = byId("market_clean_price").value.trim();
  const callRaw = byId("call_date").value.trim();
  const faceVal = parseFloat(byId("face_value").value);
  const useMkt = spreadOverride === null && settleOverride === null && (solveMode === "yield" || mktRaw !== "") && mktRaw !== "";
  return {
    bond_id: byId("bond_id").value.trim() || "BOND-01",
    face_value: Number.isFinite(faceVal) ? faceVal : 100.0,
    coupon_rate: parseFloat(byId("coupon_rate").value),
    issue_date: byId("issue_date").value,
    maturity_date: byId("maturity_date").value,
    settlement_date: settleOverride || byId("settlement_date").value,
    frequency: parseInt(byId("frequency").value, 10),
    day_count: byId("day_count").value,
    bdc: byId("bdc").value,
    credit_spread: spreadOverride !== null ? spreadOverride : parseFloat(byId("credit_spread").value),
    market_clean_price: useMkt ? parseFloat(mktRaw) : null,
    demand_elasticity_param: parseFloat(byId("demand_elasticity_param").value || "1.067"),
    ex_interest_days: parseInt(byId("ex_interest_days").value || "0", 10),
    call_schedule: callRaw !== "" ? [[callRaw, Number.isFinite(faceVal) ? faceVal : 100.0]] : []
  };
}

function updateDemandReadout() {
  if (!latestResult) return;
  const eta = parseFloat(byId("demand_elasticity_param").value || "1.067");
  const q0 = parseFloat(byId("issue_size").value || "5000");
  const px = latestResult.clean_price;
  const par = parseFloat(byId("face_value").value || "100") || 100.0;
  const qProj = q0 * Math.pow(px / par, -eta);
  const pctPerBp = eta * latestResult.modified_duration * 0.01;
  byId("c_elas").textContent = (-eta).toFixed(3);
  byId("c_dem_q").textContent = qProj.toFixed(1) + " Cr";
  byId("c_dem_bp").textContent = (pctPerBp >= 0 ? "+" : "") + pctPerBp.toFixed(4) + "%";
}

async function runValuation() {
  const btn = byId("btnCalculate");
  btn.textContent = "Calculating...";
  btn.disabled = true;
  try {
    const payload = buildPayload();
    byId("activeConvBadge").textContent = payload.day_count;
    const [priceResp, schedResp, krdResp, carryResp, curveResp] = await Promise.all([
      fetch("/api/v1/price", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(payload) }),
      fetch("/api/v1/schedule", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(payload) }),
      fetch("/api/v1/risk/key-rate-duration", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(payload) }),
      fetch("/api/v1/risk/carry-rolldown", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ ...payload, horizon_days: 90 }) }),
      fetch("/api/v1/curve/default")
    ]);
    const data = await priceResp.json();
    const errBox = byId("errorBanner");
    if (!priceResp.ok) {
      const errs = Array.isArray(data.errors) ? data.errors : [String(data.detail || "Validation error")];
      errBox.innerHTML = '<div style="display:flex;justify-content:space-between;align-items:center;gap:8px;"><strong>Validation failed (' + errs.length + ' issues):</strong><button type="button" id="btnResetValid" class="btn-outline" style="padding:2px 8px;font-size:11px;">Reset Defaults</button></div><ul>' + errs.map((e) => "<li>" + e + "</li>").join("") + "</ul>";
      setTimeout(() => { const rb = byId("btnResetValid"); if (rb) rb.addEventListener("click", () => applyPreset("sebi")); }, 0);
      errBox.style.display = "block";
      return;
    }
    errBox.style.display = "none";

    const [schedData, krdData, carryData, curveData] = await Promise.all([
      schedResp.json(), krdResp.json(), carryResp.json(), curveResp.json()
    ]);

    latestResult = data;
    latestFlows = schedData.cash_flows || [];
    latestSpotCurve = curveData;

    const totCpn = latestFlows.reduce((s, f) => s + f.coupon_amount, 0);
    const totPrin = latestFlows.reduce((s, f) => s + f.principal_amount, 0);
    const cpnPct = (totCpn + totPrin) > 0 ? (totCpn / (totCpn + totPrin)) * 100 : 0;
    byId("mixCpnBar").style.width = cpnPct.toFixed(1) + "%";
    byId("mixPrinBar").style.width = (100 - cpnPct).toFixed(1) + "%";
    byId("cfMixLabel").textContent = `Coupon ${cpnPct.toFixed(1)}% / Principal ${(100 - cpnPct).toFixed(1)}%`;

    byId("staleBanner").style.display = "none";
    byId("k_clean").textContent = data.clean_price.toFixed(4);
    byId("k_dirty_sub").textContent = `Dirty: ${data.dirty_price.toFixed(4)} | AI: ${data.accrued_interest.toFixed(4)}`;
    byId("k_lot").textContent = "\u20B9" + (data.dirty_price * 1000).toLocaleString("en-IN", { maximumFractionDigits: 2 });
    byId("k_mode_sub").textContent = data.accrued_interest < 0 ? "Ex-Interest (T-15)" : "Cum-Interest Settlement";
    byId("k_ytm").textContent = (data.ytm * 100).toFixed(4) + "%";
    byId("k_ytw_sub").textContent = "YTW: " + (data.yield_to_worst * 100).toFixed(4) + "%";
    byId("k_z").textContent = (data.z_spread * 10000).toFixed(2) + " bps";
    byId("k_g_sub").textContent = "G-Spread: " + (data.g_spread * 10000).toFixed(2) + " bps";
    byId("k_modd").textContent = data.modified_duration.toFixed(3) + "y / " + data.convexity.toFixed(2);
    byId("k_dv01_sub").textContent = "DV01: " + data.dv01.toFixed(5);

    byId("c_cpn").textContent = "+" + carryData.coupon_income.toFixed(4);
    byId("c_ptp").textContent = (carryData.pull_to_par_carry >= 0 ? "+" : "") + carryData.pull_to_par_carry.toFixed(4);
    byId("c_ptp").className = "mono " + (carryData.pull_to_par_carry >= 0 ? "pos" : "neg");
    byId("c_roll").textContent = (carryData.roll_down_pnl >= 0 ? "+" : "") + carryData.roll_down_pnl.toFixed(4);
    byId("c_tot").textContent = (carryData.total_expected_pnl >= 0 ? "+" : "") + carryData.total_expected_pnl.toFixed(4);
    byId("c_bps").textContent = carryData.annualized_carry_and_roll_bps.toFixed(1) + " bps";
    updateDemandReadout();

    byId("simDateLabel").textContent = payload.settlement_date;
    byId("sim_clean").textContent = data.clean_price.toFixed(4);
    byId("sim_acc").textContent = data.accrued_interest.toFixed(4);
    byId("sim_dirty").textContent = data.dirty_price.toFixed(4);

    renderScheduleTable(latestFlows);
    drawCurveChart(curveData);
    drawKrdChart(krdData.key_rate_durations || {});
    updateShock();
    await drawPriceYieldCurve(data.z_spread);
  } finally {
    btn.textContent = "Calculate Valuation & Risk";
    btn.disabled = false;
  }
}

function drawCurveChart(c) {
  const ts = c.tenors || [];
  const spots = (c.spot_rates || []).map((r) => r * 100);
  const fwds = (c.forward_rates || []).map((r) => r * 100);
  if (!ts.length) return;
  const allY = spots.concat(fwds);
  const minY = Math.min(...allY) - 0.12, maxY = Math.max(...allY) + 0.12;
  const minX = Math.min(...ts), maxX = Math.max(...ts);
  const padL = 44, padR = 18, padT = 20, padB = 28;
  const w = 480 - padL - padR, h = 215 - padT - padB;
  const pt = (x, y) => {
    const sx = padL + ((x - minX) / Math.max(maxX - minX, 1e-6)) * w;
    const sy = padT + h - ((y - minY) / Math.max(maxY - minY, 1e-6)) * h;
    return [sx, sy];
  };
  byId("curveRangeNote").textContent = `Spot ${spots[0].toFixed(2)}% -> ${spots[spots.length - 1].toFixed(2)}%`;
  const spotPts = ts.map((t, i) => pt(t, spots[i]));
  const fwdPts = ts.map((t, i) => pt(t, fwds[i]));
  const midY = (minY + maxY) / 2;
  byId("curveChart").innerHTML = `
    <line x1="${padL}" y1="${padT}" x2="462" y2="${padT}" stroke="#cbd5e1" stroke-opacity="0.45" />
    <line x1="${padL}" y1="${padT + h / 2}" x2="462" y2="${padT + h / 2}" stroke="#cbd5e1" stroke-opacity="0.45" />
    <line x1="${padL}" y1="${padT + h}" x2="462" y2="${padT + h}" stroke="#cbd5e1" stroke-opacity="0.7" />
    <text x="6" y="${padT + 4}" fill="#64748b" font-size="10">${maxY.toFixed(2)}%</text>
    <text x="6" y="${padT + h / 2 + 3}" fill="#64748b" font-size="10">${midY.toFixed(2)}%</text>
    <text x="6" y="${padT + h}" fill="#64748b" font-size="10">${minY.toFixed(2)}%</text>
    <text x="${padL}" y="205" fill="#64748b" font-size="10">${minX}Y</text>
    <text x="444" y="205" fill="#64748b" font-size="10">${maxX}Y</text>
    <polyline fill="none" stroke="#1d4ed8" stroke-width="2.4" points="${spotPts.map((p) => p.map((v) => v.toFixed(1)).join(",")).join(" ")}" />
    <polyline fill="none" stroke="#059669" stroke-width="2.0" stroke-dasharray="5,4" points="${fwdPts.map((p) => p.map((v) => v.toFixed(1)).join(",")).join(" ")}" />
    <g id="curveHover"></g>
  `;
  byId("curveChart").onmousemove = (ev) => {
    const rect = byId("curveChart").getBoundingClientRect();
    const mx = ((ev.clientX - rect.left) / rect.width) * 480;
    let best = 0;
    spotPts.forEach((p, i) => { if (Math.abs(p[0] - mx) < Math.abs(spotPts[best][0] - mx)) best = i; });
    const [cx, cy] = spotPts[best];
    byId("curveHover").innerHTML = `
      <line x1="${cx.toFixed(1)}" y1="${padT}" x2="${cx.toFixed(1)}" y2="${padT + h}" stroke="#64748b" stroke-dasharray="3,3" />
      <circle cx="${cx.toFixed(1)}" cy="${cy.toFixed(1)}" r="4.5" fill="#1d4ed8" />
      <text x="${Math.min(cx + 8, 315).toFixed(1)}" y="34" fill="#0f172a" font-size="10" font-weight="600">${ts[best]}Y: Spot ${spots[best].toFixed(2)}% | Fwd ${fwds[best].toFixed(2)}%</text>
    `;
  };
  byId("curveChart").onmouseleave = () => { byId("curveHover").innerHTML = ""; };
}

function drawKrdChart(krds) {
  const entries = Object.entries(krds);
  if (!entries.length) return;
  const maxV = Math.max(...entries.map((e) => Math.abs(e[1])), 0.01);
  const w = 480, h = 198, padL = 24, padR = 16, padT = 20, padB = 26;
  const barW = (w - padL - padR) / entries.length;
  byId("krdChart").innerHTML = entries.map(([lbl, val], i) => {
    const bh = (Math.max(val, 0) / maxV) * (h - padT - padB);
    const x = padL + i * barW + 5;
    const y = h - padB - bh;
    const fill = val > 0.25 ? "#1d4ed8" : "#93c5fd";
    return `
      <rect x="${x.toFixed(1)}" y="${y.toFixed(1)}" width="${Math.max(barW - 10, 8).toFixed(1)}" height="${bh.toFixed(1)}" fill="${fill}" rx="3" />
      <text x="${(x + barW / 2 - 5).toFixed(1)}" y="${h - 9}" fill="#64748b" font-size="9.5" text-anchor="middle">${lbl}</text>
      <text x="${(x + barW / 2 - 5).toFixed(1)}" y="${Math.max(y - 4, 12).toFixed(1)}" fill="#475569" font-size="9" text-anchor="middle">${val.toFixed(2)}</text>
    `;
  }).join("");
}

function renderShockLadder(pts) {
  const ladderShifts = new Set([-200, -100, -50, -25, 0, 25, 50, 100, 200]);
  const base = pts.find((p) => p.bps === 0) || pts[6];
  byId("shockTableBody").innerHTML = pts.filter((p) => ladderShifts.has(p.bps)).map((p) => {
    const exactDp = p.dirty_price - base.dirty_price;
    const dy = (p.ytm - base.ytm);
    const taylorDp = (-base.modified_duration * base.dirty_price * dy) + (0.5 * base.convexity * base.dirty_price * dy * dy);
    return `<tr>
      <td class="mono">${p.bps >= 0 ? "+" : ""}${p.bps} bps</td>
      <td class="num mono">${(p.ytm * 100).toFixed(2)}%</td>
      <td class="num mono">${p.dirty_price.toFixed(4)}</td>
      <td class="num mono ${exactDp >= 0 ? "pos" : "neg"}">${exactDp >= 0 ? "+" : ""}${exactDp.toFixed(4)}</td>
      <td class="num mono">${taylorDp >= 0 ? "+" : ""}${taylorDp.toFixed(4)}</td>
    </tr>`;
  }).join("");
}

async function drawPriceYieldCurve(baseSpread) {
  const bpsList = [-250, -200, -150, -100, -50, -25, 0, 25, 50, 100, 150, 200, 250];
  const pts = await Promise.all(bpsList.map(async (bps) => {
    const r = await fetch("/api/v1/price", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(buildPayload(baseSpread + bps * 1e-4)) });
    const d = await r.json();
    return { ...d, bps };
  }));
  latestCurvePts = pts;
  renderShockLadder(pts);

  const xs = pts.map((p) => p.ytm * 100);
  const ys = pts.map((p) => p.clean_price);
  const minX = Math.min(...xs), maxX = Math.max(...xs);
  const minY = Math.min(...ys), maxY = Math.max(...ys);
  const padL = 46, padR = 18, padT = 20, padB = 28;
  const w = 480 - padL - padR, h = 215 - padT - padB;
  const toSvg = (x, y) => [
    padL + ((x - minX) / Math.max(maxX - minX, 1e-6)) * w,
    padT + h - ((y - minY) / Math.max(maxY - minY, 1e-6)) * h
  ];
  byId("pyRangeNote").textContent = `Px ${minY.toFixed(1)}-${maxY.toFixed(1)} | YTM ${minX.toFixed(2)}%-${maxX.toFixed(2)}%`;
  const svgPts = pts.map((p, i) => toSvg(xs[i], ys[i]));
  const mid = svgPts[6];
  byId("pyChart").innerHTML = `
    <line x1="${padL}" y1="${padT}" x2="462" y2="${padT}" stroke="#cbd5e1" stroke-opacity="0.45" />
    <line x1="${padL}" y1="${padT + h / 2}" x2="462" y2="${padT + h / 2}" stroke="#cbd5e1" stroke-opacity="0.45" />
    <line x1="${padL}" y1="${padT + h}" x2="462" y2="${padT + h}" stroke="#cbd5e1" stroke-opacity="0.7" />
    <text x="6" y="${padT + 4}" fill="#64748b" font-size="10">${maxY.toFixed(1)}</text>
    <text x="6" y="${padT + h / 2 + 3}" fill="#64748b" font-size="10">${((minY + maxY) / 2).toFixed(1)}</text>
    <text x="6" y="${padT + h}" fill="#64748b" font-size="10">${minY.toFixed(1)}</text>
    <text x="${padL}" y="205" fill="#64748b" font-size="10">${minX.toFixed(2)}%</text>
    <text x="424" y="205" fill="#64748b" font-size="10">${maxX.toFixed(2)}%</text>
    <polyline fill="none" stroke="#1d4ed8" stroke-width="2.5" points="${svgPts.map((p) => p.map((v) => v.toFixed(1)).join(",")).join(" ")}" />
    <circle cx="${mid[0].toFixed(1)}" cy="${mid[1].toFixed(1)}" r="5" fill="#059669" stroke="#ffffff" stroke-width="1.5" />
    <g id="pyHover"></g>
  `;
  byId("pyChart").onmousemove = (ev) => {
    const rect = byId("pyChart").getBoundingClientRect();
    const mx = ((ev.clientX - rect.left) / rect.width) * 480;
    let best = 0;
    svgPts.forEach((p, i) => { if (Math.abs(p[0] - mx) < Math.abs(svgPts[best][0] - mx)) best = i; });
    const [cx, cy] = svgPts[best];
    const p = pts[best];
    byId("pyHover").innerHTML = `
      <line x1="${cx.toFixed(1)}" y1="${padT}" x2="${cx.toFixed(1)}" y2="${padT + h}" stroke="#64748b" stroke-dasharray="3,3" />
      <circle cx="${cx.toFixed(1)}" cy="${cy.toFixed(1)}" r="4.5" fill="#1d4ed8" />
      <text x="${Math.min(cx + 8, 285).toFixed(1)}" y="34" fill="#0f172a" font-size="10" font-weight="600">${p.bps >= 0 ? "+" : ""}${p.bps}bp | YTM ${(p.ytm * 100).toFixed(2)}% | Px ${p.clean_price.toFixed(2)}</text>
    `;
  };
  byId("pyChart").onclick = (ev) => {
    const rect = byId("pyChart").getBoundingClientRect();
    const mx = ((ev.clientX - rect.left) / rect.width) * 480;
    let best = 0;
    svgPts.forEach((p, i) => { if (Math.abs(p[0] - mx) < Math.abs(svgPts[best][0] - mx)) best = i; });
    byId("shockSlider").value = String(pts[best].bps);
    updateShock();
  };
  byId("pyChart").onmouseleave = () => { byId("pyHover").innerHTML = ""; };
}

function updateShock() {
  if (!latestResult) return;
  const bps = parseFloat(byId("shockSlider").value);
  byId("shockLabel").textContent = (bps >= 0 ? "+" : "") + bps + " bps";
  const dy = bps * 1e-4;
  const p0 = latestResult.dirty_price;
  const durTerm = -latestResult.modified_duration * p0 * dy;
  const convTerm = 0.5 * latestResult.convexity * p0 * dy * dy;
  const tot = durTerm + convTerm;
  byId("s_dur").textContent = (durTerm >= 0 ? "+" : "") + durTerm.toFixed(4);
  byId("s_dur").className = "mono " + (durTerm >= 0 ? "pos" : "neg");
  byId("s_conv").textContent = "+" + convTerm.toFixed(4);
  byId("s_tot").textContent = (tot >= 0 ? "+" : "") + tot.toFixed(4);
  byId("s_tot").className = "mono " + (tot >= 0 ? "pos" : "neg");
}

async function updateSettlementScrub() {
  const pct = parseFloat(byId("settleSlider").value) / 100.0;
  const t0 = new Date(byId("issue_date").value).getTime();
  const t1 = new Date(byId("maturity_date").value).getTime() - 86400000;
  if (!Number.isFinite(t0) || !Number.isFinite(t1) || t1 <= t0) return;
  const simDate = new Date(t0 + pct * (t1 - t0)).toISOString().slice(0, 10);
  byId("simDateLabel").textContent = simDate;
  const r = await fetch("/api/v1/schedule", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(buildPayload(null, simDate)) });
  if (r.ok) {
    const d = await r.json();
    byId("sim_clean").textContent = d.clean_price.toFixed(4);
    byId("sim_acc").textContent = d.accrued_interest.toFixed(4);
    byId("sim_acc").className = "mono " + (d.accrued_interest < 0 ? "warn-txt" : "");
    byId("sim_dirty").textContent = d.dirty_price.toFixed(4);
  }
}

function renderScheduleTable(flows) {
  byId("schedBody").innerHTML = flows.map((cf) => `
    <tr>
      <td class="mono">${cf.accrual_start} &rarr; ${cf.accrual_end}</td>
      <td class="mono">${cf.payment_date}</td>
      <td class="num mono">${cf.year_fraction.toFixed(6)}</td>
      <td class="num mono">${cf.coupon_amount.toFixed(4)}</td>
      <td class="num mono">${cf.principal_amount.toFixed(4)}</td>
      <td class="num mono"><strong>${cf.total_cash_flow.toFixed(4)}</strong></td>
    </tr>
  `).join("");
}

function downloadScheduleCsv() {
  if (!latestFlows.length) return;
  const header = "accrual_start,accrual_end,payment_date,year_fraction,coupon_amount,principal_amount,total_cash_flow\n";
  const rows = latestFlows.map((c) => `${c.accrual_start},${c.accrual_end},${c.payment_date},${c.year_fraction},${c.coupon_amount},${c.principal_amount},${c.total_cash_flow}`).join("\n");
  const a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob([header + rows], { type: "text/csv" }));
  a.download = `${byId("bond_id").value || "bond"}_schedule.csv`;
  a.click();
}

async function runAuction() {
  let bids;
  try { bids = JSON.parse(byId("bids_json").value); } catch (e) { alert("Invalid JSON: " + e.message); return; }
  const payload = JSON.stringify({ bids, issue_size: parseFloat(byId("issue_size").value) });
  const [aRes, cRes] = await Promise.all([
    fetch("/api/v1/demand/auction-clear", { method: "POST", headers: { "Content-Type": "application/json" }, body: payload }).then((r) => r.json()),
    fetch("/api/v1/demand/clearing-price", { method: "POST", headers: { "Content-Type": "application/json" }, body: payload }).then((r) => r.json())
  ]);
  byId("a_px").textContent = aRes.clearing_price.toFixed(4);
  byId("a_btc").textContent = `${aRes.bid_to_cover.toFixed(2)}x (${(aRes.marginal_allocation_ratio * 100).toFixed(1)}%)`;
  byId("a_elas").textContent = cRes.elasticity_b.toFixed(3);
  byId("a_ci").textContent = `[${cRes.ci_95_low.toFixed(1)}, ${cRes.ci_95_high.toFixed(1)}] | R2=${cRes.r_squared.toFixed(4)}`;
}

async function runSampleBlotter() {
  const sampleCsv = [
    "bond_id,rating,coupon_rate,issue_date,maturity_date,settlement_date,frequency,day_count,ex_interest_days,market_clean_price,bid,ask",
    "INE001A07011,AAA,0.0785,2024-01-15,2031-01-15,2026-12-07,2,ACT/ACT-SEBI,15,101.42,101.38,101.46",
    "INE001A07029,AAA,0.0795,2024-03-15,2032-03-15,2026-12-07,2,ACT/ACT-SEBI,15,,,",
    "INE115A07902,AA+,0.0845,2024-02-28,2030-02-28,2026-12-07,2,ACT/ACT-SEBI,15,101.88,101.80,101.96",
    "INE115A07910,AA+,0.0860,2024-05-10,2031-05-10,2026-12-07,2,ACT/ACT-SEBI,15,,,",
    "IN0020230085,SOV,0.0718,2023-08-14,2033-08-14,2026-12-07,2,30E/360,0,100.18,100.15,100.21",
    "IN002026Z019,SOV,0.0000,2026-06-11,2027-06-10,2026-12-07,0,ACT/365F,0,96.74,96.72,96.76",
    "BAD-CROSSED-01,AA,0.0850,2024-01-15,2029-01-15,2026-12-07,2,30/360,0,101.20,101.50,101.00"
  ].join("\n");
  const d = await fetch("/api/v1/portfolio/ingest-csv", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ csv_text: sampleCsv }) }).then((r) => r.json());
  byId("blotterStatus").innerHTML = `Priced: <strong>${d.priced_count}</strong> &middot; Rejected: <strong>${d.rejected_count}</strong> (${d.rejected.map((x) => x.bond_id + ": " + x.reason).join(", ")}) &middot; Digest: <code>${d.sha256_digest.slice(0, 16)}...</code>`;
  byId("blotterBody").innerHTML = d.results.map((x) => `
    <tr>
      <td class="mono"><strong>${x.bond_id}</strong></td>
      <td><span class="${x.pricing_mode === "MARKET_QUOTE" ? "pill-mkt" : "pill-imp"}">${x.pricing_mode}</span></td>
      <td class="num mono">${x.clean_price.toFixed(4)}</td>
      <td class="num mono">${x.accrued_interest.toFixed(4)}</td>
      <td class="num mono">${(x.ytm * 100).toFixed(3)}%</td>
      <td class="num mono">${(x.z_spread * 10000).toFixed(1)} bps</td>
      <td class="num mono">${x.modified_duration.toFixed(3)}y</td>
      <td class="num mono">${x.dv01.toFixed(5)}</td>
    </tr>
  `).join("");
}

function switchTab(tabName) {
  document.querySelectorAll(".tab-btn").forEach((b) => b.classList.toggle("active", b.dataset.tab === tabName));
  document.querySelectorAll(".tab-pane").forEach((p) => p.classList.toggle("active", p.id === "tab-" + tabName));
}

window.addEventListener("DOMContentLoaded", async () => {
  byId("solveModePrice").addEventListener("click", () => setSolveMode("price"));
  byId("solveModeYield").addEventListener("click", () => setSolveMode("yield"));
  document.querySelectorAll(".preset-pill").forEach((btn) => btn.addEventListener("click", () => applyPreset(btn.dataset.preset)));
  document.querySelectorAll("#bondForm input, #bondForm select").forEach((el) => {
    el.addEventListener("input", markStale);
    el.addEventListener("change", markStale);
  });
  byId("btnCalculate").addEventListener("click", runValuation);
  byId("btnResetForm").addEventListener("click", () => applyPreset("sebi"));
  byId("btnTestError").addEventListener("click", runValidationTest);
  document.querySelectorAll('#bondForm input[type="number"]').forEach((el) => el.addEventListener("wheel", (e) => e.preventDefault(), { passive: false }));
  byId("btnCopyJson").addEventListener("click", async () => {
    await navigator.clipboard.writeText(JSON.stringify(buildPayload(), null, 2));
    byId("btnCopyJson").textContent = "Copied JSON!";
    setTimeout(() => { byId("btnCopyJson").textContent = "Copy API JSON"; }, 1400);
  });
  byId("btnRunAuction").addEventListener("click", runAuction);
  byId("btnRunBlotter").addEventListener("click", runSampleBlotter);
  byId("btnExportCsv").addEventListener("click", downloadScheduleCsv);
  byId("shockSlider").addEventListener("input", updateShock);
  byId("settleSlider").addEventListener("input", updateSettlementScrub);
  byId("issue_size").addEventListener("input", updateDemandReadout);
  document.querySelectorAll(".tab-btn").forEach((btn) => btn.addEventListener("click", () => switchTab(btn.dataset.tab)));
  byId("btnThemeToggle").addEventListener("click", () => {
    const isDark = document.documentElement.classList.toggle("dark");
    byId("btnThemeToggle").textContent = isDark ? "Editorial Light" : "Dark Desk";
  });

  await runValuation();
  await runAuction();
  await runSampleBlotter();

  const view = new URLSearchParams(window.location.search).get("view");
  if (view === "risk") byId("riskSection").scrollIntoView({ behavior: "instant" });
  else if (view === "blotter") byId("blotterSection").scrollIntoView({ behavior: "instant" });
  else if (view === "callable") applyPreset("callable");
  else if (view === "gsec") applyPreset("gsec");
  else if (view === "error") await runValidationTest();
});
