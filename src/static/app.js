let latestResult = null;
let latestFlows = [];

function markStale() {
  document.getElementById("staleBanner").style.display = "block";
}

function applyPreset(kind) {
  const presets = {
    sebi:     ["INE001A07011", "0.0785", "2", "ACT/ACT-SEBI", "0.0045", "15", "", ""],
    callable: ["INE090A08UC4-CALL", "0.0925", "2", "ACT/ACT-SEBI", "0.0065", "15", "2028-07-15", "104.25"],
    gsec:     ["IN0020230085", "0.0718", "2", "30E/360", "0.0000", "0", "", ""],
    ust:      ["US912828YV68", "0.0450", "2", "30/360", "0.0000", "0", "", ""],
    zcb:      ["IN002026Z019", "0.0000", "0", "ACT/365F", "0.0000", "0", "", ""]
  };
  const p = presets[kind];
  document.getElementById("bond_id").value = p[0];
  document.getElementById("coupon_rate").value = p[1];
  document.getElementById("frequency").value = p[2];
  document.getElementById("day_count").value = p[3];
  document.getElementById("credit_spread").value = p[4];
  document.getElementById("ex_interest_days").value = p[5];
  document.getElementById("call_date").value = p[6];
  document.getElementById("market_clean_price").value = p[7];
  runValuation();
}

function buildPayload(spreadOverride = null, settleOverride = null) {
  const mktRaw = document.getElementById("market_clean_price").value.trim();
  const callRaw = document.getElementById("call_date").value.trim();
  const faceVal = parseFloat(document.getElementById("face_value").value);
  return {
    bond_id: document.getElementById("bond_id").value.trim(),
    face_value: faceVal,
    coupon_rate: parseFloat(document.getElementById("coupon_rate").value),
    issue_date: document.getElementById("issue_date").value,
    maturity_date: document.getElementById("maturity_date").value,
    settlement_date: settleOverride || document.getElementById("settlement_date").value,
    frequency: parseInt(document.getElementById("frequency").value, 10),
    day_count: document.getElementById("day_count").value,
    bdc: document.getElementById("bdc").value,
    credit_spread: spreadOverride !== null ? spreadOverride : parseFloat(document.getElementById("credit_spread").value),
    market_clean_price: spreadOverride === null && settleOverride === null && mktRaw !== "" ? parseFloat(mktRaw) : null,
    demand_elasticity_param: parseFloat(document.getElementById("demand_elasticity_param").value),
    ex_interest_days: parseInt(document.getElementById("ex_interest_days").value || "0", 10),
    call_schedule: callRaw !== "" ? [[callRaw, faceVal]] : []
  };
}

async function runValuation() {
  const payload = buildPayload();
  const [priceResp, schedResp, krdResp, carryResp, curveResp] = await Promise.all([
    fetch("/api/v1/price", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(payload) }),
    fetch("/api/v1/schedule", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(payload) }),
    fetch("/api/v1/risk/key-rate-duration", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(payload) }),
    fetch("/api/v1/risk/carry-rolldown", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ ...payload, horizon_days: 90 }) }),
    fetch("/api/v1/curve/default")
  ]);
  const data = await priceResp.json();
  if (!priceResp.ok) {
    alert(data.detail || "Validation error");
    return;
  }
  const schedData = await schedResp.json();
  const krdData = await krdResp.json();
  const carryData = await carryResp.json();
  const curveData = await curveResp.json();

  latestResult = data;
  latestFlows = schedData.cash_flows || [];

  document.getElementById("staleBanner").style.display = "none";
  document.getElementById("k_clean").textContent = data.clean_price.toFixed(4);
  document.getElementById("k_dirty_sub").textContent = "Dirty: " + data.dirty_price.toFixed(4);
  document.getElementById("k_acc").textContent = data.accrued_interest.toFixed(4);
  document.getElementById("k_mode_sub").textContent = data.accrued_interest < 0 ? "Ex-Interest Window (<0)" : "Cum-Interest Accrual";
  document.getElementById("k_ytm").textContent = (data.ytm * 100).toFixed(4) + "%";
  document.getElementById("k_ytw_sub").textContent = "YTW: " + (data.yield_to_worst * 100).toFixed(4) + "%";
  document.getElementById("k_z").textContent = (data.z_spread * 10000).toFixed(2) + " bps";
  document.getElementById("k_g_sub").textContent = "G-Spread: " + (data.g_spread * 10000).toFixed(2) + " bps";
  document.getElementById("k_modd").textContent = data.modified_duration.toFixed(3) + "y / " + data.convexity.toFixed(2);
  document.getElementById("k_dv01_sub").textContent = "DV01: " + data.dv01.toFixed(5);

  document.getElementById("c_cpn").textContent = "+" + carryData.coupon_income.toFixed(4);
  document.getElementById("c_ptp").textContent = carryData.pull_to_par_carry.toFixed(4);
  document.getElementById("c_roll").textContent = carryData.roll_down_pnl.toFixed(4);
  document.getElementById("c_tot").textContent = carryData.total_expected_pnl.toFixed(4);
  document.getElementById("c_bps").textContent = carryData.annualized_carry_and_roll_bps.toFixed(1) + " bps";
  document.getElementById("c_elas").textContent = data.arc_price_elasticity_of_demand.toFixed(3);

  document.getElementById("sim_clean").textContent = data.clean_price.toFixed(4);
  document.getElementById("sim_acc").textContent = data.accrued_interest.toFixed(4);
  document.getElementById("sim_dirty").textContent = data.dirty_price.toFixed(4);

  renderScheduleTable(latestFlows);
  drawCurveChart(curveData);
  drawKrdChart(krdData.key_rate_durations || {});
  updateShock();
  await drawPriceYieldCurve(data.z_spread);
}

function drawCurveChart(c) {
  const ts = c.tenors || [];
  const spots = (c.spot_rates || []).map(r => r * 100);
  const fwds = (c.forward_rates || []).map(r => r * 100);
  if (!ts.length) return;
  const allY = spots.concat(fwds);
  const minY = Math.min(...allY) - 0.1, maxY = Math.max(...allY) + 0.1;
  const minX = Math.min(...ts), maxX = Math.max(...ts);
  const pad = 26, w = 430 - 2 * pad, h = 205 - 2 * pad;
  const pt = (x, y) => {
    const sx = pad + ((x - minX) / Math.max(maxX - minX, 1e-6)) * w;
    const sy = pad + h - ((y - minY) / Math.max(maxY - minY, 1e-6)) * h;
    return `${sx.toFixed(1)},${sy.toFixed(1)}`;
  };
  const spotPoly = ts.map((t, i) => pt(t, spots[i])).join(" ");
  const fwdPoly = ts.map((t, i) => pt(t, fwds[i])).join(" ");
  document.getElementById("curveChart").innerHTML = `
    <polyline fill="none" stroke="#38bdf8" stroke-width="2.3" points="${spotPoly}" />
    <polyline fill="none" stroke="#10b981" stroke-width="2.0" stroke-dasharray="4,3" points="${fwdPoly}" />
    <text x="14" y="16" fill="#94a3b8" font-size="10">Spot Zero (${spots[0].toFixed(2)}%-${spots[spots.length-1].toFixed(2)}%) vs. Implied Forward (dashed)</text>
  `;
}

function renderScheduleTable(flows) {
  document.getElementById("schedBody").innerHTML = flows.map(cf => `
    <tr>
      <td>${cf.accrual_start} &rarr; ${cf.accrual_end}</td>
      <td>${cf.payment_date}</td>
      <td>${cf.year_fraction.toFixed(6)}</td>
      <td>${cf.coupon_amount.toFixed(4)}</td>
      <td>${cf.principal_amount.toFixed(4)}</td>
      <td><strong>${cf.total_cash_flow.toFixed(4)}</strong></td>
    </tr>
  `).join("");
}

function downloadScheduleCsv() {
  if (!latestFlows.length) return;
  const header = "accrual_start,accrual_end,payment_date,year_fraction,coupon_amount,principal_amount,total_cash_flow\n";
  const rows = latestFlows.map(c => `${c.accrual_start},${c.accrual_end},${c.payment_date},${c.year_fraction},${c.coupon_amount},${c.principal_amount},${c.total_cash_flow}`).join("\n");
  const blob = new Blob([header + rows], { type: "text/csv" });
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = `${document.getElementById("bond_id").value || "bond"}_schedule.csv`;
  a.click();
}

function drawKrdChart(krds) {
  const entries = Object.entries(krds);
  if (!entries.length) return;
  const maxV = Math.max(...entries.map(e => Math.abs(e[1])), 0.01);
  const w = 430, h = 205, pad = 26;
  const barW = (w - 2 * pad) / entries.length;
  document.getElementById("krdChart").innerHTML = entries.map(([lbl, val], i) => {
    const bh = (Math.max(val, 0) / maxV) * (h - 2 * pad);
    const x = pad + i * barW + 4;
    const y = h - pad - bh;
    return `
      <rect x="${x.toFixed(1)}" y="${y.toFixed(1)}" width="${Math.max(barW - 8, 6).toFixed(1)}" height="${bh.toFixed(1)}" fill="#10b981" rx="3" />
      <text x="${(x + barW / 2 - 4).toFixed(1)}" y="${h - 8}" fill="#94a3b8" font-size="9" text-anchor="middle">${lbl}</text>
      <text x="${(x + barW / 2 - 4).toFixed(1)}" y="${Math.max(y - 4, 12).toFixed(1)}" fill="#e2e8f0" font-size="8" text-anchor="middle">${val.toFixed(2)}</text>
    `;
  }).join("");
}

async function drawPriceYieldCurve(baseSpread) {
  const offsets = [-0.03, -0.025, -0.02, -0.015, -0.01, -0.005, 0, 0.005, 0.01, 0.015, 0.02, 0.025, 0.03];
  const pts = await Promise.all(offsets.map(async (ds) => {
    const r = await fetch("/api/v1/price", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(buildPayload(baseSpread + ds)) });
    return r.json();
  }));
  const xs = pts.map(p => p.ytm * 100);
  const ys = pts.map(p => p.clean_price);
  const minX = Math.min(...xs), maxX = Math.max(...xs);
  const minY = Math.min(...ys), maxY = Math.max(...ys);
  const pad = 26, w = 430 - 2 * pad, h = 205 - 2 * pad;
  const toSvg = (x, y) => {
    const sx = pad + ((x - minX) / Math.max(maxX - minX, 1e-6)) * w;
    const sy = pad + h - ((y - minY) / Math.max(maxY - minY, 1e-6)) * h;
    return `${sx.toFixed(1)},${sy.toFixed(1)}`;
  };
  const poly = pts.map((p, i) => toSvg(xs[i], ys[i])).join(" ");
  const mid = toSvg(xs[6], ys[6]).split(",");
  document.getElementById("pyChart").innerHTML = `
    <polyline fill="none" stroke="#38bdf8" stroke-width="2.5" points="${poly}" />
    <circle cx="${mid[0]}" cy="${mid[1]}" r="5" fill="#10b981" />
    <text x="14" y="16" fill="#94a3b8" font-size="10">Clean Price (${minY.toFixed(1)} - ${maxY.toFixed(1)}) vs YTM (${minX.toFixed(2)}% - ${maxX.toFixed(2)}%)</text>
  `;
}

function updateShock() {
  if (!latestResult) return;
  const bps = parseFloat(document.getElementById("shockSlider").value);
  document.getElementById("shockLabel").textContent = (bps >= 0 ? "+" : "") + bps + " bps";
  const dy = bps * 1e-4;
  const p0 = latestResult.dirty_price;
  const durTerm = -latestResult.modified_duration * p0 * dy;
  const convTerm = 0.5 * latestResult.convexity * p0 * dy * dy;
  document.getElementById("s_dur").textContent = durTerm.toFixed(4);
  document.getElementById("s_conv").textContent = "+" + convTerm.toFixed(4);
  document.getElementById("s_tot").textContent = (durTerm + convTerm).toFixed(4);
}

async function updateSettlementScrub() {
  const pct = parseFloat(document.getElementById("settleSlider").value) / 100.0;
  const t0 = new Date(document.getElementById("issue_date").value).getTime();
  const t1 = new Date(document.getElementById("maturity_date").value).getTime() - 86400000;
  const simDate = new Date(t0 + pct * (t1 - t0)).toISOString().slice(0, 10);
  document.getElementById("simDateLabel").textContent = simDate;
  const r = await fetch("/api/v1/schedule", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(buildPayload(null, simDate))
  });
  if (r.ok) {
    const d = await r.json();
    document.getElementById("sim_clean").textContent = d.clean_price.toFixed(4);
    document.getElementById("sim_acc").textContent = d.accrued_interest.toFixed(4);
    document.getElementById("sim_dirty").textContent = d.dirty_price.toFixed(4);
  }
}

async function runAuction() {
  const bids = JSON.parse(document.getElementById("bids_json").value);
  const issue_size = parseFloat(document.getElementById("issue_size").value);
  const payload = JSON.stringify({ bids, issue_size });
  const [aRes, cRes] = await Promise.all([
    fetch("/api/v1/demand/auction-clear", { method: "POST", headers: { "Content-Type": "application/json" }, body: payload }).then(r => r.json()),
    fetch("/api/v1/demand/clearing-price", { method: "POST", headers: { "Content-Type": "application/json" }, body: payload }).then(r => r.json())
  ]);
  document.getElementById("auctionOut").innerHTML =
    `<strong>Dutch Cut-Off:</strong> ${aRes.clearing_price.toFixed(4)} &bull; ` +
    `<strong>Bid-to-Cover:</strong> ${aRes.bid_to_cover.toFixed(2)}x &bull; ` +
    `<strong>Pro-Rata Fill:</strong> ${(aRes.marginal_allocation_ratio * 100).toFixed(1)}%<br/>` +
    `<strong>OLS Elasticity (b):</strong> ${cRes.elasticity_b.toFixed(3)} (95% CI [${cRes.ci_95_low.toFixed(2)}, ${cRes.ci_95_high.toFixed(2)}], R&sup2;=${cRes.r_squared.toFixed(4)})`;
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

  const r = await fetch("/api/v1/portfolio/ingest-csv", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ csv_text: sampleCsv })
  });
  const d = await r.json();
  document.getElementById("blotterStatus").innerHTML =
    `Priced: <strong>${d.priced_count}</strong> | Rejected: <strong>${d.rejected_count}</strong> (${d.rejected.map(x => x.bond_id + ": " + x.reason).join(", ")}) | SHA-256: <code>${d.sha256_digest.slice(0, 16)}...</code>`;
  document.getElementById("blotterBody").innerHTML = d.results.map(x => `
    <tr>
      <td><strong>${x.bond_id}</strong></td>
      <td><span class="${x.pricing_mode === "MARKET_QUOTE" ? "pill-mkt" : "pill-imp"}">${x.pricing_mode}</span></td>
      <td>${x.clean_price.toFixed(4)}</td>
      <td>${x.accrued_interest.toFixed(4)}</td>
      <td>${(x.ytm * 100).toFixed(3)}%</td>
      <td>${(x.z_spread * 10000).toFixed(1)} bps</td>
      <td>${x.modified_duration.toFixed(3)}y</td>
      <td>${x.dv01.toFixed(5)}</td>
    </tr>
  `).join("");
}

window.addEventListener("DOMContentLoaded", async () => {
  await runValuation();
  await runAuction();
  await runSampleBlotter();
  const view = new URLSearchParams(window.location.search).get("view");
  if (view === "risk") {
    document.getElementById("riskSection").scrollIntoView({ behavior: "instant" });
  } else if (view === "blotter") {
    document.getElementById("blotterSection").scrollIntoView({ behavior: "instant" });
  }
});
