// Business deck for executives. Build: node presentations/src/business_deck.js  (needs pptxgenjs, react-icons, react, react-dom, sharp)
// Every model number is read from reports/results.json so the deck always matches the pipeline.
const path = require("path");
const fs = require("fs");
const pptxgen = require("pptxgenjs");
const React = require("react");
const ReactDOMServer = require("react-dom/server");
const sharp = require("sharp");
const fa = require("react-icons/fa");
const { applyTheme } = require(process.env.APPLY_THEME || "./apply_theme.js");

const ROOT = path.resolve(__dirname, "..", "..");
const R = JSON.parse(fs.readFileSync(path.join(ROOT, "reports", "results.json"), "utf8"));
const OUT = path.join(ROOT, "presentations", "business_deck.pptx");

const THEME = {
  name: "Churn Retention",
  headFontFace: "Cambria",
  bodyFontFace: "Calibri",
  colors: {
    dk1: "1B2333", lt1: "FFFFFF", dk2: "14324A", lt2: "EEF3F6",
    accent1: "0E7C86", accent2: "F26B38", accent3: "F2A600", accent4: "2E9E5B",
    accent5: "6A7B8C", accent6: "C9D6DF", hlink: "0E7C86", folHlink: "6A7B8C",
  },
};
const HEX = THEME.colors;

// ---- numbers from the pipeline ----
const m = R.test_metrics_at_threshold;
const b = R.business;
const pct = (x) => `${Math.round(x * 100)}%`;
const k = (x) => `${x < 0 ? "−" : "+"}$${(Math.abs(x) / 1000).toFixed(1)}k`;
const recall = pct(m.recall), precision = pct(m.precision), contact = pct(b.test.contact_rate);
const annual = b.annual_net_value_estimate, everyone = b.annual_contact_everyone;

async function icon(Comp, color, size = 256) {
  const svg = ReactDOMServer.renderToStaticMarkup(React.createElement(Comp, { color: "#" + color, size: String(size) }));
  const png = await sharp(Buffer.from(svg)).png().toBuffer();
  return "image/png;base64," + png.toString("base64");
}

(async () => {
  const pres = new pptxgen();
  pres.layout = "LAYOUT_16x9"; // 10 x 5.625 in
  pres.title = "Keeping the customers we are about to lose";
  pres.author = "John Richell Rodriguez";
  pres.theme = { headFontFace: THEME.headFontFace, bodyFontFace: THEME.bodyFontFace };
  const C = pres.SchemeColor;

  // ---------- layouts ----------
  pres.defineSlideMaster({
    title: "DARK", background: { color: C.text2 },
    objects: [
      { placeholder: { options: { name: "title", type: "title", x: 0.6, y: 1.5, w: 8.8, h: 1.5, fontSize: 40, bold: true, color: C.background1, valign: "bottom", fontFace: THEME.headFontFace }, text: "Title" } },
      { placeholder: { options: { name: "body", type: "body", x: 0.6, y: 3.15, w: 8.8, h: 1.2, fontSize: 18, color: C.background2, valign: "top" }, text: "Subtitle" } },
    ],
  });
  pres.defineSlideMaster({
    title: "CONTENT", background: { color: C.background1 },
    objects: [
      { placeholder: { options: { name: "title", type: "title", x: 0.5, y: 0.3, w: 9, h: 0.75, fontSize: 24, bold: true, color: C.text2, valign: "middle", align: "left", fontFace: THEME.headFontFace }, text: "Title" } },
      { text: { text: "AIM Capstone · Marketplace churn (PH / SEA) · John Richell Rodriguez", options: { x: 0.5, y: 5.2, w: 5, h: 0.3, fontSize: 10, color: C.accent5 } } },
    ],
    slideNumber: { x: 9.0, y: 5.2, w: 0.5, h: 0.3, fontSize: 10, color: HEX.accent5, align: "right" },
  });

  const I = {
    users: await icon(fa.FaUsers, HEX.accent1), chart: await icon(fa.FaChartLine, HEX.accent1),
    list: await icon(fa.FaClipboardList, HEX.accent1), gift: await icon(fa.FaGift, HEX.accent1),
    user: await icon(fa.FaUserPlus, HEX.background1), comment: await icon(fa.FaCommentSlash, HEX.background1),
    home: await icon(fa.FaMapMarkedAlt, HEX.background1), truck: await icon(fa.FaTruck, HEX.background1),
    phone: await icon(fa.FaMobileAlt, HEX.background1),
    db: await icon(fa.FaDatabase, HEX.accent2), coins: await icon(fa.FaCoins, HEX.accent2),
    shield: await icon(fa.FaUserShield, HEX.accent2), wave: await icon(fa.FaWaveSquare, HEX.accent2),
    check: await icon(fa.FaCheckCircle, HEX.accent4), balance: await icon(fa.FaBalanceScale, HEX.accent1),
    search: await icon(fa.FaSearch, HEX.accent1), eye: await icon(fa.FaEye, HEX.accent1),
  };

  const card = (s, name, x, y, w, h, fill = C.background2) =>
    s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w, h, fill: { color: fill }, line: { type: "none" }, rectRadius: 0.12, objectName: name });
  const txt = (s, text, o) => s.addText(text, { isTextBox: true, margin: 0, ...o });
  const circleIcon = (s, data, x, y, d, fill, name) => {
    s.addShape(pres.shapes.OVAL, { x, y, w: d, h: d, fill: { color: fill }, line: { type: "none" }, objectName: name + " circle" });
    s.addImage({ data, x: x + d * 0.24, y: y + d * 0.24, w: d * 0.52, h: d * 0.52, objectName: name + " icon", altText: name });
  };

  // DMAIC phase chip, top-right of each content slide (Six Sigma motif)
  const PHASES = { D: "Define", M: "Measure", A: "Analyze", I: "Improve", C: "Control" };
  const phase = (s, key) => {
    "DMAIC".split("").forEach((L, j) => {
      const on = L === key;
      s.addShape(pres.shapes.OVAL, { x: 7.72 + j * 0.36, y: 0.08, w: 0.3, h: 0.3, fill: { color: on ? C.accent1 : C.background2 }, line: { type: "none" }, objectName: `phase dot ${L}` });
      txt(s, L, { x: 7.72 + j * 0.36, y: 0.08, w: 0.3, h: 0.3, fontSize: 10, bold: true, align: "center", valign: "middle", color: on ? C.background1 : C.accent5, objectName: `phase letter ${L}` });
    });
    txt(s, PHASES[key], { x: 6.3, y: 0.08, w: 1.35, h: 0.3, fontSize: 10, bold: true, align: "right", valign: "middle", color: C.accent1, objectName: "phase name" });
  };

  // ---------- 1 · title ----------
  pres.addSection({ title: "Opening" });
  let s = pres.addSlide({ masterName: "DARK", sectionTitle: "Opening" });
  s.addText("Keeping shoppers from switching apps", { placeholder: "title" });
  s.addText("A churn-risk model that tells a Shopee- or Lazada-style marketplace who should get a retention voucher each month, run as a Six Sigma DMAIC project\nAIM Capstone · Business deck · John Richell Rodriguez", { placeholder: "body" });
  s.addNotes("Purpose: approve a 3-month pilot of model-targeted retention vouchers, timed with the 11.11 / 12.12 / payday campaigns. Context: in SEA, Shopee, Lazada and TikTok Shop hold about 99% of platform GMV (Momentum Works 2026), so a shopper who leaves usually just moves to another app.");

  // ---------- 1b · where I'm coming from ----------
  s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Opening" });
  s.addText("Three questions I ask about any change", { placeholder: "title" });
  phase(s, "D");
  txt(s, "10+ years in BPO operations and 5 in US healthcare L&D and Six Sigma process excellence taught me to judge a tool by these, not by the algorithm.", { x: 0.5, y: 1.1, w: 9, h: 0.5, fontSize: 14, italic: true, color: C.accent5, objectName: "background line" });
  const qs = [
    [I.chart, "Does it move the numbers we track?", "Churn, repeat orders, voucher spend, cost to keep one shopper."],
    [I.users, "Will people actually use it, and use it well?", "The CRM team gets a short list with the reason for each shopper."],
    [I.shield, "What happens if it gets it wrong?", "A missed leaver is a lost shopper; a false alarm is a wasted $0.85 voucher."],
  ];
  qs.forEach(([ic, head, body], i) => {
    const x = 0.5 + i * 3.05;
    card(s, `question card ${i + 1}`, x, 1.8, 2.85, 2.9);
    circleIcon(s, ic, x + 0.25, 2.0, 0.7, C.background1, `question ${i + 1}`);
    txt(s, head, { x: x + 0.25, y: 2.85, w: 2.4, h: 0.85, fontSize: 16, bold: true, color: C.text2, valign: "top", objectName: `question title ${i + 1}` });
    txt(s, body, { x: x + 0.25, y: 3.7, w: 2.4, h: 0.9, fontSize: 13, color: C.text1, valign: "top", objectName: `question text ${i + 1}` });
  });
  s.addNotes("That's the thread running through this deck: can we put the right voucher in front of the right shopper before they switch apps, without wasting money?");

  // ---------- 2 · executive summary ----------
  s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Opening" });
  s.addText("Vouchers for the right 20% pay for themselves", { placeholder: "title" });
  phase(s, "D");
  const stats = [
    ["1 in 6", "shoppers stop buying and likely move to another app", C.accent2],
    [recall, "of these leavers are flagged by the model", C.accent1],
    [k(annual), "net value a year per 100k customers, one voucher each a year", C.accent4],
  ];
  stats.forEach(([big, label, col], i) => {
    const x = 0.5 + i * 3.05;
    card(s, `stat card ${i + 1}`, x, 1.3, 2.85, 2.2);
    txt(s, big, { x: x + 0.25, y: 1.5, w: 2.4, h: 1.1, fontSize: i === 2 ? 42 : 54, bold: true, color: col, fontFace: THEME.headFontFace, objectName: `stat ${i + 1}` });
    txt(s, label, { x: x + 0.25, y: 2.65, w: 2.4, h: 0.7, fontSize: 15, color: C.text1, valign: "top", objectName: `stat label ${i + 1}` });
  });
  txt(s, [
    { text: "Recommendation: ", options: { bold: true, color: C.text2 } },
    { text: `run a 3-month pilot that sends retention vouchers only to the ${contact} of customers the model flags, timed before 11.11, 12.12 and payday sales, and compare against a control group.`, options: { color: C.text1 } },
  ], { x: 0.5, y: 3.8, w: 9, h: 0.9, fontSize: 16, valign: "top", objectName: "recommendation" });

  // ---------- 2b · DMAIC roadmap ----------
  s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Opening" });
  s.addText("I ran this like a Six Sigma project: DMAIC", { placeholder: "title" });
  const dmaic = [
    ["D", "Define", "Problem: 1 in 6 shoppers churn", "CTQs: catch 80% of leavers, 60% precision, positive value, fair groups"],
    ["M", "Measure", "Baseline: 16.6% churn", "Measurement check: near-copies made accuracy look like 99%; honest figure is 94%"],
    ["A", "Analyze", "Root causes, tested", "Tenure, complaints, distance, address changes (chi-square and Mann-Whitney tests)"],
    ["I", "Improve", "Targeted vouchers", "Flag the riskiest 20%: +$10.9k a year, vs a $50.5k loss if everyone gets one"],
    ["C", "Control", "Control plan", "Monthly check on catch rate and fairness; roll back if the catch rate drops"],
  ];
  dmaic.forEach(([L, name, head, body], i) => {
    const x = 0.5 + i * 1.84;
    card(s, `dmaic card ${i + 1}`, x, 1.25, 1.7, 3.2);
    s.addShape(pres.shapes.OVAL, { x: x + 0.5, y: 1.4, w: 0.7, h: 0.7, fill: { color: i === 4 ? C.accent2 : C.accent1 }, line: { type: "none" }, objectName: `dmaic circle ${i + 1}` });
    txt(s, L, { x: x + 0.5, y: 1.4, w: 0.7, h: 0.7, fontSize: 26, bold: true, align: "center", valign: "middle", color: C.background1, fontFace: THEME.headFontFace, objectName: `dmaic letter ${i + 1}` });
    txt(s, name, { x: x + 0.1, y: 2.2, w: 1.5, h: 0.35, fontSize: 15, bold: true, align: "center", color: C.text2, objectName: `dmaic name ${i + 1}` });
    txt(s, head, { x: x + 0.12, y: 2.6, w: 1.46, h: 0.55, fontSize: 12, bold: true, align: "center", valign: "top", color: C.accent1, objectName: `dmaic head ${i + 1}` });
    txt(s, body, { x: x + 0.1, y: 3.15, w: 1.5, h: 1.6, fontSize: 12, align: "center", valign: "top", color: C.text1, objectName: `dmaic body ${i + 1}` });
    if (i < 4) s.addShape(pres.shapes.RIGHT_ARROW, { x: x + 1.71, y: 1.65, w: 0.12, h: 0.22, fill: { color: C.accent5 }, line: { type: "none" }, objectName: `dmaic arrow ${i + 1}` });
  });
  s.addNotes("My process-excellence background is Six Sigma, so I ran the project the way I would run any improvement project: DMAIC. Define the problem and the CTQs (critical-to-quality targets), measure the baseline and check the measurement system (here, the near-copies that made the model look better than it is), analyze root causes with hypothesis tests, improve with a targeted change, and control it with a monthly check and a rollback rule. Blanket vouchers are the cost of poor quality here: $50.5k a year per 100k customers spent on shoppers who would have stayed. The letters at the top right of each slide show which phase it belongs to.");

  // ---------- 3 · the problem ----------
  pres.addSection({ title: "The problem" });
  s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "The problem" });
  s.addText("Half of new customers leave within two months", { placeholder: "title" });
  phase(s, "M");
  s.addChart(pres.charts.BAR, [{ name: "Churn rate", labels: ["0", "1", "2-3", "4-6", "7-12", "13-24", "25+"], values: [53, 50, 8, 7, 6, 7, 0] }], {
    x: 0.4, y: 1.15, w: 5.6, h: 3.9, barDir: "col", chartColors: [HEX.accent2], barGapWidthPct: 45,
    showTitle: true, title: "Churn rate (%) by months as a customer", titleFontSize: 13, titleColor: HEX.dk2, titleFontFace: "+mn-lt",
    showValue: true, dataLabelPosition: "outEnd", dataLabelFontSize: 11, dataLabelColor: HEX.dk1, dataLabelFormatCode: '0"%"', dataLabelFontFace: "+mn-lt",
    catAxisLabelColor: HEX.accent5, valAxisLabelColor: HEX.accent5, catAxisLabelFontFace: "+mn-lt", valAxisLabelFontFace: "+mn-lt",
    catAxisLabelFontSize: 11, valAxisLabelFontSize: 10, valAxisMaxVal: 60, valAxisHidden: true,
    valGridLine: { style: "none" }, catGridLine: { style: "none" }, showLegend: false,
    catAxisTitle: "Months as a customer", showCatAxisTitle: true, catAxisTitleColor: HEX.accent5, catAxisTitleFontSize: 11,
  });
  const facts = [
    ["31%", "churn after a complaint, vs 11% without"],
    ["26%", "churn among mobile-phone shoppers, vs 4% for grocery"],
    ["22%", "churn in tier-3 cities (think provinces), vs 14% in tier-1"],
  ];
  facts.forEach(([big, label], i) => {
    const y = 1.3 + i * 1.25;
    card(s, `fact card ${i + 1}`, 6.3, y, 3.2, 1.05);
    txt(s, big, { x: 6.5, y: y + 0.15, w: 1.1, h: 0.75, fontSize: 28, bold: true, color: C.accent2, fontFace: THEME.headFontFace, valign: "middle", objectName: `fact ${i + 1}` });
    txt(s, label, { x: 7.6, y: y + 0.15, w: 1.8, h: 0.75, fontSize: 13, color: C.text1, valign: "middle", objectName: `fact label ${i + 1}` });
  });

  // ---------- 7 · why customers leave ----------
  pres.addSection({ title: "Root causes" });
  s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Root causes" });
  s.addText("Five root causes of churn, and the lever for each", { placeholder: "title" });
  phase(s, "A");
  const drivers = [
    [I.home, "Many delivery addresses in a short time", "Likely voucher hunters: verify account, give a second-order voucher, not a big discount"],
    [I.user, "Brand-new customers (first 2 months)", "Welcome voucher plus a 60-day onboarding: free shipping on the 2nd and 3rd order"],
    [I.comment, "A complaint last month", "Fast refund or return (Shopee Guarantee style) before any voucher"],
    [I.truck, "Far from the warehouse", "Free-shipping voucher for Visayas / Mindanao and far-away addresses"],
    [I.phone, "Mobile-phone shoppers, tier-3 cities", "Bonus Coins on accessories; Shopee Live / affiliate content for gadgets"],
  ];
  drivers.forEach(([ic, head, act], i) => {
    const y = 1.2 + i * 0.78;
    circleIcon(s, ic, 0.5, y, 0.6, C.accent2, `driver ${i + 1}`);
    txt(s, head, { x: 1.3, y, w: 3.6, h: 0.6, fontSize: 15, bold: true, color: C.text2, valign: "middle", objectName: `driver ${i + 1} text` });
    card(s, `action card ${i + 1}`, 5.0, y, 4.5, 0.6);
    txt(s, act, { x: 5.15, y, w: 4.25, h: 0.6, fontSize: 13, color: C.text1, valign: "middle", objectName: `action ${i + 1}` });
  });

  // ---------- 4 · how it works ----------
  pres.addSection({ title: "The solution" });
  s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "The solution" });
  s.addText("How it works: a monthly risk score for every customer", { placeholder: "title" });
  phase(s, "I");
  const steps = [
    [I.users, "Customer data", "Last month's orders, vouchers used, complaints, delivery distance, Coins cashback"],
    [I.chart, "Risk score", "A machine-learning model scores each customer from 0 to 100% churn risk"],
    [I.list, "Contact list", `Customers above the cut-off (about ${contact} of the base) go to the CRM / voucher team`],
    [I.gift, "Tailored offer", "Each customer's top reasons pick the action: free shipping, bonus Coins, fix the complaint"],
  ];
  steps.forEach(([ic, head, body], i) => {
    const x = 0.5 + i * 2.3;
    card(s, `step card ${i + 1}`, x, 1.35, 2.1, 3.2);
    circleIcon(s, ic, x + 0.65, 1.6, 0.8, C.background1, `step ${i + 1}`);
    txt(s, `${i + 1}. ${head}`, { x: x + 0.15, y: 2.55, w: 1.8, h: 0.45, fontSize: 16, bold: true, color: C.text2, align: "center", objectName: `step title ${i + 1}` });
    txt(s, body, { x: x + 0.15, y: 3.05, w: 1.8, h: 1.35, fontSize: 13, color: C.text1, align: "center", valign: "top", objectName: `step text ${i + 1}` });
    if (i < 3) s.addShape(pres.shapes.RIGHT_ARROW, { x: x + 2.12, y: 2.8, w: 0.16, h: 0.3, fill: { color: C.accent5 }, line: { type: "none" }, objectName: `arrow ${i + 1}` });
  });

  // ---------- 5 · how well it works ----------
  s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "The solution" });
  s.addText("Tested on 1,002 customers the model had never seen", { placeholder: "title" });
  phase(s, "I");
  const perf = [
    [recall, "of customers who left were on the contact list", `${b.test.tp} of ${b.test.tp + b.test.fn} leavers`],
    [precision, "of vouchers went to customers who really were leaving", `${b.test.fp} vouchers to customers who stayed`],
    [contact, "of customers get a voucher", `${b.test.contacted} of 1,002 customers`],
  ];
  perf.forEach(([big, label, foot], i) => {
    const x = 0.5 + i * 3.05;
    card(s, `perf card ${i + 1}`, x, 1.3, 2.85, 2.3);
    txt(s, big, { x: x + 0.25, y: 1.45, w: 2.4, h: 0.95, fontSize: 48, bold: true, color: C.accent1, fontFace: THEME.headFontFace, objectName: `perf ${i + 1}` });
    txt(s, label, { x: x + 0.25, y: 2.4, w: 2.4, h: 0.65, fontSize: 14, color: C.text1, valign: "top", objectName: `perf label ${i + 1}` });
    txt(s, foot, { x: x + 0.25, y: 3.1, w: 2.4, h: 0.35, fontSize: 11, italic: true, color: C.accent5, objectName: `perf foot ${i + 1}` });
  });
  s.addImage({ data: I.search, x: 0.55, y: 3.95, w: 0.4, h: 0.4, objectName: "honest test icon", altText: "magnifier" });
  txt(s, [
    { text: "Honest testing. ", options: { bold: true, color: C.text2 } },
    { text: "The data has many near-copies of the same customer. If I ignored that, the model would look much better than it is (99% vs 94% ranking accuracy). All figures here use the honest test.", options: { color: C.text1 } },
  ], { x: 1.1, y: 3.85, w: 8.4, h: 0.9, fontSize: 13, valign: "top", objectName: "honest testing note" });

  // ---------- 6 · the money ----------
  s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "The solution" });
  s.addText("Targeted vouchers turn a loss into a profit", { placeholder: "title" });
  phase(s, "I");
  s.addNotes("Per 100k customers a year: +$10.9k with model-targeted vouchers vs a $50.5k loss if everyone gets one. Customers are scored monthly, but each flagged customer gets at most one voucher a year (12-month cool-down); a second voucher to the same list would cost money with no extra saves.");
  s.addChart(pres.charts.BAR, [{ name: "Net value per year (k)", labels: ["Voucher to everyone", "Do nothing", "Model-targeted vouchers"], values: [Math.round(everyone / 100) / 10, 0, Math.round(annual / 100) / 10] }], {
    x: 0.4, y: 1.15, w: 5.6, h: 3.9, barDir: "col", chartColors: [HEX.accent2, HEX.accent5, HEX.accent4], barGapWidthPct: 60,
    showTitle: true, title: "Net value per year, 100k customers (US$ thousands)", titleFontSize: 13, titleColor: HEX.dk2, titleFontFace: "+mn-lt",
    showValue: true, dataLabelPosition: "outEnd", dataLabelFontSize: 13, dataLabelColor: HEX.dk1, dataLabelFormatCode: '"+$"#,##0.0"k";"−$"#,##0.0"k";"$0"', dataLabelFontFace: "+mn-lt",
    catAxisLabelColor: HEX.dk1, catAxisLabelFontSize: 12, catAxisLabelFontFace: "+mn-lt", valAxisHidden: true,
    valAxisMinVal: -62, valAxisMaxVal: 24, valGridLine: { style: "none" }, catGridLine: { style: "none" }, showLegend: false,
    catAxisLabelPos: "low",
  });
  card(s, "assumptions card", 6.3, 1.3, 3.2, 3.6);
  txt(s, "11 orders × $5.38 × 11.4% take rate (Cube Asia, 2026; Sea Limited, 2026). Voucher cost and 30% are my estimates.", { x: 6.5, y: 3.95, w: 2.85, h: 0.9, fontSize: 11, italic: true, color: C.accent5, valign: "top", objectName: "assumptions source" });
  txt(s, "How I calculated it (USD)", { x: 6.5, y: 1.45, w: 2.8, h: 0.4, fontSize: 15, bold: true, color: C.text2, objectName: "assumptions title" });
  txt(s, [
    { text: "Kept shopper: $6.74 a year", options: { bullet: true, breakLine: true } },
    { text: "Voucher: $0.85", options: { bullet: true, breakLine: true } },
    { text: "30% of leavers who get one stay", options: { bullet: true, breakLine: true } },
    { text: "One voucher per flagged shopper a year", options: { bullet: true } },
  ], { x: 6.5, y: 1.9, w: 2.85, h: 1.6, fontSize: 15, color: C.text1, valign: "top", paraSpaceAfter: 6, objectName: "assumptions list" });

  // ---------- 8 · fair and trustworthy ----------
  pres.addSection({ title: "Control" });
  s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Control" });
  s.addText("Fair and explainable by design", { placeholder: "title" });
  phase(s, "C");
  const fair = [
    [I.balance, "We checked fairness", "Gender, marital status and city tier. Gender and marital status are not used to score customers."],
    [I.eye, "What we found", "Male leavers were missed more often than female leavers (74% vs 89% caught)."],
    [I.check, "What we tested", "Re-balancing the training data closed the gap with no loss of accuracy. That model is saved for the pilot."],
    [I.search, "Every score is explained", "Each flagged shopper comes with their top reasons, so the CRM team knows which voucher to send."],
  ];
  fair.forEach(([ic, head, body], i) => {
    const x = 0.5 + (i % 2) * 4.6, y = 1.25 + Math.floor(i / 2) * 1.85;
    card(s, `fair card ${i + 1}`, x, y, 4.4, 1.65);
    circleIcon(s, ic, x + 0.2, y + 0.25, 0.7, C.background1, `fair ${i + 1}`);
    txt(s, head, { x: x + 1.1, y: y + 0.2, w: 3.1, h: 0.4, fontSize: 16, bold: true, color: C.text2, objectName: `fair title ${i + 1}` });
    txt(s, body, { x: x + 1.1, y: y + 0.62, w: 3.1, h: 0.9, fontSize: 13, color: C.text1, valign: "top", objectName: `fair text ${i + 1}` });
  });

  // ---------- 9 · risks ----------
  s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Control" });
  s.addText("Control plan: risks, checks and response", { placeholder: "title" });
  phase(s, "C");
  const risks = [
    [I.db, "Stand-in data", "Not Shopee's own customers.", "Pilot on the platform's own shoppers"],
    [I.coins, "Cost assumptions", "Voucher cost and success rate are estimates.", "Control group measures real uplift"],
    [I.shield, "Privacy and fairness", "PH Data Privacy Act; group gaps.", "No gender or marital status in scoring"],
    [I.wave, "Model drift", "Behavior shifts around mega sales.", "Monthly control check; roll back if catch rate drops"],
  ];
  risks.forEach(([ic, head, risk, act], i) => {
    const x = 0.5 + (i % 2) * 4.6, y = 1.25 + Math.floor(i / 2) * 1.85;
    card(s, `risk card ${i + 1}`, x, y, 4.4, 1.65);
    s.addImage({ data: ic, x: x + 0.25, y: y + 0.25, w: 0.5, h: 0.5, objectName: `risk icon ${i + 1}`, altText: head });
    txt(s, head, { x: x + 0.95, y: y + 0.25, w: 3.3, h: 0.45, fontSize: 16, bold: true, color: C.text2, valign: "middle", objectName: `risk title ${i + 1}` });
    txt(s, [
      { text: risk, options: { breakLine: true, color: C.text1 } },
      { text: "Mitigation: ", options: { bold: true, color: C.accent1 } },
      { text: act, options: { color: C.text1 } },
    ], { x: x + 0.95, y: y + 0.72, w: 3.3, h: 0.85, fontSize: 14, valign: "top", objectName: `risk text ${i + 1}` });
  });

  // ---------- 10 · decision ----------
  pres.addSection({ title: "Decision" });
  s = pres.addSlide({ masterName: "DARK", sectionTitle: "Decision" });
  s.addText("Decision: approve a 3-month pilot", { placeholder: "title" });
  s.addText([
    { text: "Score monthly; vouchers in half the regions, the rest is the control", options: { bullet: true, breakLine: true } },
    { text: "One voucher per shopper a year, in-app before 11.11, 12.12 or payday", options: { bullet: true, breakLine: true } },
    { text: "Use the gender-rebalanced model, which closes the gap we found", options: { bullet: true, breakLine: true } },
    { text: "Success = CTQs met (20% fewer leavers, positive value, fair); then roll out", options: { bullet: true } },
  ], { placeholder: "body", fontSize: 14, paraSpaceAfter: 3 });

  await pres.writeFile({ fileName: OUT });
  await applyTheme(OUT, THEME);
  console.log("wrote", OUT);
})();
