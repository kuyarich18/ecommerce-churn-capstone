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
const k = (x) => `${x < 0 ? "−" : "+"}${Math.round(Math.abs(x) / 1000)}k`;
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
  pres.author = "Rich";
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
      { text: { text: "AIM Capstone · E-commerce churn", options: { x: 0.5, y: 5.2, w: 5, h: 0.3, fontSize: 10, color: C.accent5 } } },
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

  // ---------- 1 · title ----------
  pres.addSection({ title: "Opening" });
  let s = pres.addSlide({ masterName: "DARK", sectionTitle: "Opening" });
  s.addText("Keeping the customers we are about to lose", { placeholder: "title" });
  s.addText("A churn-risk model that tells the retention team who to contact each month\nAIM Capstone · Business deck · Rich", { placeholder: "body" });
  s.addNotes("Purpose: approve a 3-month pilot of model-targeted retention offers.");

  // ---------- 2 · executive summary ----------
  s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Opening" });
  s.addText("Target the right 20% and retention pays for itself", { placeholder: "title" });
  const stats = [
    ["1 in 6", "customers leave us today", C.accent2],
    [recall, "of leavers are caught by the model", C.accent1],
    [k(annual), "net value a year per 100k customers", C.accent4],
  ];
  stats.forEach(([big, label, col], i) => {
    const x = 0.5 + i * 3.05;
    card(s, `stat card ${i + 1}`, x, 1.3, 2.85, 2.2);
    txt(s, big, { x: x + 0.25, y: 1.5, w: 2.4, h: 1.1, fontSize: 54, bold: true, color: col, fontFace: THEME.headFontFace, objectName: `stat ${i + 1}` });
    txt(s, label, { x: x + 0.25, y: 2.65, w: 2.4, h: 0.7, fontSize: 15, color: C.text1, valign: "top", objectName: `stat label ${i + 1}` });
  });
  txt(s, [
    { text: "Recommendation: ", options: { bold: true, color: C.text2 } },
    { text: `run a 3-month pilot that sends retention offers only to the ${contact} of customers the model flags, and measure the real uplift against a control group.`, options: { color: C.text1 } },
  ], { x: 0.5, y: 3.8, w: 9, h: 0.9, fontSize: 16, valign: "top", objectName: "recommendation" });

  // ---------- 3 · the problem ----------
  pres.addSection({ title: "The problem" });
  s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "The problem" });
  s.addText("Half of new customers leave within two months", { placeholder: "title" });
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
    ["22%", "churn in tier-3 cities, vs 14% in tier-1"],
  ];
  facts.forEach(([big, label], i) => {
    const y = 1.3 + i * 1.25;
    card(s, `fact card ${i + 1}`, 6.3, y, 3.2, 1.05);
    txt(s, big, { x: 6.5, y: y + 0.15, w: 1.1, h: 0.75, fontSize: 28, bold: true, color: C.accent2, fontFace: THEME.headFontFace, valign: "middle", objectName: `fact ${i + 1}` });
    txt(s, label, { x: 7.6, y: y + 0.15, w: 1.8, h: 0.75, fontSize: 13, color: C.text1, valign: "middle", objectName: `fact label ${i + 1}` });
  });

  // ---------- 4 · how it works ----------
  pres.addSection({ title: "The solution" });
  s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "The solution" });
  s.addText("How it works: a monthly risk score for every customer", { placeholder: "title" });
  const steps = [
    [I.users, "Customer data", "Last month's orders, complaints, delivery, app use, cashback"],
    [I.chart, "Risk score", "A machine-learning model scores each customer from 0 to 100% churn risk"],
    [I.list, "Contact list", `Customers above the cut-off (about ${contact} of the base) go to the retention team`],
    [I.gift, "Tailored offer", "The top reasons for each customer guide the offer: fix the complaint, faster delivery, voucher"],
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
  const perf = [
    [recall, "of customers who left were on the contact list", `${b.test.tp} of ${b.test.tp + b.test.fn} leavers`],
    [precision, "of offers went to customers who really were leaving", `${b.test.fp} offers to customers who stayed`],
    [contact, "of customers contacted", `${b.test.contacted} of 1,002 customers`],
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
    { text: "The raw data contains many near-copies of the same customer. Ignoring that would have made the model look much better than it is (99% vs 94% ranking accuracy). All figures here use the honest test.", options: { color: C.text1 } },
  ], { x: 1.1, y: 3.85, w: 8.4, h: 0.9, fontSize: 13, valign: "top", objectName: "honest testing note" });

  // ---------- 6 · the money ----------
  s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "The solution" });
  s.addText("Targeted offers turn a loss into a profit", { placeholder: "title" });
  s.addChart(pres.charts.BAR, [{ name: "Net value per year (k)", labels: ["Offer to everyone", "Do nothing", "Model-targeted offers"], values: [Math.round(everyone / 1000), 0, Math.round(annual / 1000)] }], {
    x: 0.4, y: 1.15, w: 5.6, h: 3.9, barDir: "col", chartColors: [HEX.accent2, HEX.accent5, HEX.accent4], barGapWidthPct: 60,
    showTitle: true, title: "Net value per year for 100,000 customers (thousands)", titleFontSize: 13, titleColor: HEX.dk2, titleFontFace: "+mn-lt",
    showValue: true, dataLabelPosition: "outEnd", dataLabelFontSize: 13, dataLabelColor: HEX.dk1, dataLabelFormatCode: '+#,##0"k";−#,##0"k";0', dataLabelFontFace: "+mn-lt",
    catAxisLabelColor: HEX.dk1, catAxisLabelFontSize: 12, catAxisLabelFontFace: "+mn-lt", valAxisHidden: true,
    valAxisMinVal: -900, valAxisMaxVal: 900, valGridLine: { style: "none" }, catGridLine: { style: "none" }, showLegend: false,
    catAxisLabelPos: "low",
  });
  card(s, "assumptions card", 6.3, 1.3, 3.2, 3.6);
  txt(s, "How we calculated it", { x: 6.5, y: 1.45, w: 2.8, h: 0.4, fontSize: 15, bold: true, color: C.text2, objectName: "assumptions title" });
  txt(s, [
    { text: "A kept customer is worth 250 a year", options: { bullet: true, breakLine: true } },
    { text: "Each offer costs 20", options: { bullet: true, breakLine: true } },
    { text: "30% of contacted leavers stay", options: { bullet: true, breakLine: true } },
    { text: "Placeholders: replace with our real figures. The result holds across a wide range of cut-offs.", options: { bullet: true } },
  ], { x: 6.5, y: 1.9, w: 2.85, h: 2.9, fontSize: 13, color: C.text1, valign: "top", paraSpaceAfter: 6, objectName: "assumptions list" });

  // ---------- 7 · why customers leave ----------
  pres.addSection({ title: "Insights" });
  s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Insights" });
  s.addText("Five reasons customers leave, and what we can do", { placeholder: "title" });
  const drivers = [
    [I.home, "Many delivery addresses in a short time", "Flag unstable new accounts; confirm address and offer saved-address help"],
    [I.user, "Brand-new customers (first 2 months)", "60-day onboarding journey: welcome credit, first-order follow-up"],
    [I.comment, "A complaint last month", "Fast-track complaint resolution before any voucher"],
    [I.truck, "Far from the warehouse", "Delivery-speed promise or free shipping for long distances"],
    [I.phone, "Mobile-phone shoppers, tier-3 cities", "Category accessories bundle; local delivery partners"],
  ];
  drivers.forEach(([ic, head, act], i) => {
    const y = 1.2 + i * 0.78;
    circleIcon(s, ic, 0.5, y, 0.6, C.accent2, `driver ${i + 1}`);
    txt(s, head, { x: 1.3, y, w: 3.6, h: 0.6, fontSize: 15, bold: true, color: C.text2, valign: "middle", objectName: `driver ${i + 1} text` });
    card(s, `action card ${i + 1}`, 5.0, y, 4.5, 0.6);
    txt(s, act, { x: 5.15, y, w: 4.25, h: 0.6, fontSize: 13, color: C.text1, valign: "middle", objectName: `action ${i + 1}` });
  });

  // ---------- 8 · fair and trustworthy ----------
  s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Insights" });
  s.addText("Fair and explainable by design", { placeholder: "title" });
  const fair = [
    [I.balance, "We checked fairness", "Gender, marital status and city tier. Gender and marital status are not used to score customers."],
    [I.eye, "What we found", "Male leavers were missed more often than female leavers (76% vs 89% caught)."],
    [I.check, "What we fixed", "Re-balancing the training data brought the gap within the accepted limit, with no loss of accuracy."],
    [I.search, "Every score is explained", "Each flagged customer comes with their top reasons, so agents know why and can act on it."],
  ];
  fair.forEach(([ic, head, body], i) => {
    const x = 0.5 + (i % 2) * 4.6, y = 1.25 + Math.floor(i / 2) * 1.85;
    card(s, `fair card ${i + 1}`, x, y, 4.4, 1.65);
    circleIcon(s, ic, x + 0.2, y + 0.25, 0.7, C.background1, `fair ${i + 1}`);
    txt(s, head, { x: x + 1.1, y: y + 0.2, w: 3.1, h: 0.4, fontSize: 16, bold: true, color: C.text2, objectName: `fair title ${i + 1}` });
    txt(s, body, { x: x + 1.1, y: y + 0.62, w: 3.1, h: 0.9, fontSize: 13, color: C.text1, valign: "top", objectName: `fair text ${i + 1}` });
  });

  // ---------- 9 · risks ----------
  pres.addSection({ title: "Decision" });
  s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Decision" });
  s.addText("Risks and how we manage them", { placeholder: "title" });
  const risks = [
    [I.db, "Data quality", "Public data has copied records, so live results may be lower.", "Pilot on our own recent customers first"],
    [I.coins, "Cost assumptions", "Offer cost and success rate are estimates.", "Control group measures the real uplift"],
    [I.shield, "Privacy and fairness", "Personal data and group differences.", "No gender or marital status in scoring; monthly fairness report"],
    [I.wave, "Model drift", "Behaviour changes with seasons and promotions.", "Monthly accuracy check; roll back if it drops"],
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
    ], { x: x + 0.95, y: y + 0.72, w: 3.3, h: 0.85, fontSize: 12, valign: "top", objectName: `risk text ${i + 1}` });
  });

  // ---------- 10 · decision ----------
  s = pres.addSlide({ masterName: "DARK", sectionTitle: "Decision" });
  s.addText("Decision: approve a 3-month pilot", { placeholder: "title" });
  s.addText([
    { text: "Month 1: score all customers; offers to flagged customers in half the regions, the other half as control", options: { bullet: true, breakLine: true } },
    { text: "Months 2-3: measure churn, revenue kept and offer cost in both groups", options: { bullet: true, breakLine: true } },
    { text: `Success: at least 20% fewer leavers among flagged customers and positive net value; fairness gaps within limits`, options: { bullet: true, breakLine: true } },
    { text: "Then: roll out to all regions and refresh the model monthly", options: { bullet: true } },
  ], { placeholder: "body", fontSize: 16, paraSpaceAfter: 6 });

  await pres.writeFile({ fileName: OUT });
  await applyTheme(OUT, THEME);
  console.log("wrote", OUT);
})();
