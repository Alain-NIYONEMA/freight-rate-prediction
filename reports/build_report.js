const fs = require("fs");
const path = require("path");
const {
  Document, Packer, Paragraph, TextRun, ImageRun, Table, TableRow, TableCell,
  WidthType, ShadingType, AlignmentType, HeadingLevel, LevelFormat, BorderStyle,
} = require("docx");

const dir = __dirname;
const fig = (name) => path.join(dir, "figures", name);
const FONT = "Arial";

const p = (text, opts = {}) =>
  new Paragraph({ spacing: { after: 120, line: 276 }, ...opts, children: Array.isArray(text) ? text : [new TextRun(text)] });
const b = (text) => new TextRun({ text, bold: true });
const t = (text) => new TextRun(text);
const h1 = (text) => new Paragraph({ heading: HeadingLevel.HEADING_1, children: [new TextRun(text)] });
const h2 = (text) => new Paragraph({ heading: HeadingLevel.HEADING_2, children: [new TextRun(text)] });
const bullet = (runs) =>
  new Paragraph({ numbering: { reference: "bullets", level: 0 }, spacing: { after: 80, line: 276 }, children: Array.isArray(runs) ? runs : [t(runs)] });

function image(file, widthPx, heightPx) {
  return new Paragraph({
    alignment: AlignmentType.CENTER,
    spacing: { before: 120, after: 160 },
    children: [new ImageRun({ type: "png", data: fs.readFileSync(file), transformation: { width: widthPx, height: heightPx } })],
  });
}

const border = { style: BorderStyle.SINGLE, size: 4, color: "C8C8C8" };
const borders = { top: border, bottom: border, left: border, right: border };

function table(header, rows, widths, leftCols = [0]) {
  const total = widths.reduce((a, c) => a + c, 0);
  const cell = (text, i, head) =>
    new TableCell({
      width: { size: widths[i], type: WidthType.DXA },
      borders,
      shading: head ? { fill: "E8F0FB", type: ShadingType.CLEAR, color: "auto" } : undefined,
      margins: { top: 60, bottom: 60, left: 100, right: 100 },
      children: [new Paragraph({ alignment: leftCols.includes(i) ? AlignmentType.LEFT : AlignmentType.RIGHT,
        children: [new TextRun({ text, bold: head, size: 19 })] })],
    });
  return new Table({
    width: { size: total, type: WidthType.DXA },
    columnWidths: widths,
    rows: [
      new TableRow({ tableHeader: true, children: header.map((h, i) => cell(h, i, true)) }),
      ...rows.map((r) => new TableRow({ children: r.map((c, i) => cell(c, i, false)) })),
    ],
  });
}

const children = [
  new Paragraph({ heading: HeadingLevel.TITLE, children: [new TextRun("Freight Rate Prediction")] }),
  p([new TextRun({ text: "Machine Learning Engineer assessment, Alain Lambert Niyonema, December 2026", color: "555555" })]),

  h1("Summary"),
  p("My model predicts posted rates with a mean absolute error of $45–65 (1.8–2.8%) on the two months after each training cut-off. A simple $/mile baseline scores $154–175 (8–9%) on the same months. The final model is a LightGBM ensemble on log(rate). Before training it, I removed corrupted labels and a slow time drift. I predicted all 12,000 validation loads and the 31 December rows, and both files pass the provided score.py."),

  h1("1. What the data looks like"),
  p("The labeled data has 48,000 loads from 1 Jan to 31 Oct 2025. They cover 64 cities, 4,014 lanes and three equipment types: Dry Van 57%, Reefer 25% and Flatbed 18%."),
  p("The first thing I checked was the dates, and it changed how I approached everything else. The 12,000 loads I have to predict are dated 1 Nov to 31 Dec 2025, all after the training data ends. So this isn't interpolation. It's a forecasting problem. And 8 cities in validation (Allentown, Charlotte, Chicago, Jackson, Knoxville, Laredo, Norfolk, San Diego) never appear in training. They touch 1,447 validation loads, about 12%."),
  p("The other findings are easier to list:"),
  bullet([b("Distance dominates. "), t("log(rate) is close to 0.88 × log(distance). Reefer costs about 12% more than Dry Van, and Flatbed about 8% more.")]),
  bullet([b("Market index matters per load. "), t("Each load has its own index around a shared daily level. That level moves seasonally (0.77–1.40) and on a 7-day cycle. Rates move about 0.14% for each 1% change in the index.")]),
  bullet([b("Quote signal has a U-shaped effect. "), t("Rates rise when it's far from about 2.05 in either direction, so I use the squared distance from 2.05 as a feature.")]),
  bullet([b("A time drift remains. "), t("After controlling for all of the above, rates rise about 6% from January to October (chart in section 3).")]),

  h1("2. Data-quality issues and fixes"),
  table(
    ["Issue", "Rows", "Fix"],
    [
      ["Rate corrupted: about 2–5× too high or 0.2–0.45× too low", "677 (1.4%)", "Excluded from training (see below)"],
      ["Negative weight (sign error; absolute values match normal weights)", "292 train, 145 valid", "Absolute value"],
      ["Missing weight", "300 train, 165 valid", "Left missing; LightGBM routes it"],
      ["Weight capped at 47,500 lb", "1,191 train", "Kept; cap flag feature"],
      ["Missing market index", "374 train, 249 valid", "Same-day median across all loads"],
      ["Distance floored at 70 mi; same lane varies ±15%", "48 at floor", "Kept; added crow-fly distance and circuity"],
      ["December inputs lack coordinates, market index, quote", "31", "City lookup; daily index from validation.csv; neutral quote"],
    ],
    [4300, 1900, 3160], [0, 1, 2],
  ),
  p(""),
  image(fig("rate_per_mile.png"), 560, 238),
  p([b("Outlier rule. "), t("I fit a trimmed log-linear model (distance, equipment, market index, weight, quote, time) three times. Each time, I drop rows whose residual is more than 0.30 log-points (about 35%) from the fit. What I find reassuring is how clean the gap is in the chart above: the 677 flagged loads sit far from the core, not at its edge. I report evaluation on clean labels below, and I give the all-row numbers too.")]),

  h1("3. Model"),
  p([b("Why LightGBM on log(rate). "), t("Errors scale with load size. The log target makes them comparable between a $60 load and a $10,000 one. Gradient boosting picks up interactions that a linear model misses, like equipment × distance and region × direction. I used a Huber loss so any outliers the filter didn't catch have less pull.")]),
  p([b("Unseen cities. "), t("The model doesn't use city names. It sees pickup and delivery coordinates, the direction of travel, crow-fly distance and circuity, so a new city is placed by where it is.")]),
  p([b("Extrapolating time. "), t("This was the hardest part. Trees can't predict beyond the last date they saw, so a date feature wouldn't carry the drift into November. Without one, the model just learns the average level of the year, which is below where October ended. I estimate a fortnight-by-fortnight time effect, smooth it over three periods, and subtract it before boosting. For November and December, the model adds back the mean of the last 8 weeks (+6.1%).")]),
  image(fig("time_effect.png"), 560, 224),
  p("I compared three ways to carry time forward across the three backtests (MAE on clean labels):"),
  table(
    ["Time treatment", "May–Jun", "Jul–Aug", "Sep–Oct", "Mean"],
    [
      ["No time effect", "$49", "$70", "$81", "$67"],
      ["Linear trend, extrapolated", "$49", "$105", "$37", "$64"],
      ["Recent level carried forward (chosen)", "$49", "$65", "$45", "$53"],
    ],
    [3960, 1350, 1350, 1350, 1350],
  ),
  p(""),
  p("The linear trend wins one window and loses another badly, because the drift paused in July–August. Carrying the recent level is never the worst option, and it keeps the bias within ±1.2%. That's why I chose it."),
  p("Hyperparameter changes (leaves, learning rate, loss) moved the mean MAE by under $1. I kept the defaults: 31 leaves, learning rate 0.03, 1,500 trees, averaged over three seeds."),
  image(fig("feature_importance.png"), 520, 234),

  h1("4. Validation and data split"),
  p([b("Approach. "), t("The loads to predict are all later than the training data, so I used forward-in-time (expanding window) splits. Each fold trains on every load before a cut-off and tests on the next two months. That's the same horizon as the real task. No test-period rows, outlier decisions or time effects leak into training.")]),
  table(
    ["Train window → test", "Train rows", "Test rows", "MAE", "RMSE", "MAPE", "Bias", "Baseline MAPE"],
    [
      ["Jan–Apr → May–Jun", "19,110", "9,696", "$49", "$89", "1.8%", "−0.9%", "8.9%"],
      ["Jan–Jun → Jul–Aug", "28,806", "9,671", "$65", "$105", "2.8%", "+0.9%", "8.0%"],
      ["Jan–Aug → Sep–Oct", "38,477", "9,523", "$45", "$68", "1.8%", "−1.2%", "8.1%"],
    ],
    [2160, 1080, 1000, 900, 900, 900, 900, 1520],
  ),
  p(""),
  image(fig("backtests.png"), 560, 224),
  p([b("Two extra checks. "), t("First, unseen cities. I removed all loads touching 8 random cities from training and tested on those cities in Sep–Oct (2,122 loads). MAE was $48 (2.0%), close to the $45 for the same period, so the new cities in validation should be fine. Second, a random 5-fold split gives $33 MAE (1.4%). That number looks better, but it's optimistic: the model sees loads from the same days it's tested on, which can't happen in practice. I only report it to show the gap.")]),
  p([b("Including corrupted labels. "), t("On all rows, MAE is $101–116 per fold. Almost all of the difference comes from the 1.4% of corrupted rates, which no model can predict. The median absolute error is about the same either way (1.3–2.0%).")]),
  p([b("Final fit. "), t("The submitted model trains on all 47,323 clean loads from January to October. It predicts every validation load and every December row.")]),

  h1("5. December chart"),
  p("The provided score.py produced this chart. The inputs are fixed (Lexington to Fort Wayne, 360 miles, Dry Van, 32,000 lb) and only the date changes. Predictions range from $826 to $841 ($2.29–$2.34 per mile). A quick sanity check on the level: the recent Dry Van loads on this lane in training were $778–$865 (Aug–Oct), so the model sits right in that range. The weekly wave comes from the market index's 7-day cycle on those dates in validation.csv."),
  image(path.join(dir, "..", "scorer_results", "candidate_december.png"), 600, 267),

  h1("6. Limitations"),
  bullet("The Nov–Dec time level is an assumption (last 8 weeks persist). A December holiday surge isn't in the training data, so the model won't see it."),
  bullet("The outlier filter assumes corrupted labels are random errors. If the scoring data has the same corruption, those rows will be wrong by design."),
  bullet("December rows have no quote signal. I used a neutral 2.05, close to the training median."),
];

const doc = new Document({
  creator: "Alain Lambert Niyonema",
  title: "Freight Rate Prediction Report",
  styles: {
    default: { document: { run: { font: FONT, size: 21 } } },
    paragraphStyles: [
      { id: "Title", name: "Title", basedOn: "Normal", next: "Normal", quickFormat: true,
        run: { font: FONT, size: 40, bold: true, color: "1F1F1F" }, paragraph: { spacing: { before: 0, after: 80 }, keepNext: true } },
      { id: "Heading1", name: "Heading 1", basedOn: "Normal", next: "Normal", quickFormat: true,
        run: { font: FONT, size: 28, bold: true, color: "1757AC" }, paragraph: { spacing: { before: 280, after: 120 }, keepNext: true, outlineLevel: 0 } },
      { id: "Heading2", name: "Heading 2", basedOn: "Normal", next: "Normal", quickFormat: true,
        run: { font: FONT, size: 23, bold: true }, paragraph: { spacing: { before: 200, after: 100 }, keepNext: true, outlineLevel: 1 } },
    ],
  },
  numbering: {
    config: [{ reference: "bullets", levels: [{ level: 0, format: LevelFormat.BULLET, text: "•", alignment: AlignmentType.LEFT,
      style: { paragraph: { indent: { left: 540, hanging: 270 } } } }] }],
  },
  sections: [{
    properties: { page: { size: { width: 12240, height: 15840 }, margin: { top: 1300, bottom: 1300, left: 1440, right: 1440 } } },
    children,
  }],
});

Packer.toBuffer(doc).then((buffer) => {
  fs.writeFileSync(path.join(dir, "Freight_Rate_Report.docx"), buffer);
  console.log("written");
});
