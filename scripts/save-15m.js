// Fetches recent 15-minute bars from Yahoo and merges them into saved/15m/SYMBOL.json.
// Each file is a list of [time, open, high, low, close, volume] rows, oldest first.
// Usage: node scripts/save-15m.js [range]   (default range 5d; use 60d to backfill)
const https = require("https");
const fs = require("fs");
const path = require("path");

const SYMBOLS = ["NVDA", "AMZN", "GOOGL", "META", "MSFT", "AAPL", "TSLA", "MU", "AMD", "DELL", "ANT", "SPCX"];
const RANGE = process.argv[2] || "5d";
const DIR = path.join(__dirname, "..", "saved", "15m");

function get(symbol) {
  const p = "/v8/finance/chart/" + encodeURIComponent(symbol) + "?interval=15m&range=" + RANGE + "&includePrePost=false";
  return new Promise(function (resolve, reject) {
    https.get({ host: "query1.finance.yahoo.com", path: p, headers: { "User-Agent": "Mozilla/5.0 (compatible; blog-saver)" }, timeout: 15000 }, function (res) {
      let d = ""; res.setEncoding("utf8");
      res.on("data", function (c) { d += c; });
      res.on("end", function () { res.statusCode === 200 ? resolve(JSON.parse(d)) : reject(new Error("HTTP " + res.statusCode)); });
    }).on("error", reject).on("timeout", function () { this.destroy(new Error("timeout")); });
  });
}
const r2 = function (n) { return Math.round(n * 100) / 100; };

// Same cleaning as the live page: only real 15-minute bars, and fold Yahoo's flat closing placeholder into the last bar.
function bars(json) {
  const res = json.chart.result[0], q = res.indicators.quote[0], t = res.timestamp || [], out = [];
  for (let i = 0; i < t.length; i++) {
    if (q.close[i] == null || t[i] % 900 !== 0) continue;
    const o = q.open[i] == null ? q.close[i] : q.open[i];
    out.push([t[i], r2(o), r2(Math.max(q.high[i] == null ? o : q.high[i], o, q.close[i])), r2(Math.min(q.low[i] == null ? o : q.low[i], o, q.close[i])), r2(q.close[i]), q.volume[i] || 0]);
  }
  while (out.length > 1) {
    const b = out[out.length - 1];
    if (!(b[5] === 0 && b[1] === b[2] && b[2] === b[3] && b[3] === b[4])) break;
    out.pop(); const l = out[out.length - 1];
    l[4] = b[4]; l[2] = Math.max(l[2], b[4]); l[3] = Math.min(l[3], b[4]);
  }
  return out;
}

(async function () {
  fs.mkdirSync(DIR, { recursive: true });
  let failed = 0;
  for (const s of SYMBOLS) {
    try {
      let json; try { json = await get(s); } catch (e) { await new Promise(function (r) { setTimeout(r, 2000); }); json = await get(s); }
      const fresh = bars(json), file = path.join(DIR, s + ".json");
      const old = fs.existsSync(file) ? JSON.parse(fs.readFileSync(file, "utf8")) : [];
      const map = new Map(old.map(function (b) { return [b[0], b]; }));
      fresh.forEach(function (b) { map.set(b[0], b); }); // newest data wins, so a corrected last bar replaces an earlier one
      const merged = Array.from(map.values()).sort(function (a, b) { return a[0] - b[0]; });
      fs.writeFileSync(file, "[" + merged.map(function (b) { return JSON.stringify(b); }).join(",\n") + "]\n");
      console.log(s, "saved", merged.length, "bars (+" + (merged.length - old.length) + ")");
    } catch (e) { failed++; console.error(s, "FAILED", e.message); }
  }
  if (failed) process.exit(2); // the workflow still saves what worked, then sends an alert
})();
