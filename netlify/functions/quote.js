// GET /api/quote?symbol=NVDA&interval=15m&range=1mo&ext=0
//   interval: 1m, 5m, 15m, 60m, 1d     range: depends on interval (see FRAMES)     ext=1 adds pre/post-market
// Netlify Function. Proxies Yahoo Finance's unofficial chart endpoint (no key needed) and returns the
// latest quote plus OHLCV bars. Yahoo blocks browsers via CORS, so the call has to happen server-side, here.
// Uses Node's https module so it runs on any Node version.

const https = require("https");

const SYMBOL_RE = /^[A-Z0-9.\-^=]{1,12}$/;

// Allowed ranges per interval. Yahoo only keeps minute data for a limited time:
// 1m about 7 days, 5m and 15m 60 days, hourly 2 years. Daily goes back much further.
const FRAMES = {
  "1m":  { def: "1d",  ranges: ["1d", "5d"],                         align: 60 },
  "5m":  { def: "5d",  ranges: ["1d", "5d", "1mo", "60d"],          align: 300 },
  "15m": { def: "1mo", ranges: ["1d", "5d", "1mo", "60d"],          align: 900 },
  "60m": { def: "2y",  ranges: ["1mo", "3mo", "6mo", "1y", "2y"],   align: 1800 },
  "1d":  { def: "5y",  ranges: ["1y", "5y", "10y"],                 align: 0 },
};

exports.handler = async function (event) {
  const params = event.queryStringParameters || {};
  const symbol = String(params.symbol || "NVDA").toUpperCase();
  const interval = String(params.interval || "15m");
  const ext = params.ext === "1";

  if (!SYMBOL_RE.test(symbol)) return json(400, { error: "Invalid symbol." });
  const frame = FRAMES[interval];
  if (!frame) return json(400, { error: "Invalid interval." });
  const range = String(params.range || frame.def);
  if (frame.ranges.indexOf(range) === -1) return json(400, { error: "Invalid range for this interval." });

  const path =
    "/v8/finance/chart/" + encodeURIComponent(symbol) +
    "?interval=" + interval + "&range=" + range + "&includePrePost=" + ext;

  try {
    const upstream = await get("query1.finance.yahoo.com", path);

    if (upstream.status === 404) return json(404, { error: "Symbol not found." });
    if (upstream.status !== 200) return json(502, { error: "Yahoo Finance returned " + upstream.status + "." });

    const body = JSON.parse(upstream.body);
    const result = body && body.chart && body.chart.result && body.chart.result[0];
    if (!result) {
      const msg = body && body.chart && body.chart.error && body.chart.error.description;
      return json(404, { error: msg || "Symbol not found." });
    }

    const long = interval === "60m" || interval === "1d" || range === "60d" || range === "1mo";
    return json(200, shape(result, frame.align), { "Cache-Control": "public, max-age=" + (long ? 30 : 3) });
  } catch (err) {
    console.error(err);
    return json(502, { error: "Could not reach Yahoo Finance." });
  }
};

function get(host, path) {
  return new Promise(function (resolve, reject) {
    const req = https.get(
      { host: host, path: path, headers: { "User-Agent": "Mozilla/5.0 (compatible; blog-live-quotes)" }, timeout: 10000 },
      function (res) {
        let data = "";
        res.setEncoding("utf8");
        res.on("data", function (chunk) { data += chunk; });
        res.on("end", function () { resolve({ status: res.statusCode, body: data }); });
      }
    );
    req.on("timeout", function () { req.destroy(new Error("Timed out")); });
    req.on("error", reject);
  });
}

function shape(result, align) {
  const meta = result.meta || {};
  const q = (result.indicators && result.indicators.quote && result.indicators.quote[0]) || {};
  const times = result.timestamp || [];

  // t = time, o/h/l/c = open/high/low/close, v = volume.
  // Skip bars with no close. Drop the stray snapshot bar Yahoo adds at the current moment: it is not
  // on an interval boundary, has no volume, and would show up as a fake last candle.
  const candles = [];
  for (let i = 0; i < times.length; i++) {
    const c = q.close && q.close[i];
    if (c == null) continue;
    if (align && times[i] % align !== 0) continue;
    const o = q.open && q.open[i] != null ? q.open[i] : c;
    const h = q.high && q.high[i] != null ? q.high[i] : Math.max(o, c);
    const l = q.low && q.low[i] != null ? q.low[i] : Math.min(o, c);
    candles.push({ t: times[i], o: round(o), h: round(Math.max(h, o, c)), l: round(Math.min(l, o, c)), c: round(c), v: (q.volume && q.volume[i]) || 0 });
  }

  // Same idea at the end of the series: a flat bar with no volume is a placeholder, not a trading interval.
  // It carries the official closing-auction price, so fold that price into the last real bar.
  if (align) {
    while (candles.length > 1) {
      const b = candles[candles.length - 1];
      if (!(b.v === 0 && b.o === b.h && b.h === b.l && b.l === b.c)) break;
      candles.pop();
      const last = candles[candles.length - 1];
      last.c = b.c;
      last.h = Math.max(last.h, b.c);
      last.l = Math.min(last.l, b.c);
    }
  }

  const price = meta.regularMarketPrice;
  // previousClose is yesterday's close; chartPreviousClose is the close before the requested range.
  // For daily bars the last bar is today, so the bar before it is yesterday.
  let prev = meta.previousClose != null ? meta.previousClose : meta.chartPreviousClose;
  if (!align && candles.length > 1) prev = candles[candles.length - 2].c;
  const change = price != null && prev != null ? price - prev : null;

  return {
    symbol: meta.symbol,
    interval: meta.dataGranularity,
    name: meta.longName || meta.shortName || meta.symbol,
    currency: meta.currency,
    exchange: meta.fullExchangeName,
    price: round(price),
    previousClose: round(prev),
    change: round(change),
    changePercent: change != null && prev ? round((change / prev) * 100) : null,
    dayHigh: round(meta.regularMarketDayHigh),
    dayLow: round(meta.regularMarketDayLow),
    volume: meta.regularMarketVolume,
    marketTime: meta.regularMarketTime,
    candles,
  };
}

function round(n) {
  return n == null ? null : Math.round(n * 100) / 100;
}

function json(status, body, headers) {
  return {
    statusCode: status,
    headers: Object.assign({ "Content-Type": "application/json" }, headers),
    body: JSON.stringify(body),
  };
}
