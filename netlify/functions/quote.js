// GET /api/quote?symbol=NVDA&interval=15m&ext=0   (interval: 1m, 5m, 15m, 60m, 1d; ext=1 adds pre/post-market)
// Netlify Function. Proxies Yahoo Finance's unofficial chart endpoint (no key needed) and
// returns the latest price plus intraday closes. Yahoo blocks browsers via CORS, so the call
// has to happen server-side, here. Uses Node's https module so it runs on any Node version.

const https = require("https");

const SYMBOL_RE = /^[A-Z0-9.\-^=]{1,12}$/;

// Longer ranges for the coarser intervals so RSI and Bollinger bands have bars to warm up on.
const RANGES = { "1m": "1d", "5m": "5d", "15m": "5d", "60m": "2y", "1d": "5y" };

exports.handler = async function (event) {
  const params = event.queryStringParameters || {};
  const symbol = String(params.symbol || "NVDA").toUpperCase();
  const interval = String(params.interval || "15m");
  const ext = params.ext === "1";

  if (!SYMBOL_RE.test(symbol)) return json(400, { error: "Invalid symbol." });
  if (!RANGES[interval]) return json(400, { error: "Invalid interval." });

  const path =
    "/v8/finance/chart/" + encodeURIComponent(symbol) +
    "?interval=" + interval + "&range=" + RANGES[interval] + "&includePrePost=" + ext;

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

    const longRange = interval === "60m" || interval === "1d";
    return json(200, shape(result), { "Cache-Control": "public, max-age=" + (longRange ? 30 : 3) });
  } catch (err) {
    console.error(err);
    return json(502, { error: "Could not reach Yahoo Finance." });
  }
};

function get(host, path) {
  return new Promise(function (resolve, reject) {
    const req = https.get(
      { host: host, path: path, headers: { "User-Agent": "Mozilla/5.0 (compatible; blog-live-quotes)" }, timeout: 8000 },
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

function shape(result) {
  const meta = result.meta || {};
  const quote = (result.indicators && result.indicators.quote && result.indicators.quote[0]) || {};
  const closes = quote.close || [];
  const opens = quote.open || [];
  const volumes = quote.volume || [];
  const times = result.timestamp || [];

  // t = time, o = open, c = close, v = volume for each bar
  const candles = [];
  for (let i = 0; i < times.length; i++) {
    if (closes[i] != null) candles.push({ t: times[i], o: round(opens[i] != null ? opens[i] : closes[i]), c: round(closes[i]), v: volumes[i] || 0 });
  }

  const price = meta.regularMarketPrice;
  // previousClose is yesterday's close; chartPreviousClose is the close before the requested range.
  const prev = meta.previousClose != null ? meta.previousClose : meta.chartPreviousClose;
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
    regularStart: meta.currentTradingPeriod && meta.currentTradingPeriod.regular.start,
    regularEnd: meta.currentTradingPeriod && meta.currentTradingPeriod.regular.end,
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
