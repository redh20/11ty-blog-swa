// GET /api/quote?symbol=NVDA&interval=15m   (interval: 1m, 5m, 15m, 60m)
// Proxies Yahoo Finance's unofficial chart endpoint (no key needed) and returns
// the latest price plus today's 1-minute candles. Yahoo blocks browsers via CORS,
// so the call has to happen server-side, here.

const SYMBOL_RE = /^[A-Z0-9.\-^=]{1,12}$/;

// Longer ranges for the coarser intervals so RSI and Bollinger bands have bars to warm up on.
const RANGES = { "1m": "1d", "5m": "5d", "15m": "5d", "60m": "1mo" };

module.exports = async function (context, req) {
  const symbol = String((req.query && req.query.symbol) || "NVDA").toUpperCase();

  const interval = String((req.query && req.query.interval) || "15m");

  if (!SYMBOL_RE.test(symbol)) {
    context.res = json(400, { error: "Invalid symbol." });
    return;
  }
  if (!RANGES[interval]) {
    context.res = json(400, { error: "Invalid interval." });
    return;
  }

  const url =
    "https://query1.finance.yahoo.com/v8/finance/chart/" +
    encodeURIComponent(symbol) +
    "?interval=" + interval + "&range=" + RANGES[interval] + "&includePrePost=true";

  try {
    const upstream = await fetch(url, {
      headers: { "User-Agent": "Mozilla/5.0 (compatible; blog-live-quotes)" },
      signal: AbortSignal.timeout(8000),
    });

    if (upstream.status === 404) {
      context.res = json(404, { error: "Symbol not found." });
      return;
    }

    if (!upstream.ok) {
      context.res = json(502, { error: "Yahoo Finance returned " + upstream.status + "." });
      return;
    }

    const body = await upstream.json();
    const result = body && body.chart && body.chart.result && body.chart.result[0];
    if (!result) {
      const msg = body && body.chart && body.chart.error && body.chart.error.description;
      context.res = json(404, { error: msg || "Symbol not found." });
      return;
    }

    context.res = json(200, shape(result), { "Cache-Control": "public, max-age=3" });
  } catch (err) {
    context.log.error(err);
    context.res = json(502, { error: "Could not reach Yahoo Finance." });
  }
};

function shape(result) {
  const meta = result.meta || {};
  const closes = (result.indicators && result.indicators.quote && result.indicators.quote[0].close) || [];
  const times = result.timestamp || [];

  const candles = [];
  for (let i = 0; i < times.length; i++) {
    if (closes[i] != null) candles.push({ t: times[i], c: round(closes[i]) });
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
    status,
    headers: Object.assign({ "Content-Type": "application/json" }, headers),
    body,
  };
}
