const API_BASE = window.location.protocol === "file:" ||
    window.location.port === "5500"
    ? "http://127.0.0.1:5000/api"
    : "/api";

let selectedTicker = "";
let historicalData = [];
let stockRequestId = 0;


function showStatus(message, state = "info") {
    const status = document.getElementById("statusMessage");
    status.textContent = message;
    status.dataset.state = state;
    status.setAttribute("aria-busy", state === "loading" ? "true" : "false");
}


function setText(id, value) {
    document.getElementById(id).textContent = value;
}


function formatNumber(value, decimals = 2) {
    const number = Number(value);
    return Number.isFinite(number) ? number.toFixed(decimals) : "--";
}


async function apiRequest(url, options = {}) {
    let response;
    try {
        response = await fetch(url, {
            headers: { "Content-Type": "application/json" },
            ...options
        });
    } catch {
        throw new Error(
            "Cannot connect to the StockPulse API. Start the Flask server at " +
            "http://127.0.0.1:5000, then retry."
        );
    }

    let result;
    try {
        result = await response.json();
    } catch (error) {
        throw new Error(`The API returned an unreadable response (${response.status})`);
    }

    if (!response.ok || result.status === "error") {
        throw new Error(result.message || `API request failed (${response.status})`);
    }

    return result;
}


function renderHistory() {
    if (!historicalData.length) {
        return;
    }

    const range = document.getElementById("historyRange").value;
    let visibleData = historicalData;

    if (range !== "all") {
        const latestDate = new Date(`${historicalData[historicalData.length - 1].date}T00:00:00Z`);
        const cutoff = new Date(latestDate);
        cutoff.setUTCMonth(cutoff.getUTCMonth() - Number(range));
        visibleData = historicalData.filter(
            row => new Date(`${row.date}T00:00:00Z`) >= cutoff
        );
    }

    drawHistoricalChart(visibleData);
    drawRSIChart(visibleData);
    drawMACDChart(visibleData);
}


async function loadTickers() {
    const result = await apiRequest(`${API_BASE}/tickers`);
    const datalist = document.getElementById("tickerOptions");
    datalist.replaceChildren();

    result.tickers.forEach(ticker => {
        const option = document.createElement("option");
        option.value = ticker;
        datalist.appendChild(option);
    });

    if (!result.tickers.length) {
        throw new Error("No stocks with enough historical prices were found in the dataset.");
    }

    const requestedTicker = new URLSearchParams(window.location.search)
        .get("ticker")
        ?.toUpperCase();
    const defaultTicker = result.tickers.includes(requestedTicker)
        ? requestedTicker
        : result.tickers.includes("AMZN")
            ? "AMZN"
            : result.tickers[0];

    document.getElementById("tickerInput").value = defaultTicker;
    return defaultTicker;
}


async function loadRisk(ticker, requestId) {
    const result = await apiRequest(
        `${API_BASE}/risk/${encodeURIComponent(ticker)}`
    );
    if (requestId !== stockRequestId) {
        return;
    }

    const risk = result.risk;
    setText("volatility", `${formatNumber(risk.annual_volatility)}%`);
    setText("drawdown", `${formatNumber(risk.max_drawdown)}%`);
    setText("sharpe", formatNumber(risk.sharpe_ratio, 3));
}


async function loadStock(ticker) {
    const requestedTicker = ticker.toUpperCase().trim();
    if (!requestedTicker) {
        showStatus("Enter a stock ticker.", "error");
        return;
    }

    const requestId = ++stockRequestId;
    selectedTicker = "";
    showStatus(`Loading ${requestedTicker} market data...`, "loading");

    try {
        const result = await apiRequest(
            `${API_BASE}/stock/${encodeURIComponent(requestedTicker)}`
        );
        if (requestId !== stockRequestId) {
            return;
        }

        if (!result.data.length) {
            throw new Error(`No historical prices are available for ${requestedTicker}.`);
        }

        historicalData = result.data;
        selectedTicker = requestedTicker;
        const latest = historicalData[historicalData.length - 1];

        setText("currentPrice", `$${formatNumber(latest.close)}`);
        setText("priceDate", latest.date);
        setText("rsiValue", formatNumber(latest.RSI));
        setText("stockTitle", `${selectedTicker} Stock Performance`);
        setText("rmse", "--");
        setText("mae", "--");
        setText("r2", "--");
        setText("forecastMetrics", "");
        document.getElementById("forecastChart").replaceChildren();
        renderHistory();

        await loadRisk(selectedTicker, requestId);
        if (requestId === stockRequestId) {
            showStatus(
                `${selectedTicker} loaded · ${historicalData.length} trading sessions`,
                "success"
            );
        }
    } catch (error) {
        if (requestId === stockRequestId) {
            showStatus(error.message, "error");
        }
        console.error(error);
    }
}


async function generateForecast() {
    const button = document.getElementById("forecastButton");
    const days = Number(document.getElementById("forecastDays").value);
    if (!selectedTicker) {
        showStatus("Load a stock before generating a forecast.", "error");
        return;
    }

    button.disabled = true;
    button.textContent = "Generating...";
    setText("forecastPeriodLabel", `Next ${days} business days · model may train on first run`);
    showStatus(`Generating an LSTM forecast for ${selectedTicker}...`, "loading");

    try {
        const result = await apiRequest(
            `${API_BASE}/predict/${encodeURIComponent(selectedTicker)}?days=${days}`
        );
        if (!result.forecast.length) {
            throw new Error("The model returned an empty forecast.");
        }

        drawForecastChart(historicalData, result.forecast);
        const first = result.forecast[0];
        const last = result.forecast[result.forecast.length - 1];
        setText(
            "forecastMetrics",
            `First estimate: $${formatNumber(first.predicted)} · ` +
            `Day ${result.forecast.length}: $${formatNumber(last.predicted)} · ` +
            `Approx. interval: $${formatNumber(last.lower)}–$${formatNumber(last.upper)}`
        );

        if (result.metrics) {
            setText("rmse", `$${formatNumber(result.metrics.rmse)}`);
            setText("mae", `$${formatNumber(result.metrics.mae)}`);
            setText("r2", formatNumber(result.metrics.r2, 3));
        }
        showStatus(`${selectedTicker} forecast generated successfully.`, "success");
    } catch (error) {
        showStatus(error.message, "error");
        console.error(error);
    } finally {
        button.disabled = false;
        button.textContent = "Generate Forecast";
    }
}


document.addEventListener("DOMContentLoaded", async () => {
    document.getElementById("searchButton").addEventListener("click", () => {
        loadStock(document.getElementById("tickerInput").value);
    });
    document.getElementById("forecastButton").addEventListener(
        "click",
        generateForecast
    );
    document.getElementById("tickerInput").addEventListener("keydown", event => {
        if (event.key === "Enter") {
            loadStock(event.target.value);
        }
    });
    document.getElementById("historyRange").addEventListener("change", renderHistory);

    try {
        const defaultTicker = await loadTickers();
        await loadStock(defaultTicker);
    } catch (error) {
        showStatus(error.message, "error");
        console.error(error);
    }
});
