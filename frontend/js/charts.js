
const chartLayout = {
    paper_bgcolor: "#141e30",
    plot_bgcolor: "#141e30",
    font: {
        color: "#f1f5f9"
    },
    margin: {
        t: 30,
        l: 55,
        r: 25,
        b: 45
    },
    xaxis: {
        gridcolor: "#26354b"
    },
    yaxis: {
        gridcolor: "#26354b"
    },
    legend: {
        orientation: "h"
    },
    autosize: true
};

const chartConfig = {
    responsive: true,
    displaylogo: false
};


function drawHistoricalChart(data) {

    const dates = data.map(x => x.date);
    const close = data.map(x => x.close);
    const sma20 = data.map(x => x.SMA_20);
    const sma50 = data.map(x => x.SMA_50);
    const sma200 = data.map(x => x.SMA_200);

    const traces = [

        {
            x: dates,
            y: close,
            name: "Close Price",
            type: "scatter",
            mode: "lines",
            line: { color: "#22c55e", width: 2 }
        },

        {
            x: dates,
            y: sma20,
            name: "SMA 20",
            type: "scatter",
            mode: "lines",
            line: { color: "#3b82f6" }
        },

        {
            x: dates,
            y: sma50,
            name: "SMA 50",
            type: "scatter",
            mode: "lines",
            line: { color: "#f59e0b" }
        },

        {
            x: dates,
            y: sma200,
            name: "SMA 200",
            type: "scatter",
            mode: "lines",
            line: { color: "#a78bfa" }
        }

    ];

    Plotly.react(
        "historicalChart",
        traces,
        {
            ...chartLayout,
            title: "Historical Stock Prices",
            yaxis: {
                title: "Price (USD)",
                gridcolor: "#26354b"
            }
        },
        chartConfig
    );
}


function drawRSIChart(data) {

    Plotly.react(
        "rsiChart",
        [{
            x: data.map(x => x.date),
            y: data.map(x => x.RSI),
            name: "RSI",
            type: "scatter",
            mode: "lines",
            line: { color: "#a78bfa" }
        }],
        {
            ...chartLayout,
            title: "Relative Strength Index (RSI)",
            yaxis: {
                range: [0, 100],
                gridcolor: "#26354b"
            },
            shapes: [
                {
                    type: "line",
                    xref: "paper",
                    x0: 0,
                    x1: 1,
                    y0: 70,
                    y1: 70,
                    line: { color: "#ef4444", dash: "dash" }
                },
                {
                    type: "line",
                    xref: "paper",
                    x0: 0,
                    x1: 1,
                    y0: 30,
                    y1: 30,
                    line: { color: "#22c55e", dash: "dash" }
                }
            ]
        },
        chartConfig
    );

}


function drawMACDChart(data) {

    const traces = [

        {
            x: data.map(x => x.date),
            y: data.map(x => x.MACD),
            name: "MACD",
            type: "scatter",
            mode: "lines"
        },

        {
            x: data.map(x => x.date),
            y: data.map(x => x.MACD_Signal),
            name: "Signal",
            type: "scatter",
            mode: "lines"
        }

    ];

    Plotly.react(
        "macdChart",
        traces,
        {
            ...chartLayout,
            title: "MACD Indicator"
        },
        chartConfig
    );

}


function drawForecastChart(history, forecast) {

    const historyDates = history.map(x => x.date);
    const historyPrices = history.map(x => x.close);

    const futureDates = forecast.map(x => x.date);

    const predicted = forecast.map(x => x.predicted);
    const lower = forecast.map(x => x.lower);
    const upper = forecast.map(x => x.upper);

    const traces = [

        {
            x: historyDates,
            y: historyPrices,
            name: "Historical",
            type: "scatter",
            mode: "lines",
            line: { color: "#3b82f6" }
        },

        {
            x: futureDates,
            y: upper,
            name: "Upper interval",
            type: "scatter",
            mode: "lines",
            line: { width: 0 },
            showlegend: false
        },

        {
            x: futureDates,
            y: lower,
            name: "Lower interval",
            type: "scatter",
            mode: "lines",
            line: { width: 0 },
            fill: "tonexty",
            fillcolor: "rgba(34,197,94,0.15)",
            showlegend: false
        },

        {
            x: futureDates,
            y: predicted,
            name: "LSTM Forecast",
            type: "scatter",
            mode: "lines+markers",
            line: {
                color: "#22c55e",
                width: 3,
                dash: "dot"
            }
        }

    ];

    Plotly.react(
        "forecastChart",
        traces,
        {
            ...chartLayout,
            title: `${forecast.length}-Business-Day LSTM Forecast`,
            yaxis: {
                title: "Predicted Price (USD)",
                gridcolor: "#26354b"
            }
        },
        chartConfig
    );

}
