import pandas as pd
import yfinance as yf
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from sklearn.linear_model import LinearRegression
import numpy as np

pd.set_option("display.float_format", lambda x: f"{x:.10f}")


# ============================================================
#                   INDICATOR CALCULATIONS
# ============================================================

def calculate_indicators(df):

    df["EMA20"] = df["Close"].ewm(span=20, adjust=False).mean()
    df["EMA50"] = df["Close"].ewm(span=50, adjust=False).mean()
    df["EMA200"] = df["Close"].ewm(span=200, adjust=False).mean()

    # RSI (14)
    delta = df["Close"].diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.rolling(14).mean()
    avg_loss = loss.rolling(14).mean()
    rs = avg_gain / avg_loss
    df["RSI"] = 100 - (100 / (1 + rs))

    # MACD
    ema12 = df["Close"].ewm(span=12, adjust=False).mean()
    ema26 = df["Close"].ewm(span=26, adjust=False).mean()
    df["MACD"] = ema12 - ema26
    df["MACD_signal"] = df["MACD"].ewm(span=9, adjust=False).mean()
    df["MACD_hist"] = df["MACD"] - df["MACD_signal"]

    # Volume MA
    df["Vol_MA20"] = df["Volume"].rolling(20).mean()

    return df


# ============================================================
#                    EMA FORECASTING (Option A)
# ============================================================

def forecast_ema(df, periods_forward=90, fit_window=60):
    """
    Predict future EMA lines using linear regression.
    Returns df_ghost with future timestamps & predicted EMA20/50/200.
    """

    if len(df) < fit_window + 5:
        return None  # too little data

    last_idx = df.index[-1]
    future_dates = pd.date_range(start=last_idx, periods=periods_forward+1, freq="D")[1:]

    df_hist = df.tail(fit_window)

    t = np.arange(len(df_hist)).reshape(-1, 1)

    predictions = {}

    for col in ["EMA20", "EMA50", "EMA200"]:
        y = df_hist[col].values.reshape(-1, 1)

        model = LinearRegression().fit(t, y)

        t_future = np.arange(len(df_hist), len(df_hist) + periods_forward).reshape(-1, 1)
        pred = model.predict(t_future).flatten()

        predictions[col] = pred

    df_future = pd.DataFrame(predictions, index=future_dates)
    return df_future


# ============================================================
#          ESTIMATE DAYS UNTIL EMA CONVERGENCE
# ============================================================

def estimate_convergence(df, df_future):

    if df_future is None:
        return "\n=== EMA FORECAST ===\nNot enough data to calculate.\n"

    latest = df.tail(1)
    f = df_future

    out = "\n=== EMA FORECAST (Lightweight) ===\n"

    def days_until_cross(a, b):
        diff_now = abs(latest[a].iloc[0] - latest[b].iloc[0])
        future_diff = abs(f[a] - f[b])
        idx = np.where(future_diff < diff_now * 0.15)[0]  # within 15%
        if len(idx) == 0:
            return "> 90 days"
        return f"{idx[0]} days"

    out += f"EMA20 → EMA50 convergence: {days_until_cross('EMA20','EMA50')}\n"
    out += f"EMA50 → EMA200 convergence: {days_until_cross('EMA50','EMA200')}\n"
    out += f"EMA20 → EMA200 convergence: {days_until_cross('EMA20','EMA200')}\n"

    return out


# ============================================================
#           VOLUME SCALING
# ============================================================

def scale_volume(df):

    if df.empty:
        return df, ""

    max_vol = df["Volume"].max()

    if max_vol >= 1_000_000_000:
        df["Volume_Scaled"] = df["Volume"] / 1_000_000_000
        df["Vol_MA20_Scaled"] = df["Vol_MA20"] / 1_000_000_000
        unit = "B"
    elif max_vol >= 1_000_000:
        df["Volume_Scaled"] = df["Volume"] / 1_000_000
        df["Vol_MA20_Scaled"] = df["Vol_MA20"] / 1_000_000
        unit = "M"
    elif max_vol >= 1_000:
        df["Volume_Scaled"] = df["Volume"] / 1_000
        df["Vol_MA20_Scaled"] = df["Vol_MA20"] / 1_000
        unit = "K"
    else:
        df["Volume_Scaled"] = df["Volume"]
        df["Vol_MA20_Scaled"] = df["Vol_MA20"]

        unit = ""

    return df, unit


# ============================================================
#                    SUPPORT / RESISTANCE
# ============================================================

def detect_support_resistance(df, window=12, tolerance=0.01, max_levels=7):

    levels = []

    for i in range(window, len(df) - window):

        if df["High"].iloc[i] == max(df["High"].iloc[i-window:i+window+1]):
            levels.append(df["High"].iloc[i])

        if df["Low"].iloc[i] == min(df["Low"].iloc[i-window:i+window+1]):
            levels.append(df["Low"].iloc[i])

    cleaned = []
    for lvl in sorted(levels):
        if not cleaned or abs(lvl - cleaned[-1]) > lvl * tolerance:
            cleaned.append(lvl)

    return cleaned[:max_levels]


# ============================================================
#                     MARKET STRUCTURE
# ============================================================

def detect_market_structure(df, window=5):

    df["Structure"] = None

    prev_high = None
    prev_low = None

    for i in range(window, len(df) - window):

        # Swing High
        if df["High"].iloc[i] == max(df["High"].iloc[i-window:i+window+1]):
            price = df["High"].iloc[i]
            dt = df.index[i]

            if prev_high is not None:
                df.loc[dt, "Structure"] = "HH" if price > prev_high else "LH"

            prev_high = price

        # Swing Low
        if df["Low"].iloc[i] == min(df["Low"].iloc[i-window:i+window+1]):
            price = df["Low"].iloc[i]
            dt = df.index[i]

            if prev_low is not None:
                df.loc[dt, "Structure"] = "HL" if price > prev_low else "LL"

            prev_low = price

    return df


def summarize_market_structure(df):
    recent = df[df["Structure"].notna()].tail(12)

    if recent.empty:
        return "\n=== MARKET STRUCTURE ===\nNo structure detected.\n"

    structs = recent["Structure"].tolist()

    trend = (
        "BULLISH" if any(x in ["HH","HL"] for x in structs)
        else "BEARISH" if any(x in ["LH","LL"] for x in structs)
        else "RANGING"
    )

    bullish = structs.count("HH") + structs.count("HL")
    bearish = structs.count("LH") + structs.count("LL")
    momentum = "Strengthening" if bullish > bearish else "Weakening"

    return (
        "\n=== MARKET STRUCTURE ===\n"
        f"{recent[['Structure']]}\n"
        f"Trend: {trend}\n"
        f"Momentum: {momentum}\n"
    )


# ============================================================
#                            ZOOM
# ============================================================

def apply_zoom(df):

    print("\nZoom:")
    print("1 = Full chart")
    print("2 = Last 30 candles")
    print("3 = Last 90 candles")
    print("4 = Last 180 candles")
    print("5 = Last 365 candles")
    print("6 = Last N candles")
    print("7 = Date range")

    z = input("Choose (1-7): ").strip()

    try:
        if z == "1": return df
        if z == "2": return df.tail(30)
        if z == "3": return df.tail(90)
        if z == "4": return df.tail(180)
        if z == "5": return df.tail(365)
        if z == "6":
            n = int(input("Enter N: "))
            return df.tail(n)
        if z == "7":
            start = input("Start (YYYY-MM-DD): ")
            end = input("End (YYYY-MM-DD): ")
            return df.loc[start:end]

    except:
        print("\n❌ Invalid zoom. Showing full chart.\n")

    return df


# ============================================================
#                     MAIN PLOT FUNCTION
# ============================================================

def plot_chart(df, df_future, ticker, show_sr, mode, volume_unit):

    include_rsi = mode in ["2","4","7"]
    include_macd = mode in ["3","4","7"]

    rows = 2 + include_rsi + include_macd
    row_heights = [0.55, 0.22] + ([0.11] * (rows - 2))

    fig = make_subplots(
        rows=rows, cols=1,
        shared_xaxes=True,
        vertical_spacing=0.02,
        row_heights=row_heights
    )

    df_clean = df.dropna(subset=["EMA200"])

    # ============================================================
    #                       PRICE PANEL
    # ============================================================

    # Candles
    fig.add_trace(go.Candlestick(
        x=df_clean.index,
        open=df_clean["Open"],
        high=df_clean["High"],
        low=df_clean["Low"],
        close=df_clean["Close"],
        increasing_line_color="green",
        decreasing_line_color="red",
        name="Candles",
        line_width=1.4
    ), row=1, col=1)

    # EMAs (thicker & sharp)
    for col, color in [("EMA20","blue"), ("EMA50","orange"), ("EMA200","red")]:
        fig.add_trace(go.Scatter(
            x=df_clean.index, y=df_clean[col],
            name=col, mode="lines",
            line=dict(color=color, width=2.0)
        ), row=1, col=1)

    # Future EMA Forecast (ghost lines)
    if df_future is not None:
        for col, color in [("EMA20","blue"), ("EMA50","orange"), ("EMA200","red")]:
            fig.add_trace(go.Scatter(
                x=df_future.index, y=df_future[col],
                name=f"{col} Forecast",
                mode="lines",
                line=dict(color=color, width=1.5, dash="dash"),
                opacity=0.7
            ), row=1, col=1)

    # Support / Resistance
    if show_sr:
        for lvl in detect_support_resistance(df_clean):
            fig.add_hline(y=lvl, line=dict(color="purple", width=1, dash="dot"))

    # ============================================================
    #                       VOLUME PANEL
    # ============================================================

    fig.add_trace(go.Bar(
        x=df.index,
        y=df["Volume_Scaled"],
        name=f"Volume ({volume_unit})",
        marker_color="gray",
        opacity=0.4
    ), row=2, col=1)

    fig.add_trace(go.Scatter(
        x=df.index,
        y=df["Vol_MA20_Scaled"],
        name=f"Vol MA20 ({volume_unit})",
        line=dict(color="purple", width=2)
    ), row=2, col=1)


    # ============================================================
    #                       RSI PANEL
    # ============================================================

    row_cursor = 3

    if include_rsi:
        fig.add_trace(go.Scatter(
            x=df.index, y=df["RSI"],
            name="RSI(14)",
            mode="lines",
            line=dict(color="cyan", width=1.8)
        ), row=row_cursor, col=1)

        fig.add_hrect(y0=30, y1=70, fillcolor="gray", opacity=0.15, line_width=0,
                      row=row_cursor, col=1)

        row_cursor += 1


    # ============================================================
    #                       MACD PANEL
    # ============================================================

    if include_macd:
        fig.add_trace(go.Bar(
            x=df.index, y=df["MACD_hist"],
            name="MACD Hist",
            marker_color="gray",
            opacity=0.5
        ), row=row_cursor, col=1)

        fig.add_trace(go.Scatter(
            x=df.index, y=df["MACD"],
            name="MACD",
            mode="lines",
            line=dict(color="blue", width=1.8)
        ), row=row_cursor, col=1)

        fig.add_trace(go.Scatter(
            x=df.index, y=df["MACD_signal"],
            name="Signal",
            mode="lines",
            line=dict(color="red", width=1.8)
        ), row=row_cursor, col=1)


    # ============================================================
    #                        LAYOUT
    # ============================================================

    fig.update_layout(
        title=f"{ticker} — Analysis + EMA Forecast",
        height=1200,
        hovermode="x unified",
        dragmode="pan",
        uirevision=True,
        legend=dict(x=0.01, y=0.98)
    )

    fig.update_yaxes(tickformat=".8f")

    fig.show()


# ============================================================
#                           MAIN
# ============================================================

def main():

    print("\n=== Crypto Analyzer v3.8 ===")
    ticker = input("Ticker: ").strip()
    interval = input("Interval (1d, 4h, 1h, 15m): ").strip()

    # Yahoo restriction
    period = "max" if interval == "1d" else "730d"

    df = yf.download(ticker, interval=interval, period=period, auto_adjust=False)

    if df.empty:
        print("\n❌ No data returned.\n")
        return

    # Fix MultiIndex
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    df = df.dropna()

    df = calculate_indicators(df)
    df = detect_market_structure(df)
    df, unit = scale_volume(df)

    # Forecast future EMAs
    df_future = forecast_ema(df)

    print("\n=== EMA FORECAST ===")
    print(estimate_convergence(df, df_future))

    print("\n=== MARKET STRUCTURE ===")
    print(summarize_market_structure(df))

    print("\nModes:")
    print("1 = Price + EMAs + Volume")
    print("2 = + RSI")
    print("3 = + MACD")
    print("4 = + RSI + MACD")
    print("5 = EMAs Only")
    print("6 = Volume Only")
    print("7 = EVERYTHING")
    mode = input("Mode (1-7): ").strip()

    df = apply_zoom(df)

    show_sr = input("Show Support/Resistance? (1=yes): ").strip() == "1"

    plot_chart(df, df_future, ticker, show_sr, mode, unit)



if __name__ == "__main__":
    main()

