import pandas as pd
import yfinance as yf
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# Prevent µ / scientific notation
pd.set_option("display.float_format", lambda x: f"{x:.10f}")


# ============================================================
#                    INDICATOR CALCULATIONS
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
#           SMART VOLUME SCALING (Fix #2)
# ============================================================

def scale_volume(df):

    max_vol = df["Volume"].max()

    if max_vol >= 1_000_000_000:
        df["Volume_Scaled"] = df["Volume"] / 1_000_000_000
        df["Vol_MA20_Scaled"] = df["Vol_MA20"] / 1_000_000_000
        unit = "$B"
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
#               SUPPORT / RESISTANCE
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
#               MARKET STRUCTURE (HH/HL/LH/LL)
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


# ============================================================
#               MARKET STRUCTURE SUMMARY
# ============================================================

def summarize_market_structure(df):

    recent = df[df["Structure"].notna()].tail(12)

    if recent.empty:
        return "\n=== MARKET STRUCTURE ===\nNo structure detected.\n"

    structs = recent["Structure"].tolist()

    if any(x in ["HH", "HL"] for x in structs):
        trend = "BULLISH"
    elif any(x in ["LL", "LH"] for x in structs):
        trend = "BEARISH"
    else:
        trend = "RANGING"

    bullish = structs.count("HH") + structs.count("HL")
    bearish = structs.count("LL") + structs.count("LH")

    momentum = "Strengthening" if bullish > bearish else "Weakening"

    last = structs[-1]
    risk = "Low" if last in ["HH", "LL"] else "Moderate"

    return (
        "\n=== MARKET STRUCTURE ===\n"
        f"{recent[['Structure']]}\n"
        f"Trend: {trend}\n"
        f"Momentum: {momentum}\n"
        f"Reversal Risk: {risk}\n"
    )


# ============================================================
#                EMA CONVERGENCE
# ============================================================

def check_ema_convergence(df):
    s = df["EMA20"].iloc[-1]
    m = df["EMA50"].iloc[-1]
    l = df["EMA200"].iloc[-1]
    price = df["Close"].iloc[-1]

    sm_pct = abs(s - m) / price * 100
    ml_pct = abs(m - l) / price * 100

    signals = []

    if sm_pct < 1.5:
        signals.append("EMA20 ↔ EMA50 Convergence")

    if ml_pct < 2:
        signals.append("EMA50 ↔ EMA200 Convergence")

    return signals


# ============================================================
#                     ZOOM OPTIONS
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

    if z == "1": return df
    if z == "2": return df.tail(30)
    if z == "3": return df.tail(90)
    if z == "4": return df.tail(180)
    if z == "5": return df.tail(365)
    if z == "6":
        n = int(input("Enter N: "))
        return df.tail(n)
    if z == "7":
        start = input("Start date (YYYY-MM-DD): ")
        end = input("End date (YYYY-MM-DD): ")
        return df.loc[start:end]

    return df


# ============================================================
#                      PLOT FUNCTION
# ============================================================

def plot_chart(df, ticker, show_sr, mode, volume_unit):

    include_rsi = mode in ["2", "4", "7"]
    include_macd = mode in ["3", "4", "7"]

    rows = 2 + include_rsi + include_macd
    row_heights = [0.55, 0.22] + ([0.11] * (rows - 2))

    fig = make_subplots(
        rows=rows,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.02,
        row_heights=row_heights
    )

    # ============================================================
    #          CLEANED DF FOR PRICE PANEL — FIXES MISSING CANDLES
    # ============================================================

    df_clean = df.dropna(subset=["EMA200"]).copy()

    # ============================================================
    #                         PRICE PANEL
    # ============================================================

    fig.add_trace(go.Candlestick(
        x=df_clean.index,
        open=df_clean["Open"],
        high=df_clean["High"],
        low=df_clean["Low"],
        close=df_clean["Close"],
        increasing_line_color="green",
        decreasing_line_color="red",
        name="Candles",

        # FULL PRICE + EMA hover
        hovertemplate=
            "<b>Date:</b> %{x}<br>" +
            "<b>Open:</b> %{open:.10f}<br>" +
            "<b>High:</b> %{high:.10f}<br>" +
            "<b>Low:</b> %{low:.10f}<br>" +
            "<b>Close:</b> %{close:.10f}<br>" +
            "<b>EMA20:</b> %{customdata[0]:.10f}<br>" +
            "<b>EMA50:</b> %{customdata[1]:.10f}<br>" +
            "<b>EMA200:</b> %{customdata[2]:.10f}<br>" +
            "<extra></extra>",
        customdata=df_clean[["EMA20", "EMA50", "EMA200"]].values

    ), row=1, col=1)

    # EMA lines
    fig.add_trace(go.Scatter(
        x=df_clean.index, y=df_clean["EMA20"],
        name="EMA20", line=dict(color="blue", width=1.5),
        hovertemplate="EMA20: %{y:.10f}<extra></extra>"
    ), row=1, col=1)

    fig.add_trace(go.Scatter(
        x=df_clean.index, y=df_clean["EMA50"],
        name="EMA50", line=dict(color="orange", width=1.5),
        hovertemplate="EMA50: %{y:.10f}<extra></extra>"
    ), row=1, col=1)

    fig.add_trace(go.Scatter(
        x=df_clean.index, y=df_clean["EMA200"],
        name="EMA200", line=dict(color="red", width=1.5),
        hovertemplate="EMA200: %{y:.10f}<extra></extra>"
    ), row=1, col=1)

    # Support/Resistance
    if show_sr:
        for lvl in detect_support_resistance(df_clean):
            fig.add_hline(y=lvl, line=dict(color="purple", width=1, dash="dot"))

    # Market Structure Labels
    for dt, r in df_clean.iterrows():
        s = r["Structure"]
        if s in ["HH", "HL", "LH", "LL"]:
            color = "green" if s in ["HH", "HL"] else "red"
            y = r["High"] * 1.02 if "H" in s else r["Low"] * 0.98

            fig.add_annotation(
                x=dt, y=y, text=s,
                showarrow=True, arrowhead=2,
                arrowcolor=color, font=dict(color=color, size=11)
            )

    # EMA Convergence
    conv = check_ema_convergence(df_clean)
    if conv:
        fig.add_annotation(
            x=df_clean.index[-1],
            y=df_clean["Close"].iloc[-1],
            text="<br>".join(conv),
            bgcolor="yellow",
            opacity=0.5,
            showarrow=True,
            ax=30, ay=-60
        )

    # ============================================================
    #                        VOLUME PANEL
    # ============================================================

    fig.add_trace(go.Bar(
        x=df.index, y=df["Volume_Scaled"],
        name=f"Volume ({volume_unit})",
        marker_color="gray", opacity=0.45,
        hovertemplate="Volume: %{y:.10f}<extra></extra>"
    ), row=2, col=1)

    fig.add_trace(go.Scatter(
        x=df.index, y=df["Vol_MA20_Scaled"],
        name=f"Vol MA20 ({volume_unit})",
        line=dict(color="purple", width=2),
        hovertemplate="Vol MA20: %{y:.10f}<extra></extra>"
    ), row=2, col=1)

    fig.update_yaxes(title=f"Volume ({volume_unit})", row=2, col=1)

    # ============================================================
    #                           RSI PANEL
    # ============================================================

    row_cursor = 3

    if include_rsi:
        fig.add_trace(go.Scatter(
            x=df.index, y=df["RSI"],
            name="RSI(14)", line=dict(color="cyan", width=1.4),
            hovertemplate="RSI: %{y:.10f}<extra></extra>"
        ), row=row_cursor, col=1)

        fig.add_hrect(
            y0=30, y1=70,
            fillcolor="gray", opacity=0.15, line_width=0,
            row=row_cursor, col=1
        )

        fig.update_yaxes(title="RSI", row=row_cursor, col=1)
        row_cursor += 1

    # ============================================================
    #                        MACD PANEL
    # ============================================================

    if include_macd:

        fig.add_trace(go.Bar(
            x=df.index, y=df["MACD_hist"],
            name="MACD Hist", marker_color="gray",
            hovertemplate="Hist: %{y:.10f}<extra></extra>"
        ), row=row_cursor, col=1)

        fig.add_trace(go.Scatter(
            x=df.index, y=df["MACD"],
            name="MACD", line=dict(color="blue", width=1.4),
            hovertemplate="MACD: %{y:.10f}<extra></extra>"
        ), row=row_cursor, col=1)

        fig.add_trace(go.Scatter(
            x=df.index, y=df["MACD_signal"],
            name="Signal", line=dict(color="red", width=1.4),
            hovertemplate="Signal: %{y:.10f}<extra></extra>"
        ), row=row_cursor, col=1)

        fig.update_yaxes(title="MACD", row=row_cursor, col=1)

    # ============================================================
    #                        LAYOUT
    # ============================================================

    fig.update_layout(
        title=f"{ticker} — Multi-Panel Analysis",
        height=1200,
        hovermode="x unified",
        margin=dict(t=55, b=40),
        legend=dict(x=0.01, y=0.99)
    )

    # Force decimals everywhere
    fig.update_yaxes(tickformat=".10f")

    fig.show()


# ============================================================
#                           MAIN
# ============================================================

def main():

    print("\n=== Crypto Analyzer v3.5 ===")
    ticker = input("Ticker (BTC-USD, ETH-USD, SOL-USD): ").strip()
    interval = input("Interval (1d, 4h, 1h, 15m): ").strip()

    df = yf.download(ticker, interval=interval, period="max", auto_adjust=False)

    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    df = df.dropna()

    df = calculate_indicators(df)
    df = detect_market_structure(df)

    df, volume_unit = scale_volume(df)

    print("\n=== Volume (Last 5, scaled) ===")
    print(df[["Volume_Scaled", "Vol_MA20_Scaled"]].tail())

    print(summarize_market_structure(df))

    print("\nChart Mode:")
    print("1 = Price + EMAs + Volume")
    print("2 = + RSI")
    print("3 = + MACD")
    print("4 = + RSI + MACD")
    print("5 = Price + EMAs Only")
    print("6 = Volume Only")
    print("7 = EVERYTHING")
    mode = input("Choose (1-7): ").strip()

    df = apply_zoom(df)

    show_sr = input("\nShow Support/Resistance? (1=Yes, 2=No): ").strip() == "1"

    plot_chart(df, ticker, show_sr, mode, volume_unit)


# ============================================================
# RUN
# ============================================================

if __name__ == "__main__":
    main()

