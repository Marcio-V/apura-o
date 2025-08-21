# app.py
# ------------------------------------------------------------
# Dashboard de Day Trade - Streamlit
# Autor: analista sênior de dados (Python)
# Requisitos: streamlit, pandas, numpy, yfinance, plotly
# ------------------------------------------------------------

import io
import sys
import traceback
from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
import streamlit as st
import yfinance as yf

# -----------------------------
# Configuração geral da página
# -----------------------------
st.set_page_config(
    page_title="Dashboard Day Trade",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ============================
# Utilidades de formatação PT-BR
# ============================

def br_currency(x) -> str:
    """Formata números em moeda brasileira para exibição (não afeta cálculos)."""
    try:
        return f"R$ {x:,.2f}".replace(",", "X").replace(".", ",").replace("X", ".")
    except Exception:
        return "R$ 0,00"

def br_percent(x, decimals=2) -> str:
    try:
        return f"{x*100:.{decimals}f}%".replace(".", ",")
    except Exception:
        return "0,00%"

def to_datetime_day(series):
    """Converte para datetime (apenas data) com tolerância a formatos PT-BR."""
    s = pd.to_datetime(series, dayfirst=True, errors="coerce")
    return s.dt.floor("D")

def to_numeric_pt(series):
    """Converte strings com vírgula para float; mantém números como estão."""
    if pd.api.types.is_numeric_dtype(series):
        return pd.to_numeric(series, errors="coerce")
    # troca vírgula por ponto e remove separador de milhar
    s = series.astype(str).str.replace(".", "", regex=False).str.replace(",", ".", regex=False)
    return pd.to_numeric(s, errors="coerce")

# ============================
# Geração de dados sintéticos
# ============================
def make_synthetic_data(n_days: int = 90, seed: int = 42) -> pd.DataFrame:
    """
    Cria dados sintéticos mínimos que respeitam o esquema solicitado:
    Colunas: Movimentação, Liquidação, Histórico, Valor, Saldo
    - Movimentação/Liquidação: datas diárias
    - Histórico: operações variadas
    - Valor: P&L diário em R$
    - Saldo: cumulativo para fins informativos
    """
    rng = np.random.default_rng(seed)
    end = datetime.today().date()
    start = end - timedelta(days=n_days - 1)
    dates = pd.date_range(start, end, freq="D")

    # Simulamos resultados diários com média levemente positiva e alguma volatilidade
    daily_pnl = rng.normal(loc=200.0, scale=1200.0, size=len(dates)).round(2)
    # Alguns dias sem movimentação (0)
    mask_zero = rng.choice([0, 1], size=len(dates), p=[0.8, 0.2]).astype(bool)
    daily_pnl[mask_zero] = 0.0

    # Para simular múltiplas linhas por dia, quebramos alguns P&Ls em 2-3 linhas
    rows = []
    saldo = 0.0
    historicos_pool = ["WIN DayTrade", "WDO DayTrade", "Ação Long", "Ação Short", "Ajuste", "Taxa/Emol."]
    for d, pnl in zip(dates, daily_pnl):
        if pnl == 0:
            # coloque uma linha neutra para manter a aparência
            historico = rng.choice(historicos_pool)
            rows.append([d, d, historico, 0.0, saldo])
            continue
        parts = rng.integers(1, 4)  # 1 a 3 linhas
        # Garante soma final = pnl
        values = rng.normal(loc=pnl/parts, scale=abs(pnl)/parts/2, size=parts)
        # Ajuste a soma
        diff = pnl - values.sum()
        values[0] += diff
        for v in values:
            saldo += float(v)
            hist = rng.choice(historicos_pool)
            rows.append([d, d, hist, float(np.round(v, 2)), float(np.round(saldo, 2))])

    df = pd.DataFrame(rows, columns=["Movimentação", "Liquidação", "Histórico", "Valor", "Saldo"])
    return df

# ============================
# Ingestão e pré-processamento
# ============================
REQUIRED_COLS = ["movimentação", "liquidação", "histórico", "valor", "saldo"]

def normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Normaliza nomes: strip + casefold (minúsculas, sem acentos diferenciam)."""
    mapping = {c: c.strip().casefold() for c in df.columns}
    df = df.rename(columns=mapping)
    return df

def validate_columns(df: pd.DataFrame):
    missing = [c for c in REQUIRED_COLS if c not in df.columns]
    if missing:
        st.error(f"As seguintes colunas obrigatórias não foram encontradas no arquivo: {missing}")
        st.stop()

def load_uploaded_excel(file) -> pd.DataFrame:
    """Carrega Excel enviado, valida e aplica conversões solicitadas."""
    df = pd.read_excel(file)
    df = normalize_columns(df)
    validate_columns(df)
    # Remover linhas totalmente vazias
    df = df.dropna(how="all")
    # Conversões de tipos
    df["Movimentação"] = to_datetime_day(df["movimentação"])
    df["Liquidação"] = to_datetime_day(df["liquidação"])
    df["Histórico"] = df["histórico"].astype(str).str.strip()
    df["Valor"] = to_numeric_pt(df["valor"])
    df["Saldo"] = to_numeric_pt(df["saldo"])
    # Ordenar por data de movimentação
    df = df.sort_values("Movimentação").reset_index(drop=True)
    # Manter apenas colunas no padrão exibido
    df = df[["Movimentação", "Liquidação", "Histórico", "Valor", "Saldo"]]
    return df

def load_ibov_from_upload(file) -> pd.Series:
    """Carrega série do índice de um Excel/CSV (datas e close)."""
    try:
        if str(file.name).lower().endswith(".csv"):
            raw = pd.read_csv(file)
        else:
            raw = pd.read_excel(file)
        raw = normalize_columns(raw)
        # Tentar identificar colunas de data e preço (close)
        date_col = next((c for c in raw.columns if "date" in c or "data" in c), None)
        close_col = next((c for c in raw.columns if "close" in c or "fech" in c), None)
        if date_col is None or close_col is None:
            st.warning("Não foi possível identificar colunas de data e fechamento na série do índice. Esperado algo como 'Date' e 'Close'.")
            return None
        s = pd.Series(
            pd.to_numeric(raw[close_col], errors="coerce").values,
            index=pd.to_datetime(raw[date_col], dayfirst=True, errors="coerce").floor("D"),
            name="Close",
        ).dropna()
        s = s[~s.index.duplicated(keep="last")].sort_index()
        return s
    except Exception as e:
        st.warning(f"Falha ao ler série do índice enviada: {e}")
        return None

# ============================
# Agregações e séries derivadas
# ============================

def reindex_full_days(df_daily: pd.DataFrame) -> pd.DataFrame:
    """Garante calendário diário contínuo e zera dias sem movimentação."""
    if df_daily.empty:
        return df_daily
    idx = pd.date_range(df_daily.index.min(), df_daily.index.max(), freq="D")
    df = df_daily.reindex(idx, fill_value=0.0)
    return df

def make_daily(df_raw: pd.DataFrame, capital_inicial: float) -> pd.DataFrame:
    """
    Cria df_daily com:
      - resultado_dia = soma de Valor por dia
      - var_diaria = resultado_dia
      - var_acumulada = soma acumulada de resultado_dia
      - retorno_diario = resultado_dia / capital_inicial
      - retorno_acumulado = (1 + retorno_diario).cumprod() - 1
    """
    g = df_raw.groupby("Movimentação", dropna=False, as_index=True)["Valor"].sum().sort_index()
    df_daily = pd.DataFrame({"resultado_dia": g})
    df_daily = reindex_full_days(df_daily)
    df_daily["var_diaria"] = df_daily["resultado_dia"]
    df_daily["var_acumulada"] = df_daily["resultado_dia"].cumsum()
    # Evita divisão por zero
    cap = capital_inicial if capital_inicial and capital_inicial != 0 else 1.0
    df_daily["retorno_diario"] = df_daily["resultado_dia"] / cap
    df_daily["retorno_acumulado"] = (1 + df_daily["retorno_diario"]).cumprod() - 1
    return df_daily

def compute_kpis(df_daily: pd.DataFrame) -> dict:
    """Calcula KPIs gerais conforme especificação."""
    resultado_bruto = float(df_daily["resultado_dia"].sum())
    resultado_liquido = resultado_bruto if resultado_bruto > 0 else 0.0
    ir = 0.20 * resultado_bruto if resultado_bruto > 0 else 0.0

    # Para créditos/débitos totais, usamos a série original de resultado_dia (já soma do dia)
    credits = float(df_daily.loc[df_daily["resultado_dia"] > 0, "resultado_dia"].sum())
    debits = float(df_daily.loc[df_daily["resultado_dia"] < 0, "resultado_dia"].sum())
    saldo = credits + debits  # deve coincidir com resultado_bruto

    dias_positivos = int((df_daily["resultado_dia"] > 0).sum())
    dias_negativos = int((df_daily["resultado_dia"] < 0).sum())
    dias_totais = int(len(df_daily))

    media_ganhos = float(df_daily.loc[df_daily["resultado_dia"] > 0, "resultado_dia"].mean() or 0.0)
    media_perdas = float(df_daily.loc[df_daily["resultado_dia"] < 0, "resultado_dia"].mean() or 0.0)

    max_gain = float(df_daily["resultado_dia"].max() if not df_daily.empty else 0.0)
    max_loss = float(df_daily["resultado_dia"].min() if not df_daily.empty else 0.0)
    menor_pos = float(df_daily.loc[df_daily["resultado_dia"] > 0, "resultado_dia"].min() or 0.0)

    return {
        "resultado_bruto": resultado_bruto,
        "resultado_liquido": resultado_liquido,
        "ir": ir,
        "creditos": credits,
        "debitos": debits,
        "saldo": saldo,
        "dias_positivos": dias_positivos,
        "dias_negativos": dias_negativos,
        "dias_totais": dias_totais,
        "media_ganhos": media_ganhos,
        "media_perdas": media_perdas,
        "max_gain": max_gain,
        "max_loss": max_loss,
        "menor_pos": menor_pos,
    }

# ============================
# Índice de referência (IBOV)
# ============================
def fetch_index_series(ticker: str, start, end) -> pd.Series:
    """
    Baixa cotações diárias (fechamento ajustado) via yfinance para o intervalo.
    Retorna uma Série com índice datetime e valores de fechamento.
    """
    data = yf.download(ticker, start=start, end=end + timedelta(days=1), progress=False, auto_adjust=True)
    if data is None or data.empty:
        return pd.Series(dtype=float)
    s = data["Close"].copy()
    s = s[~s.index.duplicated(keep="last")].sort_index()
    s.index = s.index.tz_localize(None).floor("D")
    return s

def compute_index_curves(price_series: pd.Series, df_daily: pd.DataFrame, capital_inicial: float):
    """
    Calcula:
      - ret_ibov_diario (pct change)
      - ibov_acum (1 + ret).cumprod()
      - curva_estrategia_rs = cap * (1 + retorno_acumulado)
      - curva_ibov_rs = cap * ibov_acum
    """
    if price_series is None or price_series.empty:
        return None

    # Reindexa a série do índice ao calendário de df_daily (dias corridos)
    s = price_series.reindex(df_daily.index).ffill().bfill()
    ret_ibov_diario = s.pct_change().fillna(0.0)
    ibov_acum = (1 + ret_ibov_diario).cumprod()

    curva_estrategia_rs = capital_inicial * (1 + df_daily["retorno_acumulado"])
    curva_ibov_rs = capital_inicial * ibov_acum

    return {
        "ret_ibov_diario": ret_ibov_diario,
        "ibov_acum": ibov_acum,
        "curva_estrategia_rs": curva_estrategia_rs,
        "curva_ibov_rs": curva_ibov_rs,
    }

# ============================
# Drawdown (Underwater)
# ============================
def compute_drawdown(equity_curve: pd.Series) -> pd.Series:
    """Drawdown como (valor / cummax - 1)."""
    if equity_curve is None or equity_curve.empty:
        return pd.Series(dtype=float)
    cummax = equity_curve.cummax()
    dd = (equity_curve / cummax) - 1.0
    return dd

# ============================
# Resumos mensais
# ============================
def make_monthly(df_daily: pd.DataFrame, capital_inicial: float) -> pd.DataFrame:
    """
    Gera df_monthly (index AAAA-MM) com:
      - resultado_mes = soma resultado_dia
      - retorno_mes = resultado_mes / capital_inicial
      - acumulado_rs = soma acumulada de resultado_mes
      - retorno_acumulado_mes = (1 + retorno_mes).cumprod() - 1
    """
    if df_daily.empty:
        return pd.DataFrame()

    df = df_daily.copy()
    df["year_month"] = df.index.to_period("M")
    grp = df.groupby("year_month")["resultado_dia"].sum()

    dfm = pd.DataFrame({"resultado_mes": grp})
    cap = capital_inicial if capital_inicial and capital_inicial != 0 else 1.0
    dfm["retorno_mes"] = dfm["resultado_mes"] / cap
    dfm["acumulado_rs"] = dfm["resultado_mes"].cumsum()
    dfm["retorno_acumulado_mes"] = (1 + dfm["retorno_mes"]).cumprod() - 1
    dfm.index = dfm.index.astype(str)  # AAAA-MM
    return dfm

# ============================
# Plot functions (Plotly)
# ============================
def plot_daily_bars(df_daily: pd.DataFrame):
    """Barras de resultado_dia com cores por sinal."""
    if df_daily.empty:
        return go.Figure()
    vals = df_daily["resultado_dia"]
    colors = np.where(vals >= 0, "green", "red")  # cores definidas no gráfico
    fig = go.Figure()
    fig.add_bar(x=df_daily.index, y=vals, marker_color=colors, name="Resultado do dia (R$)")
    fig.update_layout(
        title="Resultados Diários (R$)",
        xaxis_title="Data",
        yaxis_title="R$",
        hovermode="x unified",
        margin=dict(l=10, r=10, t=50, b=10),
    )
    return fig

def plot_equity_vs_index(curva_estrategia_rs: pd.Series, curva_ibov_rs: pd.Series):
    """Comparativo Estratégia vs IBOV (R$)."""
    fig = go.Figure()
    if curva_estrategia_rs is not None and not curva_estrategia_rs.empty:
        fig.add_scatter(x=curva_estrategia_rs.index, y=curva_estrategia_rs.values, mode="lines", name="Estratégia (R$)")
    if curva_ibov_rs is not None and not curva_ibov_rs.empty:
        fig.add_scatter(x=curva_ibov_rs.index, y=curva_ibov_rs.values, mode="lines", name="IBOV (R$)")
    fig.update_layout(
        title="Curva Estratégia vs IBOV (R$)",
        xaxis_title="Data",
        yaxis_title="R$",
        hovermode="x unified",
        margin=dict(l=10, r=10, t=50, b=10),
    )
    return fig

def plot_underwater(drawdown: pd.Series):
    """Gráfico Underwater (área negativa)."""
    fig = go.Figure()
    if drawdown is not None and not drawdown.empty:
        fig.add_scatter(
            x=drawdown.index,
            y=drawdown.values,
            mode="lines",
            fill="tozeroy",  # área até zero
            name="Drawdown",
        )
    fig.update_layout(
        title="Drawdown (Underwater)",
        xaxis_title="Data",
        yaxis_title="%",
        hovermode="x unified",
        margin=dict(l=10, r=10, t=50, b=10),
        yaxis_tickformat=".0%",
    )
    return fig

def plot_cumulative_return(df_daily: pd.DataFrame):
    """Linha de retorno acumulado (%) da estratégia."""
    fig = go.Figure()
    if not df_daily.empty:
        fig.add_scatter(
            x=df_daily.index,
            y=df_daily["retorno_acumulado"].values,
            mode="lines",
            name="Retorno acumulado",
        )
    fig.update_layout(
        title="Rentabilidade Acumulada (%)",
        xaxis_title="Data",
        yaxis_title="%",
        hovermode="x unified",
        margin=dict(l=10, r=10, t=50, b=10),
        yaxis_tickformat=".1%",
    )
    return fig

def plot_monthly(dfm: pd.DataFrame):
    """Barras de resultado do mês (R$) + linha de retorno acumulado (%) no mês."""
    fig = go.Figure()
    if dfm.empty:
        return fig
    fig.add_bar(x=dfm.index, y=dfm["resultado_mes"], name="Resultado do mês (R$)")
    fig.add_scatter(
        x=dfm.index,
        y=dfm["retorno_acumulado_mes"],
        mode="lines+markers",
        name="Retorno acumulado (%)",
        yaxis="y2",
    )
    fig.update_layout(
        title="Resumo Mensal",
        xaxis_title="Mês",
        yaxis_title="R$",
        yaxis2=dict(title="%", overlaying="y", side="right", tickformat=".1%"),
        barmode="group",
        hovermode="x unified",
        margin=dict(l=10, r=10, t=50, b=10),
    )
    return fig

# ============================
# Filtros
# ============================
def filter_by_date_and_hist(df_raw: pd.DataFrame, date_range, historicos):
    """Aplica filtros por data e histórico."""
    df = df_raw.copy()
    if date_range is not None:
        start, end = pd.to_datetime(date_range[0]).floor("D"), pd.to_datetime(date_range[1]).floor("D")
        df = df[(df["Movimentação"] >= start) & (df["Movimentação"] <= end)]
    if historicos:
        df = df[df["Histórico"].isin(historicos)]
    return df

# ============================
# Layout / UI
# ============================

st.title("📊 Dashboard de Operações de Day Trade")
st.caption("Suba o Excel com as colunas: **Movimentação**, **Liquidação**, **Histórico**, **Valor** e **Saldo**. O app cria séries diárias/mensais, KPIs e gráficos, e compara com IBOVESPA.")

with st.sidebar:
    st.header("⚙️ Parâmetros")
    st.write("Carregue seus dados ou use um exemplo sintético.")
    uploaded = st.file_uploader("Upload do Excel (.xlsx)", type=["xlsx"])
    use_sample = st.checkbox("Usar dados sintéticos de exemplo", value=(uploaded is None))

    st.divider()
    capital_inicial = st.number_input(
        "Capital inicial (R$)",
        min_value=0.0,
        value=60000.0,
        step=1000.0,
        format="%.2f",
        help="Usado para calcular retornos (resultado / capital) e curvas em R$.",
    )
    ticker = st.text_input("Ticker do índice (yfinance)", value="^BVSP", help="Padrão: ^BVSP (IBOV)")

    st.divider()
    st.subheader("📥 Série do índice (opcional)")
    st.write("Se o download do índice falhar (sem internet) você pode enviar uma série (Date, Close).")
    uploaded_index = st.file_uploader("Upload série do índice (CSV/XLSX)", type=["csv", "xlsx"], key="idx_upl")

# Dados: carregamento/geração
try:
    if uploaded is not None:
        df_raw = load_uploaded_excel(uploaded)
    elif use_sample:
        df_raw = make_synthetic_data()
    else:
        st.info("Envie um arquivo Excel ou marque 'Usar dados sintéticos de exemplo'.")
        st.stop()
except Exception as e:
    st.error("Erro ao carregar os dados. Verifique o formato do arquivo.")
    with st.expander("Detalhes do erro"):
        st.code("".join(traceback.format_exception(*sys.exc_info())))
    st.stop()

# Filtros disponíveis (Histórico)
hist_options = sorted(df_raw["Histórico"].dropna().unique().tolist())
min_date, max_date = df_raw["Movimentação"].min(), df_raw["Movimentação"].max()
default_start = min_date
default_end = max_date

# Controles de filtro no topo (fora da sidebar para fácil acesso)
col_f1, col_f2 = st.columns(2)
with col_f1:
    date_range = st.slider(
        "Intervalo de datas (Movimentação)",
        min_value=min_date.to_pydatetime(),
        max_value=max_date.to_pydatetime(),
        value=(default_start.to_pydatetime(), default_end.to_pydatetime()),
        format="DD/MM/YYYY",
    )
with col_f2:
    selected_hist = st.multiselect("Filtro por Histórico (opcional)", options=hist_options, default=[])

# Aplica filtros
df_filtered = filter_by_date_and_hist(df_raw, date_range, selected_hist)

# Avisos de borda
if df_filtered.empty:
    st.warning("Nenhuma linha após os filtros selecionados.")
    st.stop()

# Série diária
df_daily = make_daily(df_filtered, capital_inicial)

# KPIs
kpis = compute_kpis(df_daily)

# -----------------------------
# Cards de KPI
# -----------------------------
st.subheader("Indicadores Gerais")
k1, k2, k3, k4, k5, k6 = st.columns(6)
k1.metric("Resultado bruto", br_currency(kpis["resultado_bruto"]))
k2.metric("Créditos totais", br_currency(kpis["creditos"]))
k3.metric("Débitos totais", br_currency(kpis["debitos"]))
k4.metric("Saldo (Bruto)", br_currency(kpis["saldo"]))
k5.metric("Dias +", f'{kpis["dias_positivos"]} / {kpis["dias_totais"]}')
k6.metric("Dias -", f'{kpis["dias_negativos"]} / {kpis["dias_totais"]}')

# Linha secundária com métricas adicionais
k7, k8, k9, k10 = st.columns(4)
k7.metric("Média ganhos/dia", br_currency(kpis["media_ganhos"]))
k8.metric("Média perdas/dia", br_currency(kpis["media_perdas"]))
k9.metric("Maior ganho (dia)", br_currency(kpis["max_gain"]))
k10.metric("Maior perda (dia)", br_currency(kpis["max_loss"]))

# Resultado líquido e IR só se Resultado bruto > 0
if kpis["resultado_bruto"] > 0:
    k11, k12 = st.columns(2)
    k11.metric("Resultado líquido (cond.)", br_currency(kpis["resultado_liquido"]))
    k12.metric("IR (20% cond.)", br_currency(kpis["ir"]))
else:
    st.info("Resultado líquido e IR (20%) só se aplicam quando o Resultado bruto é positivo.")

st.divider()

# -----------------------------
# Comparativo com IBOVESPA
# -----------------------------
st.subheader("Comparativo com IBOVESPA (R$)")
idx_data = None
ibov_fetch_ok = False
try:
    idx_data = fetch_index_series(ticker, df_daily.index.min().date(), df_daily.index.max().date())
    ibov_fetch_ok = not idx_data.empty
except Exception:
    ibov_fetch_ok = False

if not ibov_fetch_ok and uploaded_index is not None:
    idx_data = load_ibov_from_upload(uploaded_index)
    ibov_fetch_ok = idx_data is not None and not idx_data.empty

if not ibov_fetch_ok:
    st.warning("Não foi possível obter a série do índice (talvez sem internet). Envie uma série do índice na sidebar para habilitar o comparativo.")
    curvas = None
else:
    curvas = compute_index_curves(idx_data, df_daily, capital_inicial)

# -----------------------------
# Gráficos principais (4)
# -----------------------------
st.subheader("Gráficos Principais")

g1, g2 = st.columns(2)
with g1:
    # Drawdown precisa da curva da estratégia em R$
    curva_estrategia_rs = capital_inicial * (1 + df_daily["retorno_acumulado"])
    dd = compute_drawdown(curva_estrategia_rs)
    fig_dd = plot_underwater(dd)
    st.plotly_chart(fig_dd, use_container_width=True)

with g2:
    # Estratégia vs IBOV em R$
    if curvas is not None:
        fig_eq = plot_equity_vs_index(curvas["curva_estrategia_rs"], curvas["curva_ibov_rs"])
    else:
        fig_eq = plot_equity_vs_index(curva_estrategia_rs, None)
    st.plotly_chart(fig_eq, use_container_width=True)

g3, g4 = st.columns(2)
with g3:
    fig_bars = plot_daily_bars(df_daily)
    st.plotly_chart(fig_bars, use_container_width=True)

with g4:
    fig_ret = plot_cumulative_return(df_daily)
    st.plotly_chart(fig_ret, use_container_width=True)

st.divider()

# -----------------------------
# Tabela e gráfico mensal
# -----------------------------
st.subheader("Tabela e Gráfico Mensal")

df_monthly = make_monthly(df_daily, capital_inicial)

if df_monthly.empty or df_daily["resultado_dia"].abs().sum() == 0:
    st.info("Sem resultados diferentes de zero para compor o resumo mensal. Os gráficos e tabelas consideram dias sem movimentação como 0.")
else:
    # Tabela com formatos amigáveis PT-BR
    dfm_show = df_monthly.copy()
    dfm_show["resultado_mes_fmt"] = dfm_show["resultado_mes"].map(br_currency)
    dfm_show["retorno_mes_fmt"] = dfm_show["retorno_mes"].map(lambda x: br_percent(x, 2))
    dfm_show["acumulado_rs_fmt"] = dfm_show["acumulado_rs"].map(br_currency)
    dfm_show["retorno_acumulado_mes_fmt"] = dfm_show["retorno_acumulado_mes"].map(lambda x: br_percent(x, 2))
    dfm_show = dfm_show[[
        "resultado_mes_fmt", "retorno_mes_fmt", "acumulado_rs_fmt", "retorno_acumulado_mes_fmt"
    ]].rename(columns={
        "resultado_mes_fmt": "Resultado do mês (R$)",
        "retorno_mes_fmt": "Retorno do mês (%)",
        "acumulado_rs_fmt": "Acumulado (R$)",
        "retorno_acumulado_mes_fmt": "Retorno acumulado (%)",
    })
    st.dataframe(dfm_show, use_container_width=True)

    fig_m = plot_monthly(df_monthly)
    st.plotly_chart(fig_m, use_container_width=True)

st.divider()

# -----------------------------
# Exportações (CSV)
# -----------------------------
st.subheader("Exportar Dados")

# df_daily com exibição PT-BR (extra) sem afetar cálculos
df_daily_show = df_daily.copy()
df_daily_show.index.name = "Data"
df_daily_show_reset = df_daily_show.reset_index().rename(columns={"index": "Data"})
# Colunas formatadas para exibição na tela (mantemos os originais para CSV)
df_daily_fmt = df_daily_reset_fmt = df_daily_show_reset.copy()
df_daily_fmt["Data"] = df_daily_fmt["Data"].dt.strftime("%d/%m/%Y")
df_daily_fmt["resultado_dia_fmt"] = df_daily_fmt["resultado_dia"].map(br_currency)
df_daily_fmt["var_diaria_fmt"] = df_daily_fmt["var_diaria"].map(br_currency)
df_daily_fmt["var_acumulada_fmt"] = df_daily_fmt["var_acumulada"].map(br_currency)
df_daily_fmt["retorno_diario_fmt"] = df_daily_fmt["retorno_diario"].map(lambda x: br_percent(x, 2))
df_daily_fmt["retorno_acumulado_fmt"] = df_daily_fmt["retorno_acumulado"].map(lambda x: br_percent(x, 2))
df_daily_fmt = df_daily_fmt[[
    "Data", "resultado_dia_fmt", "var_diaria_fmt", "var_acumulada_fmt", "retorno_diario_fmt", "retorno_acumulado_fmt"
]].rename(columns={
    "resultado_dia_fmt": "Resultado do dia (R$)",
    "var_diaria_fmt": "Variação diária (R$)",
    "var_acumulada_fmt": "Variação acumulada (R$)",
    "retorno_diario_fmt": "Retorno diário (%)",
    "retorno_acumulado_fmt": "Retorno acumulado (%)",
})
st.dataframe(df_daily_fmt, use_container_width=True)

# Botões de download (CSV puros com números brutos)
csv_daily = df_daily_show_reset.to_csv(index=False).encode("utf-8")
csv_monthly = df_monthly.reset_index().rename(columns={"index": "mes"}).to_csv(index=False).encode("utf-8")

c1, c2 = st.columns(2)
with c1:
    st.download_button(
        label="⬇️ Baixar df_daily (CSV)",
        data=csv_daily,
        file_name="df_daily.csv",
        mime="text/csv",
    )
with c2:
    st.download_button(
        label="⬇️ Baixar df_monthly (CSV)",
        data=csv_monthly,
        file_name="df_monthly.csv",
        mime="text/csv",
    )

# -----------------------------
# Comentários finais e validações de borda
# -----------------------------
if df_daily["resultado_dia"].abs().sum() == 0:
    st.warning("Todos os valores estão zerados após filtros. Gráficos/Tabelas podem parecer planos, mas o app não quebra.")

# Observações explicativas
with st.expander("🧠 Como os cálculos são feitos (explicação)"):
    st.markdown(
        """
**Série temporal raiz (df_daily)**  
- `resultado_dia` = soma de **Valor** por `Movimentação` (diário).  
- `var_diaria` = `resultado_dia`.  
- `var_acumulada` = soma acumulada de `resultado_dia`.  
- `retorno_diario` = `resultado_dia / capital_inicial`.  
- `retorno_acumulado` = `(1 + retorno_diario).cumprod() - 1`.  
- Dias sem movimentação são reindexados como 0.

**Indicadores gerais (KPIs)**  
- *Resultado bruto* = soma de todos os `resultado_dia`.  
- *Resultado líquido* = igual ao bruto apenas se bruto > 0; senão, 0.  
- *IR (20%)* = 20% do bruto apenas se bruto > 0; senão, 0.  
- *Créditos totais* = soma dos `resultado_dia` > 0.  
- *Débitos totais* = soma dos `resultado_dia` < 0.  
- *Saldo* = créditos + débitos (= resultado bruto).  
- *Dias positivos/negativos/totais* conforme contagens.  
- *Médias* considerando somente valores > 0 (ganhos) e < 0 (perdas).  
- *Max gain / Max loss* = extremos de `resultado_dia`.  
- *Menor resultado positivo* também é apresentado nos detalhes internos.

**Comparativo com IBOV**  
- `ret_ibov_diario` = variação percentual diária do índice.  
- `ibov_acum` = `(1 + ret_ibov_diario).cumprod()`.  
- `Estratégia (R$)` = `capital_inicial * (1 + retorno_acumulado)`.  
- `IBOV (R$)` = `capital_inicial * ibov_acum`.  
- *Drawdown* = `(curva / cummax) - 1`.

**Mensal (df_monthly)**  
- `resultado_mes` = soma de `resultado_dia` no mês.  
- `retorno_mes` = `resultado_mes / capital_inicial`.  
- `acumulado_rs` = acumulado de `resultado_mes`.  
- `retorno_acumulado_mes` = `(1 + retorno_mes).cumprod() - 1`.  
        """
    )
