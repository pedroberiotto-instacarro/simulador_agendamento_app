# app_streamlit.py
# -*- coding: utf-8 -*-
"""
Streamlit – Simulador interativo: ad_cost -> agendamentos por semana e tipo_campanha
Agora com histórico (observado) + previsão no mesmo gráfico e marcador da fronteira.
"""

from __future__ import annotations
import pandas as pd
import numpy as np
from typing import Dict, Tuple
import altair as alt
import streamlit as st
from sklearn.linear_model import LinearRegression

# --------------------------- UTIL ---------------------------

def _parse_semana_inicio(serie_semana: pd.Series) -> pd.Series:
    s = serie_semana.astype(str)
    ini = pd.to_datetime(s.str.split('/').str[0], errors='coerce')
    return ini

@st.cache_data(show_spinner=False)
def preparar_historico(df_raw: pd.DataFrame) -> Tuple[pd.DataFrame, np.ndarray, pd.Timestamp]:
    """
    Normaliza, agrega por semana x tipo, completa grade e cria features.
    Retorna:
      - full: grade semanal completa (histórico) com agendamentos/ad_cost
      - tipos: array de tipos
      - last_week: última semana observada (fronteira do forecast)
    """
    req = {'semana', 'tipo_campanha', 'ad_cost', 'agendamentos'}
    falt = list(req - set(df_raw.columns))
    if falt:
        raise ValueError(f"CSV deve conter colunas {sorted(req)}; faltando: {falt}")

    df = df_raw.copy()
    df['semana_dt'] = _parse_semana_inicio(df['semana'])
    df = df.dropna(subset=['semana_dt', 'tipo_campanha'])

    weekly = df.groupby(['semana_dt', 'tipo_campanha'], as_index=False).agg(
        ad_cost=('ad_cost', 'sum'),
        agendamentos=('agendamentos', 'sum')
    )

    all_weeks = pd.date_range(weekly['semana_dt'].min(), weekly['semana_dt'].max(), freq='W-MON')
    tipos = weekly['tipo_campanha'].unique()

    grid = (pd.DataFrame({'semana_dt': all_weeks, 'key': 1})
            .merge(pd.DataFrame({'tipo_campanha': tipos, 'key': 1}), on='key')
            .drop(columns='key'))

    full = grid.merge(weekly, on=['semana_dt', 'tipo_campanha'], how='left')
    for c in ['ad_cost', 'agendamentos']:
        full[c] = full[c].fillna(0.0)

    full['weekofyear'] = full['semana_dt'].dt.isocalendar().week.astype(int)
    full['trend'] = (full['semana_dt'] - full['semana_dt'].min()).dt.days // 7
    last_week = full['semana_dt'].max()
    return full, tipos, last_week

@st.cache_data(show_spinner=False)
def treinar_modelos(full: pd.DataFrame, tipos: np.ndarray) -> Tuple[Dict[str, LinearRegression], Dict[str, list]]:
    modelos, design_cols = {}, {}
    for tipo in tipos:
        d = full[full['tipo_campanha'] == tipo].copy()
        if len(d) < 4:
            continue
        W = pd.get_dummies(d['weekofyear'], prefix='w', drop_first=True)
        X = pd.concat([d[['ad_cost', 'trend']].reset_index(drop=True),
                       W.reset_index(drop=True)], axis=1)
        y = d['agendamentos'].values
        mdl = LinearRegression().fit(X, y)
        modelos[str(tipo)] = mdl
        design_cols[str(tipo)] = X.columns.tolist()
    return modelos, design_cols

def construir_horizonte(full: pd.DataFrame, semanas: int) -> pd.DataFrame:
    last_week = full['semana_dt'].max()
    futuras = pd.date_range(last_week + pd.Timedelta(weeks=1), periods=semanas, freq='W-MON')
    return pd.DataFrame({'semana': futuras})

def baseline_from_history(full: pd.DataFrame) -> float:
    last_week = full['semana_dt'].max()
    recent8 = full[full['semana_dt'] > last_week - pd.Timedelta(weeks=8)]
    return float(recent8['ad_cost'].median()) if len(recent8) else float(full['ad_cost'].median())

def prever(full: pd.DataFrame,
           tipos: np.ndarray,
           modelos: Dict[str, LinearRegression],
           design_cols: Dict[str, list],
           cenario_df: pd.DataFrame) -> pd.DataFrame:
    scen = cenario_df.copy()
    scen['semana'] = pd.to_datetime(scen['semana'])
    scen['weekofyear'] = scen['semana'].dt.isocalendar().week.astype(int)
    scen['trend'] = (scen['semana'] - full['semana_dt'].min()).dt.days // 7

    preds = []
    for tipo in tipos:
        t = str(tipo)
        if t not in modelos:
            continue
        cols = design_cols[t]
        W = pd.get_dummies(scen['weekofyear'], prefix='w', drop_first=True)
        X = pd.concat([scen[['ad_cost', 'trend']].reset_index(drop=True),
                       W.reset_index(drop=True)], axis=1)
        for c in cols:
            if c not in X.columns:
                X[c] = 0
        X = X[cols]
        yhat = modelos[t].predict(X)
        part = pd.DataFrame({
            'semana': scen['semana'],
            'tipo_campanha': t,
            'ad_cost': scen['ad_cost'],
            'agendamentos_previstos': np.maximum(0, yhat)
        })
        preds.append(part)
    if not preds:
        return pd.DataFrame(columns=['semana', 'tipo_campanha', 'ad_cost', 'agendamentos_previstos'])
    return pd.concat(preds, ignore_index=True)

def montar_series_plot(full: pd.DataFrame,
                       df_prev: pd.DataFrame,
                       tipos_sel: list[str],
                       boundary_date: pd.Timestamp) -> pd.DataFrame:
    """Cria um DF com duas séries: Histórico e Previsão, unificadas para plot."""
    # Histórico até a última semana observada
    hist = full[['semana_dt','tipo_campanha','agendamentos','ad_cost']].copy()
    hist = hist.rename(columns={'semana_dt':'semana','agendamentos':'valor'})
    hist['serie'] = 'Histórico'
    hist = hist[hist['tipo_campanha'].isin(tipos_sel)]

    # Previsão
    prev = df_prev[['semana','tipo_campanha','agendamentos_previstos','ad_cost']].copy()
    prev = prev.rename(columns={'agendamentos_previstos':'valor'})
    prev['serie'] = 'Previsão'
    prev = prev[prev['tipo_campanha'].isin(tipos_sel)]

    return pd.concat([hist, prev], ignore_index=True)

def chart_curvas(df_plot: pd.DataFrame, boundary_date: pd.Timestamp) -> alt.Chart:
    base = df_plot.sort_values('semana')

    line = alt.Chart(base).mark_line().encode(
        x=alt.X('semana:T', title='Semana'),
        y=alt.Y('valor:Q', title='Agendamentos'),
        color=alt.Color('tipo_campanha:N', title='Tipo de campanha'),
        strokeDash=alt.StrokeDash('serie:N', title='Série', sort=['Histórico','Previsão']),
        tooltip=[
            alt.Tooltip('semana:T', title='Semana'),
            alt.Tooltip('tipo_campanha:N', title='Tipo'),
            alt.Tooltip('serie:N', title='Série'),
            alt.Tooltip('valor:Q', title='Agendamentos', format=",.1f"),
            alt.Tooltip('ad_cost:Q', title='ad_cost', format=",.2f")
        ]
    ).properties(height=440)

    # Marcador da fronteira
    rule_df = pd.DataFrame({'x': [pd.to_datetime(boundary_date)]})
    rule = alt.Chart(rule_df).mark_rule(strokeDash=[6, 6], strokeWidth=2).encode(x='x:T')
    label = alt.Chart(rule_df).mark_text(dy=-8, text='Início da previsão', align='left').encode(x='x:T')

    # Faixa sombreada (opcional)
    rect = None
    if len(base) > 0:
        end_date = pd.to_datetime(base['semana'].max())
        rect_df = pd.DataFrame({'x1': [pd.to_datetime(boundary_date)], 'x2': [end_date]})
        rect = alt.Chart(rect_df).mark_rect(opacity=0.08).encode(x='x1:T', x2='x2:T')

    layers = line + rule + label
    if rect is not None:
        layers = rect + layers
    return layers.interactive()

# --------------------------- APP ---------------------------

st.set_page_config(page_title="Simulador de Agendamentos (ad_cost)", layout="wide")
st.title("Simulador interativo: ad_cost → agendamentos (Histórico + Previsão)")

with st.expander("Como funciona", expanded=False):
    st.markdown(
        "- Faça upload do **CSV histórico** (`semana`, `tipo_campanha`, `ad_cost`, `agendamentos`).\n"
        "- O gráfico mostra **Histórico (linha contínua)** + **Previsão (linha tracejada)** por `tipo_campanha`.\n"
        "- A **linha tracejada vertical** marca onde o histórico termina e a previsão começa.\n"
        "- Você pode editar o **ad_cost futuro** semana a semana."
    )

hist_file = st.file_uploader("1) Envie o CSV histórico", type=["csv"])
if hist_file is None:
    st.info("Envie um CSV para começar.")
    st.stop()

try:
    df_raw = pd.read_csv(hist_file)
    full, tipos, last_week = preparar_historico(df_raw)
except Exception as e:
    st.error(f"Erro ao processar o histórico: {e}")
    st.stop()

modelos, design_cols = treinar_modelos(full, tipos)
if len(modelos) == 0:
    st.error("Não foi possível treinar modelos (dados insuficientes).")
    st.stop()

colA, colB, colC = st.columns([1,1,2], gap="large")
with colA:
    horizonte_weeks = st.number_input("2) Horizonte (semanas)", min_value=4, max_value=260, value=156, step=4)
with colB:
    default_baseline = baseline_from_history(full)
    baseline_ui = st.number_input("Baseline ad_cost (fallback)", min_value=0.0, value=float(default_baseline), step=100.0)
with colC:
    shade_forecast = st.checkbox("Sombrear região de previsão", value=True)

cenario = construir_horizonte(full, semanas=int(horizonte_weeks))
cenario['ad_cost'] = baseline_ui

st.markdown("### 3) Edite manualmente o `ad_cost` do horizonte")
cenario_edit = st.data_editor(
    cenario,
    num_rows="fixed",
    use_container_width=True,
    hide_index=True,
    column_config={
        "semana": st.column_config.DatetimeColumn("Semana", format="YYYY-MM-DD", disabled=True),
        "ad_cost": st.column_config.NumberColumn("ad_cost", help="Impute manualmente o investimento desta semana")
    },
    key="cenario_editor",
)

df_prev = prever(full, tipos, modelos, design_cols, cenario_edit)

st.markdown("### 4) Visualize as curvas (Histórico + Previsão)")
tipos_sel = st.multiselect(
    "Filtrar tipos de campanha (opcional)",
    options=sorted(map(str, tipos)),
    default=sorted(map(str, tipos))
)

if len(df_prev) == 0 or len(tipos_sel) == 0:
    st.info("Aguardando seleção e cenário válido…")
    st.stop()

# Data de fronteira = primeira semana do horizonte (início da previsão)
boundary_date = pd.to_datetime(cenario_edit['semana'].min())

df_plot = montar_series_plot(full, df_prev, tipos_sel, boundary_date)

chart = chart_curvas(df_plot, boundary_date)

# Remover sombra se usuário desmarcar
if not shade_forecast:
    # Reconstroi sem o retângulo (usando função auxiliar simplificada)
    def chart_no_rect(df_plot, boundary_date):
        base = df_plot.sort_values('semana')
        line = alt.Chart(base).mark_line().encode(
            x=alt.X('semana:T', title='Semana'),
            y=alt.Y('valor:Q', title='Agendamentos'),
            color=alt.Color('tipo_campanha:N', title='Tipo de campanha'),
            strokeDash=alt.StrokeDash('serie:N', title='Série', sort=['Histórico','Previsão']),
            tooltip=[
                alt.Tooltip('semana:T', title='Semana'),
                alt.Tooltip('tipo_campanha:N', title='Tipo'),
                alt.Tooltip('serie:N', title='Série'),
                alt.Tooltip('valor:Q', title='Agendamentos', format=",.1f"),
                alt.Tooltip('ad_cost:Q', title='ad_cost', format=",.2f")
            ]
        ).properties(height=440)
        rule_df = pd.DataFrame({'x': [pd.to_datetime(boundary_date)]})
        rule = alt.Chart(rule_df).mark_rule(strokeDash=[6, 6], strokeWidth=2).encode(x='x:T')
        label = alt.Chart(rule_df).mark_text(dy=-8, text='Início da previsão', align='left').encode(x='x:T')
        return (line + rule + label).interactive()
    chart = chart_no_rect(df_plot, boundary_date)

st.altair_chart(chart, use_container_width=True)

st.markdown("#### Sumário (Histórico + Previsão selecionada)")
agg_hist = df_plot[df_plot['serie']=='Histórico'].groupby('tipo_campanha', as_index=False)['valor'].sum().rename(columns={'valor':'agendamentos_hist'})
agg_prev = df_plot[df_plot['serie']=='Previsão'].groupby('tipo_campanha', as_index=False).agg(
    agendamentos_prev=('valor','sum'),
    ad_cost_total=('ad_cost','sum')
)
summary = pd.merge(agg_hist, agg_prev, on='tipo_campanha', how='outer').fillna(0)
st.dataframe(summary, use_container_width=True)

st.caption("Linhas contínuas = histórico; linhas tracejadas = previsão. A linha vertical marca a fronteira.")
