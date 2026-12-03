import streamlit as st
import pandas as pd
import numpy as np
import altair as alt
import logging
from pathlib import Path
from io import BytesIO
from datetime import datetime

# -------------------------------------------------
# Configurações iniciais
# -------------------------------------------------
st.set_page_config(
    page_title="Análise de Distâncias em Excel",
    layout="wide",
    initial_sidebar_state="expanded",
)

# -------------------------------------------------
# Logger
# -------------------------------------------------
def _setup_logger() -> logging.Logger:
    logger = logging.getLogger("app_logger")
    if logger.handlers:
        return logger
    logger.setLevel(logging.INFO)

    formatter = logging.Formatter(
        "%(asctime)s - %(levelname)s - %(message)s", "%Y-%m-%d %H:%M:%S"
    )

    # console handler
    ch = logging.StreamHandler()
    ch.setLevel(logging.INFO)
    ch.setFormatter(formatter)
    logger.addHandler(ch)

    # file handler
    log_path = Path("app.log")
    fh = logging.FileHandler(log_path, encoding="utf-8")
    fh.setLevel(logging.INFO)
    fh.setFormatter(formatter)
    logger.addHandler(fh)

    return logger


log = _setup_logger()

# -------------------------------------------------
# Constantes
# -------------------------------------------------
REQUIRED_COLUMNS = []  # pode ser preenchido caso haja colunas obrigatórias
MAX_ROWS_DEFAULT = 100_000
SUPPORTED_EXT = (".xlsx", ".xls")

# -------------------------------------------------
# Funções utilitárias
# -------------------------------------------------
@st.cache_data(show_spinner=False)
def _load_excel(file: BytesIO, nrows: int | None = None) -> pd.DataFrame:
    """Carrega o Excel em DataFrame usando pandas."""
    try:
        df = pd.read_excel(file, nrows=nrows, engine="openpyxl")
        log.info(f"Arquivo carregado com {len(df)} linhas.")
        return df
    except Exception as e:
        log.error(f"Erro ao ler o Excel: {e}")
        raise ValueError(f"Não foi possível ler o arquivo Excel: {e}")


def _validate_columns(df: pd.DataFrame, cols: list[str]) -> None:
    """Verifica se as colunas selecionadas existem no DataFrame."""
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise ValueError(f"As colunas selecionadas não foram encontradas: {missing}")
    if REQUIRED_COLUMNS:
        missing_req = [c for c in REQUIRED_COLUMNS if c not in df.columns]
        if missing_req:
            raise ValueError(f"Colunas obrigatórias ausentes: {missing_req}")


def _compute_distance(
    df: pd.DataFrame, cols: list[str], metric: str
) -> pd.DataFrame:
    """Adiciona colunas de distância ao DataFrame."""
    df_res = df.copy()
    if metric == "Manhattan":
        for col in cols:
            new_name = f"Distancia_{col}"
            df_res[new_name] = df_res[col].diff().abs()
        log.info("Distâncias Manhattan calculadas.")
    #elif metric == "Euclidiana":
        # diferença quadrática entre linhas consecutivas nas colunas selecionadas
        """
        diff_sq = np.zeros(len(df_res))
        for col in cols:
            diff_sq += df_res[col].diff().fillna(0) ** 2
        df_res["Distancia_Euclidiana"] = np.sqrt(diff_sq)
        log.info("Distância Euclidiana calculada.")
        """
    elif metric == "Euclidiana":
        for col in cols:
            new_name = f"Distancia_Euclidiana_{col}"
            df_res[new_name] = df_res[col].diff().abs()

        log.info("Distâncias calculadas separadamente para cada coluna.")
    else:
        raise ValueError("Tipo de métrica desconhecido.")
    return df_res


def _calc_statistics(df: pd.DataFrame, distance_cols: list[str]) -> dict:
    """Retorna estatísticas básicas para cada coluna de distância."""
    stats = {}
    for col in distance_cols:
        series = df[col].dropna()
        stats[col] = {
            "Média": series.mean(),
            "Desvio padrão": series.std(),
            "Mínimo": series.min(),
            "Máximo": series.max(),
        }
    return stats


@st.cache_data(show_spinner=False)
def _plot_histogram(df: pd.DataFrame, distance_cols: list[str]) -> alt.Chart:
    """Constrói um histograma (Altair) para as colunas de distância."""
    melted = df[distance_cols].melt(var_name="Distância", value_name="Valor")
    chart = (
        alt.Chart(melted)
        .mark_bar(opacity=0.7)
        .encode(
            x=alt.X("Valor:Q", bin=alt.Bin(maxbins=30), title="Valor da Distância"),
            y=alt.Y("count()", title="Frequência"),
            color="Distância:N",
            tooltip=["Distância", "count()"],
        )
        .properties(width=700, height=400)
        .interactive()
    )
    return chart


def _reset_session_state() -> None:
    """Limpa todas as chaves criadas em st.session_state."""
    keys = list(st.session_state.keys())
    for k in keys:
        del st.session_state[k]
    log.info("Sessão resetada pelo usuário.")


def _to_excel_bytes(df: pd.DataFrame) -> BytesIO:
    """Converte DataFrame para BytesIO contendo arquivo Excel."""
    output = BytesIO()
    with pd.ExcelWriter(output, engine="openpyxl") as writer:
        df.to_excel(writer, index=False, sheet_name="Resultado")
    processed_data = output.getvalue()
    output.seek(0)
    return output


# -------------------------------------------------
# UI - Sidebar
# -------------------------------------------------
st.sidebar.title("⚙️ Configurações")

# Upload
uploaded_file = st.sidebar.file_uploader(
    "Carregue um arquivo Excel", type=["xlsx", "xls"]
)

# Limite de linhas
row_limit = st.sidebar.number_input(
    "Limite de linhas a processar",
    min_value=1,
    max_value=MAX_ROWS_DEFAULT,
    value=MAX_ROWS_DEFAULT,
    step=1,
)

# Tipo de distância
distance_metric = st.sidebar.radio(
    "Tipo de distância",
    ("Manhattan", "Euclidiana"),
    index=0,
)

# Resetar sessão
if st.sidebar.button("🔄 Resetar sessão"):
    _reset_session_state()
    st.experimental_rerun()

# -------------------------------------------------
# Processamento principal
# -------------------------------------------------
if uploaded_file is not None:
    # Verifica extensão
    if not uploaded_file.name.lower().endswith(SUPPORTED_EXT):
        st.error("Formato de arquivo não suportado. Use .xlsx ou .xls")
        st.stop()

    # Carrega arquivo
    try:
        df_original = _load_excel(uploaded_file, nrows=row_limit)
        st.session_state["df_original"] = df_original
        log.info(f"Upload concluído: {uploaded_file.name}")
    except ValueError as e:
        st.error(str(e))
        st.stop()

    # Seleção de colunas
    selectable_cols = [
        c for c in df_original.columns if pd.api.types.is_numeric_dtype(df_original[c])
    ]
    if not selectable_cols:
        st.error("Nenhuma coluna numérica encontrada para cálculo.")
        st.stop()

    selected_cols = st.sidebar.multiselect(
        "Selecione as colunas para cálculo",
        options=selectable_cols,
        default=selectable_cols[:2],
    )

    if not selected_cols:
        st.warning("Selecione ao menos uma coluna para prosseguir.")
        st.stop()

    # Validação das colunas selecionadas
    try:
        _validate_columns(df_original, selected_cols)
    except ValueError as e:
        st.error(str(e))
        st.stop()

    # Cálculo das distâncias
    with st.spinner("Calculando distâncias..."):
        df_processed = _compute_distance(df_original, selected_cols, distance_metric)
        st.session_state["df_processed"] = df_processed

    # Identifica colunas de distância criadas
    distance_columns = [
        col for col in df_processed.columns if col.startswith("Distancia_")
    ]

    # -------------------------------------------------
    # UI - Main
    # -------------------------------------------------
    st.title("📊 Resultado da Análise")
    st.subheader("DataFrame com colunas de distância")
    st.dataframe(df_processed, use_container_width=True)

    # Estatísticas
    if distance_columns:
        stats = _calc_statistics(df_processed, distance_columns)
        st.subheader("📈 Estatísticas das Distâncias")
        stats_df = pd.DataFrame(stats).T.reset_index().rename(
            columns={"index": "Coluna"}
        )
        st.table(stats_df)

        # Gráfico
        if st.checkbox("Exibir histograma das distâncias"):
            chart = _plot_histogram(df_processed, distance_columns)
            st.altair_chart(chart, use_container_width=True)

    # Download
    excel_bytes = _to_excel_bytes(df_processed)
    now_str = datetime.now().strftime("%Y%m%d_%H%M%S")
    download_name = f"resultado_{now_str}.xlsx"
    st.download_button(
        label="💾 Baixar Excel resultante",
        data=excel_bytes,
        file_name=download_name,
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    )
else:
    st.info(
        "👈 Na barra lateral, faça o upload de um arquivo Excel para iniciar a análise."
    )
