from pathlib import Path
import os
import sys

# Garante que `src.*` possa ser importado ao rodar `streamlit run src/app.py`
BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from dotenv import load_dotenv
import pandas as pd
import plotly.express as px
import streamlit as st

from src.llm import ask_openrouter
from src.metrics import (
    clientes_unicos,
    produtos_vendidos,
    receita_media_por_cliente,
    receita_por_mes,
    receita_total,
    taxa_cancelamento,
    ticket_medio,
    top_cidades,
    total_pedidos,
)

DATA_PATH = BASE_DIR / "data_processed" / "sales_clean.csv"

SUGGESTED_QUESTIONS = [
    "Qual foi a receita total, o ticket médio e a receita média por cliente?",
    "Quais são as 5 cidades que mais vendem?",
    "Como foram as vendas no 1º trimestre (2025-01-01 a 2025-03-31)?",
    "Qual é a taxa de cancelamento dos pedidos?",
]


def format_brl(value: float) -> str:
    """Formata um valor numérico como moeda brasileira (R$)."""
    formatted = f"{value:,.2f}".replace(",", "X").replace(".", ",").replace("X", ".")
    return f"R$ {formatted}"


def format_int(value: int) -> str:
    """Formata inteiros com separador de milhar brasileiro."""
    return f"{value:,}".replace(",", ".")


@st.cache_data
def load_data() -> pd.DataFrame:
    """Carrega os dados tratados com separador ';' e decimal ','."""
    return pd.read_csv(DATA_PATH, sep=";", decimal=",")


def render_dashboard(df: pd.DataFrame, categories: list[str]) -> None:
    """Renderiza o menu do painel de vendas com KPIs e gráficos."""
    filtered_df = df[df["categoria"].isin(categories)] if categories else df
    monthly_df = receita_por_mes(filtered_df)
    cities_df = top_cidades(filtered_df, limite=5)

    with st.container(
        horizontal=True,
        horizontal_alignment="distribute",
        vertical_alignment="center",
    ):
        with st.container(gap="xxsmall"):
            st.title(":material/space_dashboard: :violet[DataPilot]", anchor=False)
            st.caption("Visão consolidada das vendas por categoria, período e cidade")
        st.badge("Painel de vendas", icon=":material/space_dashboard:", color="violet")

    st.space("small")

    revenue_panel, secondary_panel = st.columns([1.65, 1])
    revenue_panel.metric(
        ":violet-badge[:material/paid: Receita total]",
        format_brl(receita_total(filtered_df)),
        border=True,
        height=280,
        chart_data=monthly_df["receita"] if not monthly_df.empty else [0.0],
        chart_type="area",
        delta_color="violet",
    )
    with secondary_panel:
        st.metric(
            ":blue-badge[:material/receipt_long: Pedidos concluídos]",
            format_int(total_pedidos(filtered_df)),
            border=True,
            height=132,
        )
        st.metric(
            ":green-badge[:material/analytics: Ticket médio]",
            format_brl(ticket_medio(filtered_df)),
            border=True,
            height=132,
        )

    st.space("small")

    kpi_cols = st.columns(4)
    kpi_cols[0].metric(
        "Unidades vendidas",
        format_int(produtos_vendidos(filtered_df)),
        border=True,
    )
    kpi_cols[1].metric(
        "Clientes únicos",
        format_int(clientes_unicos(filtered_df)),
        border=True,
    )
    kpi_cols[2].metric(
        "Receita média / cliente",
        format_brl(receita_media_por_cliente(filtered_df)),
        border=True,
    )
    kpi_cols[3].metric(
        "Taxa de cancelamento",
        f"{taxa_cancelamento(filtered_df):.1f}%".replace(".", ","),
        border=True,
    )

    st.space("small")

    chart_left, chart_right = st.columns([1.35, 1])

    with chart_left:
        with st.container(border=True):
            with st.container(
                horizontal=True,
                horizontal_alignment="distribute",
                vertical_alignment="center",
            ):
                st.subheader(":material/show_chart: Receita por mês", anchor=False)
                st.badge("Mensal", color="blue")

            fig_monthly = px.line(monthly_df, x="mes", y="receita", markers=True)
            fig_monthly.update_traces(
                line={"color": "#cba6f7", "width": 3},
                marker={"color": "#b4befe", "size": 7},
                fill="tozeroy",
                fillcolor="rgba(203, 166, 247, 0.08)",
            )
            fig_monthly.update_layout(
                height=360,
                margin={"l": 16, "r": 16, "t": 16, "b": 16},
                hovermode="x unified",
                xaxis_title=None,
                yaxis_title=None,
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
            )
            fig_monthly.update_yaxes(tickprefix="R$ ", tickformat="~s")
            st.plotly_chart(
                fig_monthly,
                width="stretch",
                config={"displayModeBar": False, "scrollZoom": False},
            )

    with chart_right:
        with st.container(border=True):
            with st.container(
                horizontal=True,
                horizontal_alignment="distribute",
                vertical_alignment="center",
            ):
                st.subheader(":material/location_city: Top 5 cidades", anchor=False)
                st.badge("Receita", color="violet")

            cities_sorted = cities_df.sort_values("receita", ascending=True)
            fig_cities = px.bar(
                cities_sorted,
                x="receita",
                y="cidade",
                orientation="h",
                text="pedidos",
            )
            fig_cities.update_traces(
                marker_color="#b4befe",
                texttemplate="%{text} pedidos",
                textposition="inside",
                hovertemplate="%{y}<br>Receita: R$ %{x:,.2f}<extra></extra>",
            )
            fig_cities.update_layout(
                height=360,
                margin={"l": 16, "r": 16, "t": 16, "b": 16},
                xaxis_title=None,
                yaxis_title=None,
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
            )
            fig_cities.update_xaxes(tickprefix="R$ ", tickformat="~s")
            st.plotly_chart(
                fig_cities,
                width="stretch",
                config={"displayModeBar": False, "scrollZoom": False},
            )


def _render_tool_trace(trace: list[dict[str, object]]) -> None:
    if not trace:
        return
    with st.expander(f"Ferramentas consultadas pelo agente ({len(trace)})", expanded=False):
        for idx, item in enumerate(trace, start=1):
            st.markdown(f"**{idx}. `{item['tool']}`**")
            if item.get("arguments"):
                st.caption(f"Parâmetros: `{item['arguments']}`")
            st.json(item["result"])


def data_chat(df: pd.DataFrame, api_key: str | None = None) -> None:
    """Renderiza o menu de conversa com os dados via tool calling."""
    st.markdown(
        """
        <style>
        [data-testid="stChatMessage"] p { font-size: 1.05rem; line-height: 1.65; }
        [data-testid="stChatInput"] textarea { font-size: 1.05rem; }
        </style>
        """,
        unsafe_allow_html=True,
    )

    with st.container(
        horizontal=True,
        horizontal_alignment="distribute",
        vertical_alignment="center",
    ):
        with st.container(gap="xxsmall"):
            st.title(":material/forum: :violet[Converse com os dados]", anchor=False)
            st.caption(
                "Pergunte em português sobre os indicadores. O Python calcula os números "
                "e o agente escolhe automaticamente qual ferramenta chamar."
            )
        st.badge("Agente com ferramentas", icon=":material/smart_toy:", color="blue")

    messages = st.session_state.setdefault("data_chat_messages", [])

    if not messages:
        st.markdown("**Exemplos de perguntas:**")
        cols = st.columns(2)
        for i, suggestion in enumerate(SUGGESTED_QUESTIONS):
            if cols[i % 2].button(suggestion, key=f"suggestion_{i}", use_container_width=True):
                st.session_state["pending_question"] = suggestion
                st.rerun()

    for message in messages:
        with st.chat_message(message["role"], avatar=message.get("avatar")):
            st.write(message["content"])
            if message.get("trace"):
                _render_tool_trace(message["trace"])

    typed_question = st.chat_input(
        "Faça uma pergunta sobre os dados",
        submit_mode="disable",
    )
    pending_question = st.session_state.pop("pending_question", None)
    question = typed_question or pending_question

    if question:
        messages.append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.write(question)

        trace: list[dict[str, object]] = []
        with st.chat_message("assistant", avatar=":material/robot_2:"):
            with st.spinner("Consultando as ferramentas e calculando métricas..."):
                answer = ask_openrouter(question, df, trace=trace, api_key=api_key)
            st.write(answer)
            _render_tool_trace(trace)

        messages.append(
            {
                "role": "assistant",
                "content": answer,
                "avatar": ":material/robot_2:",
                "trace": trace,
            }
        )


def main() -> None:
    st.set_page_config(
        page_title="DataPilot",
        page_icon=":material/analytics:",
        layout="wide",
    )

    if not DATA_PATH.exists():
        st.error(
            f"Arquivo tratado não encontrado em `{DATA_PATH}`. "
            "Execute `python src/preprocess.py` primeiro."
        )
        return

    load_dotenv()
    env_key = os.getenv("OPENROUTER_API_KEY", "").strip()
    has_env_key = bool(env_key and env_key != "sua_chave_openrouter_aqui")

    df = load_data()

    with st.sidebar:
        st.title(":material/analytics: DataPilot", anchor=False)
        menu = st.radio(
            "Navegação",
            ["Painel de vendas", "Converse com os dados"],
            captions=[
                "Indicadores, filtros e gráficos",
                "Pergunte ao agente em português",
            ],
            key="navigation_menu",
        )

        st.divider()
        categories: list[str] = []
        session_api_key: str | None = None
        if menu == "Painel de vendas":
            st.subheader(":material/tune: Controle")
            st.caption("Filtre a visualização")
            selected = st.pills(
                "Categorias",
                sorted(df["categoria"].unique()),
                selection_mode="multi",
                width="stretch",
                key="categories",
            )
            categories = list(selected) if selected else []
        else:
            st.subheader(":material/build: Ferramentas do agente")
            st.caption(
                "O modelo escolhe entre `sales_summary`, `monthly_revenue`, "
                "`cancellation_rate`, `top_cities`, `sales_by_period` e `category_breakdown`."
            )
            if not has_env_key:
                session_api_key = st.text_input(
                    "Chave OpenRouter (gratuita)",
                    type="password",
                    placeholder="sk-or-v1-...",
                    help="Crie uma conta gratuita em openrouter.ai/keys ou configure OPENROUTER_API_KEY no .env.",
                    key="openrouter_api_key_input",
                )
            if st.button("Limpar conversa", use_container_width=True):
                st.session_state["data_chat_messages"] = []
                st.rerun()

        st.divider()
        st.caption(
            f"Base tratada: {len(df)} registros ({df['data'].min()} a {df['data'].max()})"
        )

    if menu == "Painel de vendas":
        render_dashboard(df, categories)
    else:
        data_chat(df, api_key=session_api_key)


if __name__ == "__main__":
    main()
