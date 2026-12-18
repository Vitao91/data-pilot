from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

from src.llm import DEFAULT_MODEL, TOOLS, ask_openrouter, execute_tool, run_agent
from src.metrics import (
    clientes_unicos,
    produtos_vendidos,
    receita_media_por_cliente,
    receita_por_categoria,
    receita_por_mes,
    receita_total,
    resumo_vendas,
    taxa_cancelamento,
    ticket_medio,
    top_cidades,
    total_pedidos,
)
from src.preprocess import preprocess_sales


@pytest.fixture
def sample_df() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "pedido_id": "PED-1",
                "data": "2025-01-10",
                "produto": "Mouse",
                "categoria": "Acessórios",
                "cliente_id": "CLI-1",
                "cidade": "Porto Alegre",
                "canal": "site",
                "quantidade": 2,
                "preco_unitario": 100.0,
                "status": "concluido",
                "mes": "2025-01",
                "receita": 200.0,
            },
            {
                "pedido_id": "PED-2",
                "data": "2025-02-15",
                "produto": "Notebook",
                "categoria": "Eletrônicos",
                "cliente_id": "CLI-1",
                "cidade": "Porto Alegre",
                "canal": "app",
                "quantidade": 1,
                "preco_unitario": 1000.0,
                "status": "concluido",
                "mes": "2025-02",
                "receita": 1000.0,
            },
            {
                "pedido_id": "PED-3",
                "data": "2025-02-20",
                "produto": "Teclado",
                "categoria": "Acessórios",
                "cliente_id": "CLI-2",
                "cidade": "Salvador",
                "canal": "site",
                "quantidade": 3,
                "preco_unitario": 100.0,
                "status": "concluido",
                "mes": "2025-02",
                "receita": 300.0,
            },
            {
                "pedido_id": "PED-4",
                "data": "2025-03-05",
                "produto": "Monitor",
                "categoria": "Eletrônicos",
                "cliente_id": "CLI-3",
                "cidade": "Curitiba",
                "canal": "loja física",
                "quantidade": 1,
                "preco_unitario": 800.0,
                "status": "cancelado",
                "mes": "2025-03",
                "receita": 800.0,
            },
        ]
    )


def test_preprocess_roundtrip(tmp_path: Path) -> None:
    raw = tmp_path / "sales.csv"
    clean = tmp_path / "sales_clean.csv"
    raw.write_text(
        "pedido_id,data,produto,categoria,cliente_id,cidade,canal,quantidade,preco_unitario,status\n"
        "P1,2025-01-05,Mouse,Acessórios,C1,Manaus,site,2,50.5,CONCLUÍDO\n"
        "P1,2025-01-05,Mouse,Acessórios,C1,Manaus,site,2,50.5,CONCLUÍDO\n"
        "P2,2025-01-06,Teclado,,C2,Recife,site,0,100.0,cancelado\n"
        "P3,2025-01-07,Cabo,Acessórios,C3,Recife,site,1,20.0,Cancelado\n",
        encoding="utf-8",
    )

    df = preprocess_sales(raw, clean)
    assert len(df) == 2
    assert set(df["status"]) == {"concluido", "cancelado"}
    assert df.loc[df["pedido_id"] == "P1", "receita"].iloc[0] == pytest.approx(101.0)

    loaded = pd.read_csv(clean, sep=";", decimal=",")
    assert len(loaded) == 2
    assert loaded.loc[loaded["pedido_id"] == "P1", "receita"].iloc[0] == pytest.approx(101.0)


def test_metrics_calculations(sample_df: pd.DataFrame) -> None:
    assert receita_total(sample_df) == pytest.approx(1500.0)
    assert total_pedidos(sample_df) == 3
    assert produtos_vendidos(sample_df) == 6
    assert clientes_unicos(sample_df) == 2
    assert ticket_medio(sample_df) == pytest.approx(500.0)
    assert receita_media_por_cliente(sample_df) == pytest.approx(750.0)
    assert taxa_cancelamento(sample_df) == pytest.approx(25.0)

    mensal = receita_por_mes(sample_df)
    assert list(mensal["mes"]) == ["2025-01", "2025-02"]
    assert list(mensal["receita"]) == [200.0, 1300.0]

    cidades = top_cidades(sample_df, limite=2)
    assert list(cidades["cidade"]) == ["Porto Alegre", "Salvador"]
    assert list(cidades["receita"]) == [1200.0, 300.0]

    categorias = receita_por_categoria(sample_df)
    assert list(categorias["categoria"]) == ["Eletrônicos", "Acessórios"]


def test_resumo_vendas_period_and_category(sample_df: pd.DataFrame) -> None:
    res = resumo_vendas(sample_df, data_inicio="2025-02-01", data_fim="2025-02-28")
    assert res["pedidos_concluidos"] == 2
    assert res["receita_total"] == 1300.0
    assert res["clientes_unicos"] == 2
    assert res["receita_media_por_cliente"] == 650.0

    res_cat = resumo_vendas(
        sample_df,
        data_inicio="2025-01-01",
        data_fim="2025-12-31",
        categoria="acessórios",
    )
    assert res_cat["pedidos_concluidos"] == 2
    assert res_cat["receita_total"] == 500.0


def test_execute_tool_all_tools(sample_df: pd.DataFrame) -> None:
    assert execute_tool("sales_summary", sample_df)["receita_total"] == 1500.0
    assert execute_tool("cancellation_rate", sample_df)["taxa_cancelamento"] == 25.0
    assert len(execute_tool("monthly_revenue", sample_df)["receita_mensal"]) == 2
    assert len(execute_tool("top_cities", sample_df, {"limite": 1})["top_cidades"]) == 1
    assert execute_tool(
        "sales_by_period",
        sample_df,
        {"data_inicio": "2025-01-01", "data_fim": "2025-01-31"},
    )["receita_total"] == 200.0
    assert len(execute_tool("category_breakdown", sample_df)["receita_por_categoria"]) == 2
    assert "erro" in execute_tool("inexistente", sample_df)


def test_run_agent_executes_tool_call_and_returns_answer(sample_df: pd.DataFrame) -> None:
    tool_call = SimpleNamespace(
        id="call_1",
        function=SimpleNamespace(
            name="sales_by_period",
            arguments='{"data_inicio": "2025-02-01", "data_fim": "2025-02-28"}',
        ),
    )

    class FakeMessage:
        def __init__(self, content=None, tool_calls=None):
            self.role = "assistant"
            self.content = content
            self.tool_calls = tool_calls

        def model_dump(self, exclude_none=True):
            data = {"role": self.role}
            if self.content is not None:
                data["content"] = self.content
            if self.tool_calls is not None:
                data["tool_calls"] = [
                    {
                        "id": tc.id,
                        "type": "function",
                        "function": {
                            "name": tc.function.name,
                            "arguments": tc.function.arguments,
                        },
                    }
                    for tc in self.tool_calls
                ]
            return data

    responses = [
        SimpleNamespace(choices=[SimpleNamespace(message=FakeMessage(tool_calls=[tool_call]))]),
        SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=FakeMessage(
                        content="Em fevereiro, a receita total foi de R$ 1.300,00 em 2 pedidos."
                    )
                )
            ]
        ),
    ]

    class FakeClient:
        def __init__(self):
            self.calls = 0
            self.chat = self

        def send(self, **kwargs):
            assert kwargs["tools"] == TOOLS
            resp = responses[self.calls]
            self.calls += 1
            return resp

    trace = []
    answer = run_agent(FakeClient(), "Como foram as vendas em fevereiro?", sample_df, trace=trace)
    assert "1.300,00" in answer
    assert len(trace) == 1
    assert trace[0]["tool"] == "sales_by_period"
    assert trace[0]["result"]["receita_total"] == 1300.0


def test_default_model_and_missing_key(monkeypatch: pytest.MonkeyPatch, sample_df: pd.DataFrame) -> None:
    assert DEFAULT_MODEL == "openrouter/free"
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    monkeypatch.setattr("src.llm.load_dotenv", lambda: False)
    resp = ask_openrouter("Qual a receita?", sample_df)
    assert "OPENROUTER_API_KEY" in resp
