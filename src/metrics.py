from typing import Any
import pandas as pd


def pedidos_concluidos(dados: pd.DataFrame) -> pd.DataFrame:
    """Retorna as linhas de pedidos concluídos."""
    return dados.loc[dados["status"] == "concluido"].copy()


def receita_total(dados: pd.DataFrame) -> float:
    """Soma a receita das linhas de pedidos concluídos."""
    return float(pedidos_concluidos(dados)["receita"].sum())


def total_pedidos(dados: pd.DataFrame) -> int:
    """Conta pedidos concluídos distintos."""
    return int(pedidos_concluidos(dados)["pedido_id"].nunique())


def produtos_vendidos(dados: pd.DataFrame) -> int:
    """Soma unidades vendidas em pedidos concluídos."""
    return int(pedidos_concluidos(dados)["quantidade"].sum())


def clientes_unicos(dados: pd.DataFrame) -> int:
    """Conta clientes distintos com pedidos concluídos."""
    return int(pedidos_concluidos(dados)["cliente_id"].nunique())


def ticket_medio(dados: pd.DataFrame) -> float:
    """Receita concluída dividida pela quantidade de pedidos concluídos."""
    pedidos = total_pedidos(dados)
    return receita_total(dados) / pedidos if pedidos else 0.0


def receita_media_por_cliente(dados: pd.DataFrame) -> float:
    """Receita concluída dividida pelo número de clientes únicos com pedidos concluídos."""
    clientes = clientes_unicos(dados)
    return receita_total(dados) / clientes if clientes else 0.0


def taxa_cancelamento(dados: pd.DataFrame) -> float:
    """Percentual de pedidos cancelados entre todos os pedidos distintos."""
    total = dados["pedido_id"].nunique()
    cancelados = dados.loc[dados["status"] == "cancelado", "pedido_id"].nunique()
    return (cancelados / total * 100) if total else 0.0


def receita_por_mes(dados: pd.DataFrame) -> pd.DataFrame:
    """Agrega receita concluída por mês, em ordem cronológica."""
    return (
        pedidos_concluidos(dados)
        .groupby("mes", as_index=False)["receita"]
        .sum()
        .sort_values("mes")
    )


def top_cidades(dados: pd.DataFrame, limite: int = 5) -> pd.DataFrame:
    """Retorna as cidades com maior receita em pedidos concluídos."""
    limite = max(1, int(limite))
    concluidos = pedidos_concluidos(dados)
    if concluidos.empty:
        return pd.DataFrame(columns=["cidade", "receita", "pedidos"])
    return (
        concluidos.groupby("cidade", as_index=False)
        .agg(receita=("receita", "sum"), pedidos=("pedido_id", "nunique"))
        .sort_values("receita", ascending=False)
        .head(limite)
        .reset_index(drop=True)
    )


def receita_por_categoria(dados: pd.DataFrame) -> pd.DataFrame:
    """Agrega receita e pedidos concluídos por categoria."""
    concluidos = pedidos_concluidos(dados)
    if concluidos.empty:
        return pd.DataFrame(columns=["categoria", "receita", "pedidos"])
    return (
        concluidos.groupby("categoria", as_index=False)
        .agg(receita=("receita", "sum"), pedidos=("pedido_id", "nunique"))
        .sort_values("receita", ascending=False)
        .reset_index(drop=True)
    )


def filtrar_dados(
    dados: pd.DataFrame,
    data_inicio: str | None = None,
    data_fim: str | None = None,
    categoria: str | None = None,
) -> pd.DataFrame:
    """Filtra o DataFrame por intervalo de datas (YYYY-MM-DD) e/ou categoria."""
    recorte = dados.copy()
    datas = pd.to_datetime(recorte["data"], errors="coerce")

    if data_inicio:
        inicio = pd.to_datetime(data_inicio, errors="raise")
        recorte = recorte.loc[datas >= inicio]
        datas = datas.loc[recorte.index]

    if data_fim:
        fim = pd.to_datetime(data_fim, errors="raise")
        recorte = recorte.loc[datas <= fim]

    if categoria:
        alvo = categoria.strip().casefold()
        recorte = recorte.loc[
            recorte["categoria"].astype("string").str.strip().str.casefold() == alvo
        ]

    return recorte.copy()


def resumo_vendas(
    dados: pd.DataFrame,
    data_inicio: str | None = None,
    data_fim: str | None = None,
    categoria: str | None = None,
) -> dict[str, Any]:
    """Calcula o resumo consolidado de métricas para todo o dataset ou recorte."""
    recorte = filtrar_dados(
        dados,
        data_inicio=data_inicio,
        data_fim=data_fim,
        categoria=categoria,
    )
    return {
        "filtros": {
            "data_inicio": data_inicio,
            "data_fim": data_fim,
            "categoria": categoria,
        },
        "registros_analisados": int(len(recorte)),
        "pedidos_concluidos": total_pedidos(recorte),
        "receita_total": round(receita_total(recorte), 2),
        "produtos_vendidos": produtos_vendidos(recorte),
        "clientes_unicos": clientes_unicos(recorte),
        "ticket_medio": round(ticket_medio(recorte), 2),
        "receita_media_por_cliente": round(receita_media_por_cliente(recorte), 2),
        "taxa_cancelamento": round(taxa_cancelamento(recorte), 2),
    }
