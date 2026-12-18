import json
import os
from collections.abc import Callable
from decimal import Decimal
from typing import Any

import pandas as pd
from dotenv import load_dotenv
from openrouter import OpenRouter

from src.metrics import (
    clientes_unicos,
    filtrar_dados,
    pedidos_concluidos,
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

DEFAULT_MODEL = "openrouter/free"
MAX_TOOL_ROUNDS = 4

# Lista de ferramentas descritas em JSON Schema para tool calling no OpenRouter.
TOOLS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "sales_summary",
            "description": (
                "Retorna os principais indicadores consolidados de vendas concluídas: "
                "receita total, pedidos concluídos, unidades vendidas, clientes únicos, "
                "ticket médio e receita média por cliente. Pode filtrar opcionalmente por categoria."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "categoria": {
                        "type": "string",
                        "description": (
                            "Nome opcional da categoria para filtrar o resumo "
                            "(ex.: Acessórios, Utilidades, Casa Inteligente, Eletrônicos, Móveis)."
                        ),
                    }
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "monthly_revenue",
            "description": (
                "Retorna a receita de pedidos concluídos agrupada mês a mês (YYYY-MM) em ordem cronológica. "
                "Use para perguntas sobre evolução mensal, sazonalidade, melhor ou pior mês."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "categoria": {
                        "type": "string",
                        "description": "Nome opcional da categoria para filtrar a série mensal.",
                    }
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "cancellation_rate",
            "description": (
                "Retorna a taxa de cancelamento dos pedidos em percentual (%), considerando pedidos distintos. "
                "Use quando a pergunta mencionar cancelamentos ou taxa de cancelamento."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "categoria": {
                        "type": "string",
                        "description": "Nome opcional da categoria para calcular a taxa de cancelamento.",
                    }
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "top_cities",
            "description": (
                "Retorna o ranking das cidades que mais vendem em receita concluída e quantidade de pedidos. "
                "Use quando a pergunta mencionar cidades, localidades ou ranking regional."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "limite": {
                        "type": "integer",
                        "description": "Quantidade de cidades no ranking (padrão: 5).",
                    }
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "sales_by_period",
            "description": (
                "Calcula receita total, pedidos concluídos, unidades vendidas, clientes únicos, "
                "ticket médio, receita média por cliente e taxa de cancelamento para um intervalo de datas "
                "específico (YYYY-MM-DD) e, opcionalmente, uma categoria. Use sempre que a pergunta informar "
                "datas, meses específicos para detalhamento, trimestres ou semestres."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "data_inicio": {
                        "type": "string",
                        "description": "Data inicial no formato YYYY-MM-DD (ex.: 2025-01-01).",
                    },
                    "data_fim": {
                        "type": "string",
                        "description": "Data final no formato YYYY-MM-DD (ex.: 2025-03-31).",
                    },
                    "categoria": {
                        "type": "string",
                        "description": "Nome opcional da categoria para filtrar o período.",
                    },
                },
                "required": ["data_inicio", "data_fim"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "category_breakdown",
            "description": (
                "Retorna a receita total e a quantidade de pedidos concluídos agrupados por categoria de produto. "
                "Use para comparar categorias ou responder qual categoria vende mais ou menos."
            ),
            "parameters": {"type": "object", "properties": {}},
        },
    },
]


def _serialize_records(df: pd.DataFrame) -> list[dict[str, Any]]:
    records = df.to_dict(orient="records")
    for record in records:
        if "receita" in record and isinstance(record["receita"], float):
            record["receita"] = round(record["receita"], 2)
    return records


def execute_tool(
    name: str,
    df: pd.DataFrame,
    arguments: dict[str, Any] | None = None,
) -> dict[str, object]:
    """Executa uma ferramenta analítica sobre o DataFrame tratado."""
    args = arguments or {}

    def _sales_summary() -> dict[str, object]:
        categoria = args.get("categoria")
        alvo = filtrar_dados(df, categoria=categoria) if categoria else df
        return {
            "categoria_filtrada": categoria,
            "linhas_concluidas": len(pedidos_concluidos(alvo)),
            "receita_total": round(receita_total(alvo), 2),
            "total_pedidos": total_pedidos(alvo),
            "produtos_vendidos": produtos_vendidos(alvo),
            "clientes_unicos": clientes_unicos(alvo),
            "ticket_medio": round(ticket_medio(alvo), 2),
            "receita_media_por_cliente": round(receita_media_por_cliente(alvo), 2),
            "taxa_cancelamento": round(taxa_cancelamento(alvo), 2),
        }

    def _monthly_revenue() -> dict[str, object]:
        categoria = args.get("categoria")
        alvo = filtrar_dados(df, categoria=categoria) if categoria else df
        return {
            "categoria_filtrada": categoria,
            "receita_mensal": _serialize_records(receita_por_mes(alvo)),
        }

    def _cancellation_rate() -> dict[str, object]:
        categoria = args.get("categoria")
        alvo = filtrar_dados(df, categoria=categoria) if categoria else df
        return {
            "categoria_filtrada": categoria,
            "taxa_cancelamento": round(taxa_cancelamento(alvo), 2),
        }

    def _top_cities() -> dict[str, object]:
        limite = args.get("limite", 5)
        try:
            limite_int = max(1, int(limite))
        except (TypeError, ValueError):
            limite_int = 5
        return {
            "limite": limite_int,
            "top_cidades": _serialize_records(top_cidades(df, limite=limite_int)),
        }

    def _sales_by_period() -> dict[str, object]:
        data_inicio = args.get("data_inicio")
        data_fim = args.get("data_fim")
        categoria = args.get("categoria")
        try:
            return resumo_vendas(
                df,
                data_inicio=data_inicio,
                data_fim=data_fim,
                categoria=categoria,
            )
        except Exception as exc:
            return {"erro": f"Não foi possível filtrar o período informado: {exc}"}

    def _category_breakdown() -> dict[str, object]:
        return {
            "receita_por_categoria": _serialize_records(receita_por_categoria(df)),
        }

    tools: dict[str, Callable[[], dict[str, object]]] = {
        "sales_summary": _sales_summary,
        "monthly_revenue": _monthly_revenue,
        "cancellation_rate": _cancellation_rate,
        "top_cities": _top_cities,
        "sales_by_period": _sales_by_period,
        "category_breakdown": _category_breakdown,
    }

    tool = tools.get(name)
    return tool() if tool else {"erro": f"Ferramenta desconhecida: {name}"}


def run_agent(
    client: OpenRouter,
    question: str,
    df: pd.DataFrame,
    trace: list[dict[str, Any]] | None = None,
) -> str:
    """Executa o loop de agente com tool calling no OpenRouter."""
    data_min = str(df["data"].min()) if not df.empty else "indisponível"
    data_max = str(df["data"].max()) if not df.empty else "indisponível"
    categorias = ", ".join(sorted(df["categoria"].dropna().unique().tolist())) if not df.empty else ""

    messages: list[dict[str, Any]] = [
        {
            "role": "system",
            "content": (
                "Você é o assistente analítico do Data Pilot. Responda sempre em português do Brasil, "
                "com clareza e precisão, sem inventar números ou tendências. "
                "As ferramentas disponíveis são a ÚNICA fonte permitida para obter métricas; "
                "sempre chame a ferramenta adequada antes de responder. "
                f"O conjunto de dados cobre de {data_min} a {data_max}. "
                f"Categorias disponíveis: {categorias}. "
                "Formate valores monetários em reais (R$) com separador de milhar e duas casas decimais."
            ),
        },
        {"role": "user", "content": question},
    ]

    model = os.getenv("OPENROUTER_MODEL", DEFAULT_MODEL).strip() or DEFAULT_MODEL

    for _ in range(MAX_TOOL_ROUNDS):
        response = client.chat.send(
            model=model,
            messages=messages,
            tools=TOOLS,
            tool_choice="auto",
        )
        if not getattr(response, "choices", None):
            return "O modelo não retornou escolhas válidas. Tente novamente."

        message = response.choices[0].message
        tool_calls = message.tool_calls or []

        if not tool_calls:
            return (
                message.content
                if isinstance(message.content, str) and message.content.strip()
                else "O modelo não retornou uma resposta válida."
            )

        # Preserva a mensagem do assistente (inclusive tool_calls) no histórico.
        if hasattr(message, "model_dump"):
            messages.append(message.model_dump(exclude_none=True))
        else:
            messages.append(message)

        for tool_call in tool_calls:
            raw_args = (tool_call.function.arguments or "").strip()
            try:
                parsed_args = json.loads(raw_args) if raw_args else {}
                if not isinstance(parsed_args, dict):
                    parsed_args = {}
            except json.JSONDecodeError:
                result: dict[str, object] = {"erro": "Argumentos inválidos para a ferramenta."}
                parsed_args = {"raw": raw_args}
            else:
                result = execute_tool(tool_call.function.name, df, parsed_args)

            if trace is not None:
                trace.append(
                    {
                        "tool": tool_call.function.name,
                        "arguments": parsed_args,
                        "result": result,
                    }
                )

            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": tool_call.id,
                    "content": json.dumps(
                        result,
                        ensure_ascii=False,
                        default=_json_default,
                    ),
                }
            )

    return "Não foi possível concluir a análise no número permitido de consultas."


def ask_openrouter(
    question: str,
    df: pd.DataFrame,
    trace: list[dict[str, Any]] | None = None,
    api_key: str | None = None,
) -> str:
    """Envia a pergunta ao agente conectado ao OpenRouter usando ferramentas."""
    load_dotenv()
    resolved_key = (api_key or os.getenv("OPENROUTER_API_KEY", "")).strip()

    if not resolved_key or resolved_key == "sua_chave_openrouter_aqui":
        return (
            "Defina uma chave válida em `OPENROUTER_API_KEY` no arquivo `.env` "
            "ou informe sua chave gratuita do OpenRouter na barra lateral."
        )

    try:
        with OpenRouter(api_key=resolved_key) as client:
            return run_agent(client, question, df, trace=trace)
    except Exception as exc:
        print(f"Erro ao consultar OpenRouter: {exc}")
        return (
            "Não foi possível obter resposta do OpenRouter no momento "
            "(o modelo gratuito pode estar com limite de uso ou indisponível). "
            "Tente novamente em instantes."
        )


def _json_default(value: object) -> str:
    if isinstance(value, Decimal):
        return str(value)
    raise TypeError(f"Unsupported value: {type(value).__name__}")
