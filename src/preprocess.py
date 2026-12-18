from pathlib import Path
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
ARQUIVO_ORIGEM = BASE_DIR / "data" / "sales.csv"
PASTA_SAIDA = BASE_DIR / "data_processed"
ARQUIVO_TRATADO = PASTA_SAIDA / "sales_clean.csv"


def preprocess_sales(
    arquivo_origem: Path = ARQUIVO_ORIGEM,
    arquivo_tratado: Path = ARQUIVO_TRATADO,
) -> pd.DataFrame:
    """Executa o pipeline ETL (Extract, Transform, Load) da base de vendas."""
    df = pd.read_csv(arquivo_origem)
    print(f"Extração concluída: {len(df)} registros e {len(df.columns)} colunas")

    df = df.drop_duplicates().copy()

    colunas_texto = [
        "pedido_id",
        "produto",
        "categoria",
        "cliente_id",
        "cidade",
        "canal",
        "status",
    ]
    for coluna in colunas_texto:
        df[coluna] = df[coluna].astype("string").str.strip()
        df[coluna] = df[coluna].replace("", pd.NA)

    # Tipos apropriados antes de aplicar as regras de qualidade.
    df["data"] = pd.to_datetime(df["data"], errors="coerce")
    df["quantidade"] = pd.to_numeric(df["quantidade"], errors="coerce")
    df["preco_unitario"] = pd.to_numeric(df["preco_unitario"], errors="coerce")

    linhas_antes = len(df)
    df = df.dropna(subset=["pedido_id", "data", "quantidade", "preco_unitario"])
    df = df[(df["quantidade"] > 0) & (df["preco_unitario"] > 0)].copy()
    linhas_removidas = linhas_antes - len(df)

    colunas_descritivas = [
        "produto",
        "categoria",
        "cliente_id",
        "cidade",
        "canal",
        "status",
    ]
    df[colunas_descritivas] = df[colunas_descritivas].fillna("Não informado")

    print(
        "Registros removidos por campos essenciais ausentes/inválidos ou valores não positivos: "
        f"{linhas_removidas}"
    )

    df["status"] = df["status"].str.casefold().replace(
        {
            "concluído": "concluido",
            "concluido": "concluido",
            "cancelado": "cancelado",
        }
    )

    # Mantém rótulos desconhecidos visíveis; não os classifica silenciosamente como concluídos/cancelados.
    df["mes"] = df["data"].dt.to_period("M").astype("string")
    df["receita"] = df["quantidade"] * df["preco_unitario"]

    arquivo_tratado.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(
        arquivo_tratado,
        index=False,
        sep=";",
        decimal=",",
        date_format="%Y-%m-%d",
    )
    print(f"Carga concluída: {arquivo_tratado} ({len(df)} registros)")
    return df


if __name__ == "__main__":
    preprocess_sales()
