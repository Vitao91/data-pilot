# Data Pilot

O **Data Pilot** é um painel de vendas em Python que também conversa em português: você faz perguntas em linguagem natural e um agente de IA decide qual função Python chamar via **OpenRouter** (*tool calling*) para explicar os indicadores calculados pelo próprio projeto — sem inventar números.

> **Regra de ouro do projeto:** o Python calcula, a IA só explica.

## O que o projeto faz

- **ETL com pandas (`src/preprocess.py`):** lê os dados originais em `data/sales.csv` — planilha sintética de vendas de uma loja utilizada como base do desafio Data Pilot na DIO (500 registros de `2025-01-01` a `2025-12-31`) —, remove duplicidades, padroniza textos e status (`concluido` / `cancelado`), valida tipos numéricos e datas, cria as colunas `mes` e `receita` e exporta `data_processed/sales_clean.csv` com `;` como separador e `,` como decimal.
- **Métricas de negócio (`src/metrics.py`):** calcula indicadores sobre pedidos concluídos — receita total, pedidos concluídos, unidades vendidas, clientes únicos, ticket médio, **receita média por cliente**, receita mensal, **top 5 cidades** e recorte por período/categoria — além da taxa de cancelamento sobre o total de pedidos distintos.
- **Aplicação Streamlit com dois menus (`src/app.py`):**
  1. **Painel de vendas:** cards de KPIs, filtro multi-seleção por categoria, gráfico interativo de receita por mês e ranking das **5 cidades que mais vendem** (Plotly).
  2. **Converse com os dados:** chat conectado ao OpenRouter onde o modelo escolhe sozinho qual ferramenta executar e exibe quais ferramentas foram consultadas.

## Prints da aplicação

### Painel de vendas
![Painel de vendas do Data Pilot](docs/screenshots/painel.png)

### Converse com os dados
![Tela de chat com agente e ferramentas do Data Pilot](docs/screenshots/chat.png)

### Inspeção da ferramenta acionada (`Tool Calling`)
![Detalhes da chamada da ferramenta sales_by_period no chat](docs/screenshots/chat-tools.png)

## Ferramentas do agente de IA (`src/llm.py`)

O módulo `src/llm.py` substitui o envio estático de contexto por **chamada de ferramentas (*tool calling*)** no modelo configurado (padrão `openrouter/free`):

| Ferramenta | Descrição | Parâmetros |
| :--- | :--- | :--- |
| `sales_summary` | Indicadores consolidados de vendas concluídas (receita, pedidos, unidades, clientes únicos, ticket médio, receita média por cliente e cancelamento). | `categoria` (opcional) |
| `monthly_revenue` | Série cronológica de receita concluída agrupada mês a mês (`YYYY-MM`). | `categoria` (opcional) |
| `cancellation_rate` | Percentual de pedidos cancelados entre todos os pedidos distintos. | `categoria` (opcional) |
| `top_cities` | Ranking das cidades com maior receita concluída e quantidade de pedidos. | `limite` (opcional, padrão `5`) |
| `sales_by_period` | Métricas completas filtradas por intervalo de datas e categoria opcional. | `data_inicio` (`YYYY-MM-DD`), `data_fim` (`YYYY-MM-DD`), `categoria` (opcional) |
| `category_breakdown` | Receita concluída e quantidade de pedidos agrupados por categoria. | — |

## Melhorias implementadas sobre o repositório base

Além de concluir a integração do menu de chat e ativar o agente com `run_agent` (substituindo o contexto estático e ajustando o modelo padrão para `openrouter/free`), foram implementadas as quatro evoluções propostas no desafio:

1. **Nova métrica:** `receita_media_por_cliente` exibida no card do painel e retornada pelas ferramentas do agente (`R$ 6.951,24` na base completa).
2. **Novo gráfico:** gráfico de barras horizontais **Top 5 cidades** por receita concluída no painel (liderado por Porto Alegre, Salvador, Brasília, Rio de Janeiro e Fortaleza).
3. **Novas ferramentas com parâmetros:** `top_cities` (`limite`), `category_breakdown` e `sales_by_period` (`data_inicio`, `data_fim`, `categoria`), além de filtro opcional de `categoria` nas ferramentas principais e exibição transparente das ferramentas chamadas no chat.
4. **Portfólio completo:** `.env.example`, `.gitignore`, tema `.streamlit/config.toml`, testes automatizados em `tests/test_data_pilot.py` e prints reais da aplicação em `docs/screenshots/`.

## Estrutura do projeto

```text
.
├── .streamlit/
│   └── config.toml               # Tema visual do Streamlit
├── data/
│   └── sales.csv                 # Base original de vendas (500 registros)
├── data_processed/
│   └── sales_clean.csv           # Base tratada (sep=';' e decimal=',')
├── docs/
│   └── screenshots/              # Prints do painel e do chat
│       ├── chat-tools.png
│       ├── chat.png
│       └── painel.png
├── src/
│   ├── app.py                    # Interface Streamlit (dois menus e Plotly)
│   ├── llm.py                    # Agente OpenRouter com tool calling
│   ├── metrics.py                # Funções puras de métricas em pandas
│   └── preprocess.py             # Pipeline ETL (Extract, Transform, Load)
├── tests/
│   └── test_data_pilot.py        # Testes unitários de ETL, métricas e agente
├── .env.example                  # Modelo de variáveis de ambiente
├── .gitignore                    # Ignora .env, .venv e caches
├── main.ipynb                    # Análise exploratória e documentação do ETL
├── main.py                       # Ponto de entrada alternativo
├── pyproject.toml                # Metadados e dependências do projeto
└── requirements.txt              # Dependências para instalação com pip
```

## Como instalar, configurar e rodar

Requer **Python 3.11 ou superior**.

1. Crie e ative um ambiente virtual:

   ```bash
   python -m venv .venv
   # Windows (PowerShell)
   .\.venv\Scripts\Activate.ps1
   # Linux/macOS
   source .venv/bin/activate
   ```

2. Instale as dependências:

   ```bash
   python -m pip install -r requirements.txt
   ```

3. Configure as variáveis de ambiente copiando `.env.example` para `.env` e inserindo a sua chave gratuita do [OpenRouter](https://openrouter.ai/):

   ```bash
   cp .env.example .env
   ```

   Conteúdo esperado no `.env`:

   ```env
   OPENROUTER_API_KEY=sua_chave_openrouter_aqui
   OPENROUTER_MODEL=openrouter/free
   ```

   > O arquivo `.env` está listado no `.gitignore` e não deve ser versionado.

4. Gere o arquivo tratado em `data_processed/sales_clean.csv`:

   ```bash
   python src/preprocess.py
   ```

5. Inicie a aplicação com o Streamlit:

   ```bash
   streamlit run src/app.py
   ```

   *(Se preferir, também é possível executar `python main.py`.)*

6. Para rodar os testes automatizados:

   ```bash
   python -m pytest -v
   ```

## Autor

**Victor Antonio Campos**
- GitHub: [@Vitao91](https://github.com/Vitao91)
- LinkedIn: [Victor Antonio Campos](https://www.linkedin.com/in/victor-campos-12a806330/)
- E-mail: `victor78antonio.com@gmail.com`
