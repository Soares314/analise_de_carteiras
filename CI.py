import yfinance as yf
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

def gerar_pesos(n_ativos, peso_max_pct, passo_pct=5):
    soma_alvo = 100 // passo_pct
    limite_max = peso_max_pct // passo_pct
    
    # Validação inicial para garantir que é matematicamente possível atingir 100%
    if limite_max * n_ativos < soma_alvo:
        raise ValueError(f"Impossível atingir 100% com {n_ativos} ativos e peso máximo de {peso_max_pct}%.")

    def encontrar_combinacoes(alvo, ativos_restantes, combo_atual):
        if ativos_restantes == 1:
            if alvo <= limite_max:
                yield combo_atual + [alvo]
            return

        # Explora de 0 até o limite máximo (ou o que falta para o alvo, o que for menor)
        for i in range(min(alvo, limite_max) + 1):
            yield from encontrar_combinacoes(alvo - i, ativos_restantes - 1, combo_atual + [i])

    # Converte os inteiros de volta para proporções decimais (ex: 5 -> 0.05)
    for combo in encontrar_combinacoes(soma_alvo, n_ativos, []):
        yield np.array(combo) * (passo_pct / 100.0)

def analisar_carteiras(tickers, peso_maximo=0.30):
    print(f"Coletando dados históricos (10 anos) para os ativos")
    
    # 1. Coleta de Dados via yfinance
    try:
        dados = yf.download(tickers, period="10y")['Close']
    except Exception as e:
        print(f"Erro ao baixar dados: {e}")
        return None
    
    # Cálculo da taxa com base no índice de títulos do Tesouro dos EUA (3 meses)
    dados_taxa_livre = yf.download("^IRX", period="1d")
    taxa_livre_risco = dados_taxa_livre["Close"].iloc[-1].item() / 100


    ativos_ordenados = list(dados.columns)
    
    # 2. Cálculos base (Retornos diários e anualizados)
    retornos_diarios = dados.pct_change().dropna()
    retornos_medios_anuais = retornos_diarios.mean() * 252
    matriz_covariancia_anual = retornos_diarios.cov() * 252

    n_ativos = len(ativos_ordenados)
    peso_max_pct = int(peso_maximo * 100)

    print("Gerando combinações de carteiras (isso pode levar alguns segundos)...")
    combinacoes = list(gerar_pesos(n_ativos, peso_max_pct, passo_pct=5))
    
    print(f"Calculando métricas para {len(combinacoes)} carteiras geradas...")
    resultados = []

    # 3. Processamento de cada carteira
    for pesos in combinacoes:
        # Retorno Esperado: Soma do produto dos pesos pelos retornos esperados individuais
        retorno_carteira = np.sum(retornos_medios_anuais * pesos)
        
        # Risco (Volatilidade): Raiz quadrada de (Pesos Transpostos * Matriz Covariância * Pesos)
        risco_carteira = np.sqrt(np.dot(pesos.T, np.dot(matriz_covariancia_anual, pesos)))
        
        # Índice de Sharpe
        sharpe_ratio = (retorno_carteira - taxa_livre_risco) / risco_carteira

        # Dicionário com os resultados da iteração atual
        carteira_dict = {
            'Retorno Esperado': retorno_carteira,
            'Risco (Volatilidade)': risco_carteira,
            'Índice de Sharpe': sharpe_ratio
        }
        
        # Adiciona os pesos dos ativos individualmente para fácil leitura
        for i, ticker in enumerate(ativos_ordenados):
            carteira_dict[f'Peso {ticker}'] = pesos[i]
            
        resultados.append(carteira_dict)

    # 4. Compilação e Ordenação da Saída
    df_resultados = pd.DataFrame(resultados)
    
    # Seleciona as 10 melhores carteiras baseadas no Índice de Sharpe
    top_10 = df_resultados.sort_values(by='Índice de Sharpe', ascending=False).head(10)
    
    # Formatação visual do DataFrame para porcentagens e decimais
    formatacao = {
        'Retorno Esperado': '{:.2%}',
        'Risco (Volatilidade)': '{:.2%}',
        'Índice de Sharpe': '{:.4f}'
    }
    for ticker in ativos_ordenados:
        formatacao[f'Peso {ticker}'] = '{:.0%}'

    return top_10.style.format(formatacao)

def plotar_carteiras(df_top10, ativos):
    print("\nGerando gráfico das carteiras...")
    
    fig, ax = plt.subplots(2, 1, figsize=(12, 10))
    
    x = np.arange(1, len(df_top10) + 1)
    
    # Gráfico 1: Pesos dos Ativos (Barras Empilhadas)
    bottom = np.zeros(len(df_top10))
    
    for ativo in ativos:
        coluna = f'Peso {ativo}'
        # Extrai os pesos. Garante que os dados sejam numéricos.
        pesos = pd.to_numeric(df_top10[coluna].replace('%', '', regex=True)) 
        
        # Se os pesos estiverem em formato string com '%' devido à formatação anterior, 
        # a linha acima converte de volta. Mas o ideal é passar o DataFrame numérico.
        if pesos.max() > 1.5:  # Se estiver em escala 0-100 ao invés de 0-1, normaliza
            pesos = pesos / 100.0
            
        ax[0].bar(x, pesos, bottom=bottom, label=ativo)
        bottom += pesos
        
    ax[0].set_title('Composição das 10 Melhores Carteiras (Pesos)', fontsize=14, fontweight='bold')
    ax[0].set_ylabel('Proporção (0 a 1)')
    ax[0].set_xticks(x)
    ax[0].set_xticklabels([f'#{i}' for i in x])
    ax[0].legend(loc='center left', bbox_to_anchor=(1, 0.5), title="Ativos") 
    
    # Gráfico 2: Retorno, Risco e Sharpe Ratio
    ax2 = ax[1]
    ax3 = ax2.twinx()
    
    width = 0.35 # Largura das barras
    
    retornos = pd.to_numeric(df_top10['Retorno Esperado'].astype(str).str.replace('%', '')) / 100 \
               if df_top10['Retorno Esperado'].dtype == object else df_top10['Retorno Esperado']
               
    riscos = pd.to_numeric(df_top10['Risco (Volatilidade)'].astype(str).str.replace('%', '')) / 100 \
             if df_top10['Risco (Volatilidade)'].dtype == object else df_top10['Risco (Volatilidade)']
             
    sharpe = pd.to_numeric(df_top10['Índice de Sharpe'])

    # Plota Barras para Retorno e Risco
    ax2.bar(x - width/2, retornos, width, label='Retorno Esperado', color='#2ca02c', alpha=0.8)
    ax2.bar(x + width/2, riscos, width, label='Risco (Volatilidade)', color='#d62728', alpha=0.8)
    
    # Plota Linha para o Índice de Sharpe no eixo Y secundário
    ax3.plot(x, sharpe, color='#1f77b4', marker='o', linewidth=2, markersize=8, label='Índice de Sharpe')
    
    # Configurações de texto e eixos
    ax2.set_title('Desempenho: Retorno vs Risco vs Índice de Sharpe', fontsize=14, fontweight='bold')
    ax2.set_ylabel('Taxa (Decimal)')
    ax3.set_ylabel('Índice de Sharpe', color='#1f77b4', fontweight='bold')
    ax3.tick_params(axis='y', labelcolor='#1f77b4')
    
    ax2.set_xticks(x)
    ax2.set_xticklabels([f'#{i}' for i in x])
    
    # Unifica as legendas do Gráfico 2
    linhas_1, labels_1 = ax2.get_legend_handles_labels()
    linhas_2, labels_2 = ax3.get_legend_handles_labels()
    ax2.legend(linhas_1 + linhas_2, labels_1 + labels_2, loc='center left', bbox_to_anchor=(1.05, 0.5))
    
    # Ajusta o layout e exibe
    plt.tight_layout()
    plt.show()

# ==========================================
# Execução do Programa
# ==========================================
if __name__ == "__main__":
    meus_ativos = ["SPY", "QQQ", "VTI", "SCHD", "AAPL"]
    peso_max = 0.30

    melhores_carteiras = analisar_carteiras(meus_ativos, peso_maximo=peso_max)
    
    if melhores_carteiras is not None:
        print("\n=== AS 10 MELHORES CARTEIRAS (Ordenadas pelo Índice de Sharpe) ===")
        
        df_para_plot = melhores_carteiras.data if hasattr(melhores_carteiras, 'data') else melhores_carteiras
        plotar_carteiras(df_para_plot, ativos=meus_ativos)