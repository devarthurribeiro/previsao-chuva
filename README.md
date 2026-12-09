# Previsao de Probabilidade de Chuva para o Dia Seguinte (Natal/RN)

Aplicacao de Machine Learning para **classificacao binaria probabilistica** que estima a probabilidade de ocorrer chuva significativa (`> 1.0 mm`) no dia seguinte em **Natal/RN**, utilizando dados meteorologicos reais da API aberta **Open-Meteo** e interface interativa em **Streamlit**.

---

## Canvas de Projeto de Ciencia de Dados

| Bloco | Descricao |
| :--- | :--- |
| **1. Caracterizacao do Problema** | **Objetivo:** Estimar a probabilidade de chover no dia seguinte (`chove_amanha = 1` quando `precipitation_sum > 1.0 mm`) em Natal/RN (`-5.7945, -35.2110`).<br>**Contexto e Publico:** Apoio a decisao diaria de moradores, estudantes e operacoes urbanas sujeitas a chuva.<br>**Tipo de Tarefa:** Classificacao binaria probabilistica com saida continua entre `0%` e `100%` (`predict_proba`). |
| **2. Fontes de Dados** | **Origem:** API historica [Open-Meteo Archive](https://archive-api.open-meteo.com/v1/archive) (treino) e Forecast API (inferencia em tempo real), sem necessidade de chave de API.<br>**Janela Historica:** Dados diarios a partir de `2021-01-01` ate a data consolidada mais recente (respeitando o atraso de ~5 dias da reanalise).<br>**Variaveis Brutas (`daily`):** `temperature_2m_max`, `temperature_2m_min`, `relative_humidity_2m_mean`, `pressure_msl_mean`, `wind_speed_10m_max`, `precipitation_sum`. |
| **3. Solucao Proposta** | **Engenharia de Features (`FEATURE_COLUMNS`):** 11 atributos diarios cobrindo temperatura (`temp_max`, `temp_min`, `amplitude_termica`), umidade (`umidade_media`, `umidade_media_3d`), pressao (`pressao_media`, `delta_pressao_24h`), vento (`vento_max`), persistencia (`chuva_hoje`) e sazonalidade ciclica (`mes_sin`, `mes_cos`).<br>**Validacao Sem Vazamento:** Split temporal estrito com os **80% dias mais antigos para treino** e **20% mais recentes para teste**.<br>**Modelos Candidatos (com `StandardScaler` em `Pipeline`):** `SVC(kernel="rbf", class_weight="balanced", probability=True)`, `MLPClassifier(hidden_layer_sizes=(32, 16))` e `KNeighborsClassifier(n_neighbors=11)`.<br>**Entrega:** Exportacao do melhor `Pipeline` em `modelo_chuva.joblib`, matriz de confusao em `confusion_matrix.png` e aplicacao web em `app.py`. |
| **4. Indicadores Qualitativos e Quantitativos** | **Metrica Principal de Selecao:** `ROC-AUC` no conjunto de teste temporal (avalia qualidade do ranqueamento probabilistico em diferentes limiares).<br>**Metricas Complementares:** `F1-Score`, `Precision`, `Recall` (`classification_report`) e matriz de confusao (`confusion_matrix.png`).<br>**Indicadores Qualitativos:** Reprodutibilidade (`random_state=42` e `requirements.txt`), ausencia de vazamento temporal (sem shuffle e scaler ajustado apenas no treino), contrato de features unico entre treino e app, e interpretacao clara do nivel de risco para usuarios nao tecnicos. |

---

## Estrutura do Projeto

- `train.py`: Script completo de coleta na Open-Meteo, engenharia de features, split temporal 80/20, treinamento dos 3 pipelines, selecao por ROC-AUC e exportacao de `modelo_chuva.joblib` e `confusion_matrix.png`.
- `notebook_colab.ipynb`: Versao didatica e comentada do fluxo de treinamento pronta para execucao no Google Colab.
- `app.py`: Interface interativa em Streamlit para consulta da previsao em tempo real e simulacoes.
- `modelo_chuva.joblib`: `Pipeline` scikit-learn vencedor pronto para `predict_proba`.
- `confusion_matrix.png`: Matriz de confusao do modelo vencedor no conjunto de teste.
- `requirements.txt`: Lista de dependencias Python do projeto.

---

## Como Executar

### 1. Execucao Local (com `.venv`)

#### Windows (PowerShell)
```powershell
# 1. Criar e ativar o ambiente virtual (caso ainda nao exista)
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. Instalar dependencias
pip install -r requirements.txt

# 3. Treinar os modelos e gerar modelo_chuva.joblib + confusion_matrix.png
python train.py

# 4. Iniciar a aplicacao Streamlit
streamlit run app.py
```

#### Linux / macOS
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python train.py
streamlit run app.py
```

### 2. Google Colab

1. Acesse [Google Colab](https://colab.research.google.com/) e faca upload do arquivo `notebook_colab.ipynb`.
2. Caso necessario, descomente a celula de instalacao (`!pip install -q ...`) no topo do notebook.
3. Execute todas as celulas em ordem (`Ambiente de execucao > Executar tudo`).
4. Ao final, utilize a celula de download (`files.download("modelo_chuva.joblib")`) para salvar o modelo treinado, se desejar.

### 3. Deploy no Streamlit Community Cloud

1. Suba os arquivos do projeto para um repositorio no GitHub (`app.py`, `requirements.txt`, `modelo_chuva.joblib`, `confusion_matrix.png` e `train.py`).
2. Acesse [share.streamlit.io](https://share.streamlit.io/) e conecte sua conta GitHub.
3. Clique em **New app**, selecione o repositorio, a branch principal e informe `app.py` como **Main file path**.
4. Clique em **Deploy!** O Streamlit Cloud instalara automaticamente os pacotes de `requirements.txt` e servira a aplicacao com o modelo pre-treinado `modelo_chuva.joblib`.