# ECAC — Music Emotion Recognition (MERGE)

Projeto da unidade curricular **Feature Engineering for Machine Learning (ECAC)**: previsão do quadrante emocional (`Q1`, `Q2`, `Q3`, `Q4`) no plano *Valence–Arousal* a partir de áudio, letras, capas de álbum e metadados.

---

## Estrutura dos Entregáveis

```text
ECAC-Projeto/
├── a.ipynb                         # Relatório completo + código executável (Secções 1 a 16.5, com outputs guardados)
├── requirements.txt                # Dependências completas (notebook + aplicação)
├── README.md                       # Instruções de instalação e execução
├── base_app/                       # Aplicação Streamlit integrada com o pipeline final (Secção 16)
│   ├── app.py                      # Interface Streamlit
│   ├── contract.py                 # Contrato entre a interface e o pipeline
│   ├── student_pipeline.py         # Pipeline final integrado (PANNs CNN14 + SBERT + ResNet-50 -> LDA(3) -> kNN(17))
│   ├── model.joblib                # Modelo final ajustado nas 908 músicas de treino limpas
│   ├── ecac_extractors/            # Extratores pré-treinados empacotados
│   ├── requirements.txt            # Dependências da aplicação
│   └── README.md                   # Documentação original da aplicação base
├── ECAC_pretrained_extractors/     # Pacote de extratores pré-treinados fornecidos
└── dataset/                        # Dados MERGE_ECAC fornecidos pelos docentes (não incluídos no zip: colocar aqui a pasta dataset/)
```

---

## 1. Instalação num ambiente limpo

Requer **Python 3.12+**. Na raiz do projeto:

```bash
python -m venv .venv
```

**Windows (PowerShell):**
```powershell
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

**Linux / macOS:**
```bash
source .venv/bin/activate
pip install -r requirements.txt
```

---

## 2. Executar o Notebook (`a.ipynb`)

O relatório é entregue no formato *"the notebook as the report"*: todas as respostas numeradas (`1` a `16.5`), incluindo a grelha da Secção `12`, a tabela resumo das 5 experiências (`14.1`) e a demonstração de paridade de 10 músicas na aplicação (`16.3`), encontram-se em células Markdown junto ao código e outputs que as produzem, com *random seeds* fixas (`SEED = 42`).

```bash
jupyter notebook a.ipynb
```

Para reproduzir do início ao fim num ambiente limpo: selecionar **Restart & Run All**.  
*(Nota: na primeira execução sem os ficheiros de cache `.npz`, os extratores pré-treinados descarregam automaticamente os pesos oficiais de PANNs CNN14, SBERT e ResNet-50.)*

---

## 3. Executar a Aplicação Base (`base_app/`)

A pasta `base_app/` deve permanecer **ao lado de `dataset/`** (mesmo diretório pai). Por causa do tamanho (cerca de 1 GB), a pasta `dataset/` não vai no zip de entrega: basta copiar para a raiz do projeto a pasta `dataset/` fornecida pelos docentes, com a estrutura `dataset/build/MERGE_ECAC/...` e `dataset/dataset/{audio,lyrics,album_covers}/`. O notebook (`a.ipynb`) usa os mesmos caminhos.

### Lançar a interface web (Streamlit):
```bash
cd base_app
streamlit run app.py
```

A aplicação permite escolher uma música do catálogo ou introduzir campos manualmente, carregar ficheiros de áudio (`.mp3`), letra (`.txt`) e capa (`.jpg`/`.png`), e devolve:
* o **quadrante previsto** (`Q1`–`Q4`),
* a **confiança** e as **probabilidades por quadrante** (fração dos `k = 17` vizinhos mais próximos),
* a lista de ficheiros em falta (`missing_inputs`) tratados por imputação pela mediana do treino.

### Re-treinar `base_app/model.joblib` (opcional):
Se for alterado algum passo em `base_app/student_pipeline.py`:
```bash
cd base_app
python student_pipeline.py
```

---

## Resumo do Pipeline Final

* **Limpeza (Secção 4.1.6):** 908 músicas de treino (remoção de duplicados exatos, gravações MD5 duplicadas e sobreposições na fronteira de teste; partição de teste de 409 músicas intocada até 14.2).
* **Representação vencedora (Secção 12):** *Learned embeddings* concatenados (`4480` colunas = `PANNs CNN14` 2048d + `SBERT` 384d + `ResNet-50` 2048d; zero colunas de metadados).
* **Pré-processamento e redução:** `SimpleImputer(strategy="median")` $\rightarrow$ `StandardScaler()` $\rightarrow$ `LinearDiscriminantAnalysis(n_components=3)`.
* **Balanceamento (Secção 13):** `untreated` (mantido por superar `SMOTE` e `RandomUnderSampler` em F1 Macro nas *priors* da partição).
* **Classificador (Secção 14.2):** `KNeighborsClassifier(n_neighbors=17, metric="manhattan", weights="uniform")`.
