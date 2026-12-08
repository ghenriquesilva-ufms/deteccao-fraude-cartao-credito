# Deteccao de fraude em cartao de credito

Notebook (`fraude_cartao.ipynb`) que carrega a base `creditcard.csv` direto pelo link (nao esta no repositorio), trata o desbalanceamento, treina e compara modelos e explica o que leva uma transacao a ser marcada como fraude.

Base de dados: https://storage.googleapis.com/download.tensorflow.org/data/creditcard.csv

Para rodar: abra o notebook no Google Colab (ou localmente com `pip install -r requirements.txt`) e execute todas as celulas. O notebook ja esta salvo com as saidas e graficos.

## O problema e por que o desbalanceamento muda a avaliacao

Das 284.807 transacoes, so 0,17% sao fraude. Um modelo que responde "nao e fraude" para tudo acerta **99,83%** e nao detecta nenhuma fraude. Por isso a acuracia engana e a avaliacao foca na classe de fraude:

- **Recall**: das fraudes reais, quantas o modelo encontrou.
- **Precisao**: das transacoes marcadas como fraude, quantas eram mesmo.
- **F1**: equilibrio entre as duas.

## O que foi feito na preparacao dos dados

- `Amount` transformado com `np.log1p`, porque a distribuicao e muito assimetrica.
- Divisao treino/teste de 80/20 com `stratify=y`, mantendo a proporcao de fraudes nos dois conjuntos.
- Padronizacao com `StandardScaler` ajustado so no treino (e, na etapa de ajuste, dentro de um `Pipeline`) para evitar vazamento de dados.
- Desbalanceamento tratado com pesos de classe: `class_weight='balanced'` no Random Forest e `scale_pos_weight` no XGBoost.

## Comparacao entre os modelos (limiar 0,5, conjunto de teste, classe fraude)

| Modelo | Recall | Precisao | F1 | ROC AUC | PR AUC |
|---|---|---|---|---|---|
| Regressao logistica | 0,653 | 0,831 | 0,731 | 0,960 | 0,739 |
| Random Forest | 0,796 | 0,897 | 0,843 | 0,957 | 0,863 |
| XGBoost | 0,837 | 0,626 | 0,716 | 0,986 | 0,853 |

O Random Forest teve o melhor F1 e a melhor PR AUC. O XGBoost teve recall maior, mas com mais falsos alarmes. A regressao logistica serve de baseline e fica atras no recall.

## Ajuste e limiar de decisao

`GridSearchCV` (3 folds, `scoring='recall'`) sobre um `Pipeline` com padronizacao e Random Forest. Melhores parametros: `max_depth=10`, `min_samples_leaf=1`, `n_estimators=100`, com recall de 0,820 na validacao cruzada.

Efeito do limiar no modelo ajustado (98 fraudes no teste):

| Limiar | Recall | Precisao | Fraudes perdidas | Falsos alarmes |
|---|---|---|---|---|
| 0,5 | 0,857 | 0,672 | 14 | 41 |
| 0,4 | 0,867 | 0,545 | 13 | 71 |
| **0,3** | **0,898** | **0,395** | **10** | **135** |
| 0,2 | 0,898 | 0,195 | 10 | 364 |
| 0,1 | 0,918 | 0,051 | 8 | 1677 |

**Limiar escolhido: 0,3.** Ele encontra 88 das 98 fraudes (recall 0,898), contra 84 com o limiar 0,5. O custo e subir de 41 para 135 falsos alarmes. Abaixo de 0,3 o recall nao melhora e os falsos alarmes disparam, entao 0,3 e o ponto onde ganhar recall ainda compensa.

## O que o SHAP mostrou

O SHAP foi calculado sobre o XGBoost, com uma amostra de 2.000 transacoes de teste. Pelo valor medio absoluto do SHAP, as variaveis mais influentes foram `V14` (1,62), `V4` (1,41), `V10` (0,72) e `V12` (0,68), seguidas de longe por `V8`, `V11`, `V18` e `V26` (todas em torno de 0,3).

A direcao do efeito, olhando o grafico de resumo e a correlacao entre o valor da variavel e o seu SHAP na amostra:

- `V14`, `V10` e `V12`: valores **baixos** empurram a previsao para fraude (correlacao entre valor e SHAP de -0,90, -0,71 e -0,82).
- `V4`: valores **altos** empurram para fraude (correlacao de +0,93).

A importancia do Random Forest ajustado confirma o quadro: `V14` (0,19), `V10` (0,12), `V4` (0,11), `V12` (0,10) e `V17` (0,10) lideram, e as quatro primeiras do SHAP estao entre as cinco do topo. Dois modelos diferentes apontando para as mesmas variaveis da confianca de que o sinal nao e acaso de um algoritmo so.

Limite da interpretacao: `V1` a `V28` vem de PCA, entao sabemos **quais** componentes pesam e em que direcao, mas nao o que representam no mundo real (valor, local, horario). Tambem e uma amostra de 2.000 transacoes, entao o ranking das variaveis de pouco peso pode mudar com outra amostra.
