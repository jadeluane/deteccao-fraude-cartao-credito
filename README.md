# Detecção de Fraude em Cartão de Crédito

Projeto desenvolvido como desafio prático da DIO para detectar fraudes em transações reais de cartão de crédito, lidando com um cenário altamente desbalanceado.

## 1. O problema e por que a acurácia engana
A base possui cerca de 99,83% de transações normais (`Class = 0`) e apenas **0,17% de fraudes (`Class = 1`)**. Um modelo que simplesmente previsse "não fraude" para todas as transações teria >99,8% de acurácia, mas não detectaria nenhuma fraude.

Por isso, a avaliação foca na **classe de fraude**:
- **Recall:** quantas fraudes reais o modelo conseguiu encontrar.
- **Precisão:** quantas transações marcadas como fraude eram realmente fraude.
- **F1-score:** equilíbrio entre precisão e recall.
- **Curva Precisão-Recall (PR-AUC):** mais informativa que a curva ROC em dados desbalanceados.

## 2. Preparação dos dados
- Leitura direta pela URL pública (o arquivo CSV não é versionado no repositório).
- Criação de `Amount_log` com `np.log1p` para reduzir a assimetria dos valores.
- Divisão em treino/teste (`80/20`) com `stratify=y` para manter a proporção de fraudes.
- Padronização com `StandardScaler` dentro de um `Pipeline` (evitando *data leakage*).

## 3. Comparação entre os modelos
|index|Modelo|Recall \(fraude\)|Precisão \(fraude\)|F1 \(fraude\)|ROC-AUC|PR-AUC|
|---|---|---|---|---|---|---|
|2|XGBoost|0\.8673469387755102|0\.3469387755102041|0\.4956268221574344|0\.9802715824652878|0\.8281722000648665|
|1|Random Forest \(balanced\)|0\.7448979591836735|0\.9605263157894737|0\.8390804597701149|0\.9529070614599244|0\.8540809518127923|
|0|Logistic Regression \(baseline\)|0\.6530612244897959|0\.8311688311688312|0\.7314285714285714|0\.959492681428227|0\.7386027537163764|


## 4. Limiar de decisão e explicabilidade (SHAP)

### Ajuste do limiar de decisão (`0.5` vs `0.3`)
Por padrão, os classificadores marcam uma transação como fraude quando a probabilidade prevista é ≥ `0.5`. Em problemas de fraude, porém, deixar passar uma fraude real (falso negativo) costuma gerar um prejuízo maior do que revisar uma transação legítima (falso positivo).

Testei os limiares **`0.5`** e **`0.3`** no modelo **[nome do modelo, ex.: XGBoost]**:
- **Limiar `0.5`:** Recall = `[valor]`, Precisão = `[valor]`, F1 = `[valor]`.
- **Limiar `0.3`:** Recall = `[valor]`, Precisão = `[valor]`, F1 = `[valor]`.

**Limiar escolhido:** **`0.3`** *(ou `0.5`, conforme o seu resultado)*. Reduzir o limiar para `0.3` torna o modelo mais sensível a padrões suspeitos, **aumentando o recall** (mais fraudes reais detectadas), ao custo de uma **queda na precisão** (mais falsos positivos, ou seja, mais transações normais encaminhadas para verificação). No contexto de negócio de prevenção a fraudes, esse *trade-off* é vantajoso quando o custo da revisão manual/bloqueio temporário é menor que o custo da fraude não detectada.

### Explicabilidade com SHAP
Como as variáveis `V1` a `V28` passaram por PCA para anonimização, o SHAP foi usado para interpretar o peso e a direção de cada variável nas previsões:
- **Principais variáveis (visão global):** **[ex.: `V14`, `V12`, `V10`, `V17` e `V4`]** tiveram o maior impacto médio nas decisões do modelo.
- **Direção da influência:** no `summary_plot`, **[descreva o que apareceu no seu gráfico — ex.: valores baixos (azuis) de `V14` e `V12` empurraram a previsão para a direita (fraude), enquanto valores mais altos reduziram o risco]**.
- **Decisão individual (`waterfall`):** na transação fraudulenta analisada, as variáveis **[ex.: `V14`, `V17` e `V10`]** foram as que mais elevaram a probabilidade em relação ao valor base do modelo, explicando por que ela foi classificada como fraude.

## 5. O que mudei em relação à aula da Expert

Para aprofundar o aprendizado e reforçar boas práticas de Machine Learning, apliquei os seguintes ajustes em relação ao fluxo base apresentado na aula *(mantenha apenas os itens que você realmente executou no seu notebook)*:

- **Prevenção de *data leakage* com `Pipeline`:** encapsulei o `StandardScaler` e cada modelo dentro de um `Pipeline` do scikit-learn, garantindo que a padronização seja ajustada apenas com os dados de treino e nunca vaze informações do teste.
- **Tratamento de desbalanceamento no XGBoost:** calculei explicitamente o `scale_pos_weight` a partir da proporção real de classes do conjunto de treino (`negativos / positivos`) e usei `eval_metric="aucpr"` para priorizar a área sob a curva Precisão-Recall.
- **Padronização da avaliação comparativa:** criei uma função única para comparar todos os modelos lado a lado com `Recall`, `Precisão`, `F1` da classe de fraude, `ROC-AUC` e `PR-AUC`, além de plotar as curvas ROC e Precisão-Recall no mesmo gráfico.
- **Validação estratificada no `GridSearchCV`:** utilizei `StratifiedKFold` junto ao `scoring="recall"` para manter a proporção de fraudes em todos os *folds* durante a busca de hiperparâmetros.
- **Explicação individual além da global:** além do `summary_plot` do SHAP, adicionei um gráfico `waterfall` para inspecionar uma transação fraudulenta específica e entender o que levou o modelo a sinalizá-la.

## 6. Como executar
1. Abra `deteccao_fraude_cartao.ipynb` no Google Colab.
2. Execute as células na ordem — o dataset é carregado automaticamente pela URL.
