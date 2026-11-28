# Relatório de Calibração — Spectra

Dataset: 9 imagens reais, 8 imagens de IA. Gerado em 2026-11-27 23:54.

Modo original: cada imagem foi analisada no formato e na resolução em que está. Compare com `--normalize auto` para ver o quanto o resultado depende de formato e resolução.

## 0. Composição do dataset e vieses

| Classe | N | Formatos | Megapixels (mín / mediana / máx) | Tamanho mais comum |
|---|---|---|---|---|
| real | 9 | jpeg: 9 | 5.16 / 17.92 / 24.00 | 4220x2649 (1×) |
| ia | 8 | png: 7, webp: 1 | 0.22 / 0.22 / 1.02 | 640x344 (7×) |

Características do arquivo que **não** dizem nada sobre a origem da imagem. Se alguma delas separa as classes, qualquer métrica correlacionada com ela vai parecer boa sem ser:

| Característica | AUC | Poder discriminativo |
|---|---|---|
| megapixels | 0.000 | 1.000 ⚠️ |
| lado maior (px) | 0.000 | 1.000 ⚠️ |
| tamanho do arquivo (KB) | 0.000 | 1.000 ⚠️ |
| formato = jpeg | 0.000 | 1.000 ⚠️ |
| formato = png | 0.938 | 0.938 ⚠️ |
| formato = webp | 0.562 | 0.562 |

⚠️ **Viés no dataset:** megapixels, lado maior (px), tamanho do arquivo (KB), formato = jpeg, formato = png separa(m) as classes sozinho(s) (poder ≥ 0.80). Os limiares sugeridos abaixo podem estar aprendendo formato/resolução, não origem. Equilibre o dataset (mesmos formatos e resoluções nas duas classes) ou rode com `--normalize auto`.

## 1. Analisadores que rodaram

| Analisador | OK | Falhou |
|---|---|---|
| metadata | 17 | 0 |
| neural | 0 | 17 |
| clip | 0 | 17 |
| noise | 17 | 0 |
| statistical | 17 | 0 |
| wavelet | 17 | 0 |
| spectral | 17 | 0 |
| artifacts | 17 | 0 |

⚠️ **O detector neural não rodou** (peso de 60–72% no app). Este relatório NÃO mede o desempenho que o app tem com os modelos instalados.

⚠️ Os protótipos CLIP não registram com quais imagens foram gerados. Se vieram deste dataset, as métricas do CLIP estão infladas. Gere de novo com `python build_clip_prototypes.py` para que o registro seja salvo.

## 2. Desempenho do composite score ATUAL (app.py, corte em 50)

| | Previsto: Real | Previsto: IA |
|---|---|---|
| **Real de verdade** | 5 (TN) | 4 (FP) |
| **IA de verdade** | 1 (FN) | 7 (TP) |

Acurácia: 70.59% | Precisão: 63.64% | Recall: 87.50% | F1: 73.68%

AUC do composite: 0.694. Na faixa inconclusiva (41–59): 11 de 17 imagens. Correlação (Spearman) do composite com megapixels: -0.18.

⚠️ Acurácia abaixo de 75% — indica que os pesos/thresholds atuais não estão bem calibrados para este dataset.

## 3. Desempenho de cada analisador isoladamente (score bruto, corte em 50)

| Analisador | N | AUC | Acurácia | Precisão | Recall | F1 |
|---|---|---|---|---|---|---|
| metadata | 17 | 0.500 | 47.06% | 47.06% | 100.00% | 64.00% |
| noise | 17 | 0.562 | 47.06% | 44.44% | 50.00% | 47.06% |
| statistical | 17 | 0.764 | 64.71% | 57.14% | 100.00% | 72.73% |
| wavelet | 17 | 0.319 | 41.18% | 25.00% | 12.50% | 16.67% |
| spectral | 17 | 0.500 | 47.06% | 47.06% | 100.00% | 64.00% |
| artifacts | 17 | 0.500 | 47.06% | 47.06% | 100.00% | 64.00% |

AUC próximo de 0.50 = o analisador não está discriminando nada no seu dataset (é ruído). AUC > 0.80 = sinal forte.

## 4. Ranking de métricas internas por poder discriminativo (AUC)

Estas são as métricas cruas por trás de cada score — use para recalibrar os thresholds hardcoded no código de cada analisador. A coluna ρ mostra a correlação da métrica com a resolução (megapixels); |ρ| ≥ 0.70 (⚠️) indica que ela pode estar medindo resolução em vez de origem.

| Métrica | N | AUC | Direção | Threshold sugerido | TPR | FPR | ρ megapixels |
|---|---|---|---|---|---|---|---|
| `artifacts.jpeg_grid_ratio` | 17 | 0.000 | valor baixo → IA | 1.0629 | 100.00% | 0.00% | +0.93 ⚠️ |
| `spectral.hf_spectral_flatness` | 17 | 0.875 | valor alto → IA | 0.9705 | 75.00% | 11.11% | -0.52 |
| `statistical.r_entropy` | 17 | 0.153 | valor baixo → IA | 7.1040 | 87.50% | 11.11% | +0.50 |
| `statistical.g_entropy` | 17 | 0.181 | valor baixo → IA | 7.0381 | 87.50% | 11.11% | +0.54 |
| `wavelet.energy_coarse` | 17 | 0.819 | valor alto → IA | 120.5852 | 75.00% | 22.22% | -0.66 |
| `wavelet.kurtosis_coarse` | 17 | 0.194 | valor baixo → IA | 2.4630 | 75.00% | 11.11% | +0.51 |
| `statistical.avg_entropy` | 17 | 0.236 | valor baixo → IA | 7.0697 | 87.50% | 22.22% | +0.46 |
| `statistical.score` | 17 | 0.764 | valor alto → IA | 52.0000 | 100.00% | 55.56% | -0.32 |
| `noise.b_noise_std` | 17 | 0.750 | valor alto → IA | 8.0868 | 75.00% | 22.22% | -0.65 |
| `spectral.hf_lf_energy_ratio` | 17 | 0.750 | valor alto → IA | 0.2102 | 75.00% | 22.22% | -0.37 |
| `noise.avg_noise_std` | 17 | 0.736 | valor alto → IA | 7.6524 | 75.00% | 33.33% | -0.64 |
| `statistical.benford_deviation` | 17 | 0.736 | valor alto → IA | 0.1377 | 87.50% | 33.33% | -0.36 |
| `noise.r_noise_std` | 17 | 0.708 | valor alto → IA | 8.5430 | 75.00% | 33.33% | -0.59 |
| `statistical.glcm_homogeneity` | 17 | 0.708 | valor alto → IA | 0.7310 | 87.50% | 33.33% | -0.10 |
| `noise.g_noise_std` | 17 | 0.694 | valor alto → IA | 4.5093 | 100.00% | 66.67% | -0.59 |
| `statistical.b_entropy` | 17 | 0.306 | valor baixo → IA | 7.1133 | 87.50% | 33.33% | +0.40 |
| `statistical.b_mean` | 17 | 0.694 | valor alto → IA | 131.8550 | 37.50% | 0.00% | -0.30 |
| `statistical.benford_correlation` | 17 | 0.306 | valor baixo → IA | 0.9728 | 62.50% | 11.11% | +0.26 |
| `wavelet.energy_medium` | 17 | 0.681 | valor alto → IA | 48.7307 | 87.50% | 44.44% | -0.56 |
| `wavelet.score` | 17 | 0.319 | valor baixo → IA | 43.5000 | 87.50% | 55.56% | +0.15 |
| `noise.channel_correlation_rg` | 17 | 0.333 | valor baixo → IA | 0.9680 | 87.50% | 44.44% | +0.25 |
| `statistical.b_std` | 17 | 0.667 | valor alto → IA | 51.6900 | 100.00% | 44.44% | -0.17 |
| `statistical.g_mean` | 17 | 0.667 | valor alto → IA | 104.2300 | 75.00% | 44.44% | -0.26 |
| `wavelet.energy_fine` | 17 | 0.667 | valor alto → IA | 22.7278 | 100.00% | 66.67% | -0.54 |
| `statistical.r_mean` | 17 | 0.639 | valor alto → IA | 100.2450 | 75.00% | 33.33% | -0.21 |
| `artifacts.orientation_coherence` | 17 | 0.625 | valor alto → IA | 0.0000 | 100.00% | 66.67% | -0.39 |
| `spectral.power_law_fit_r2` | 17 | 0.375 | valor baixo → IA | 0.9894 | 50.00% | 11.11% | +0.30 |
| `artifacts.edge_orientation_entropy` | 17 | 0.389 | valor baixo → IA | 5.1311 | 100.00% | 66.67% | +0.35 |
| `noise.avg_channel_correlation` | 17 | 0.389 | valor baixo → IA | 0.8294 | 50.00% | 22.22% | +0.21 |
| `noise.channel_correlation_rb` | 17 | 0.389 | valor baixo → IA | 0.7026 | 50.00% | 22.22% | +0.23 |
| `statistical.glcm_contrast` | 17 | 0.611 | valor alto → IA | 2.3893 | 50.00% | 11.11% | -0.45 |
| `wavelet.kurtosis_medium` | 17 | 0.389 | valor baixo → IA | 2.4947 | 37.50% | 0.00% | +0.32 |
| `wavelet.detail_corr_rg` | 17 | 0.396 | valor baixo → IA | 0.8744 | 50.00% | 22.22% | +0.17 |
| `artifacts.texture_cv` | 17 | 0.403 | valor baixo → IA | 0.2641 | 50.00% | 22.22% | +0.27 |
| `noise.g_kurtosis` | 17 | 0.597 | valor alto → IA | 9.8947 | 87.50% | 33.33% | +0.07 |
| `noise.poisson_correlation` | 17 | 0.403 | valor baixo → IA | 0.0358 | 75.00% | 44.44% | +0.03 |
| `statistical.g_std` | 17 | 0.597 | valor alto → IA | 53.4300 | 75.00% | 44.44% | -0.08 |
| `wavelet.fine_detail_tail_ratio` | 17 | 0.597 | valor alto → IA | 8.1772 | 50.00% | 22.22% | -0.01 |
| `wavelet.kurtosis_fine` | 17 | 0.597 | valor alto → IA | 9.7377 | 87.50% | 33.33% | +0.06 |
| `artifacts.edge_sharpness_cv` | 17 | 0.583 | valor alto → IA | 0.4400 | 87.50% | 44.44% | +0.07 |

## 5. Alternativa: pesos aprendidos por regressão logística

Treinada nos scores de 6 analisadores que rodaram em todas as imagens (17 amostras). Acurácia de treino: 76.47% (referência, não validação cruzada — dataset pequeno tende a superestimar; use com cautela e idealmente valide em imagens novas).

| Analisador | Peso aprendido |
|---|---|
| metadata | +0.0000 (puxa para real) |
| noise | +0.8904 (puxa para IA) |
| statistical | +1.6678 (puxa para IA) |
| wavelet | +0.2781 (puxa para IA) |
| spectral | +0.0000 (puxa para real) |
| artifacts | +0.0000 (puxa para real) |

Bias: -0.3226

Compare esses pesos com os `base_weights` hardcoded em `calculate_composite_score` (app.py) — se a ordem de importância for muito diferente, é sinal de que a ponderação manual atual não reflete o que realmente separa real de IA no seu dataset.

## Como usar este relatório

1. Comece pela seção 0: se formato ou resolução separam as classes, conserte o dataset antes de confiar em qualquer número abaixo.
2. Na seção 3, um analisador com AUC ~0.5 está adicionando ruído ao composite score, não sinal — considere reduzir seu peso ou revisar sua lógica.
3. Na seção 4, só troque um threshold hardcoded pelo sugerido se a métrica tiver AUC alto **e** ρ baixo com a resolução.
4. Repita a calibração após as mudanças, idealmente com imagens novas (não as mesmas usadas para calibrar), para confirmar que a acurácia realmente melhorou e não foi só overfitting no dataset de calibração.
