#!/usr/bin/env python3
"""
calibrate.py — Ferramenta de calibração empírica para o Spectra.

PROBLEMA QUE ESTE SCRIPT RESOLVE
---------------------------------
Todos os thresholds usados nos 6 analisadores (ex: `poisson_corr > 0.30`,
`spectral_slope_alpha entre 0.85 e 1.30`, `edge_cv > 0.65`) foram definidos
manualmente, sem validação contra imagens reais. Este script substitui o
"chute" por medição: roda os analisadores num dataset rotulado por você
(fotos reais de um lado, imagens de IA de outro) e responde duas perguntas
para cada métrica interna:

  1. Essa métrica REALMENTE separa real de IA no seu dataset? (AUC)
  2. Se sim, qual é o ponto de corte ótimo? (threshold via estatística de Youden)

Também avalia a acurácia do composite score ATUAL do app.py (matriz de
confusão, precisão, recall) para você ter uma linha de base antes de mexer
em qualquer threshold.

COMO USAR
---------
1. Organize seu dataset em duas pastas:

     dataset/
       real/   <- fotos tiradas por câmera/celular (o mais variado possível:
                   com e sem EXIF, direto da câmera E baixadas do
                   WhatsApp/Instagram/Twitter, para testar robustez real)
       ai/     <- imagens geradas por IA (várias ferramentas: Midjourney,
                   SDXL, Flux, DALL-E, etc., com e sem metadados)

   Quanto mais imagens e mais variadas as fontes, mais confiável o resultado.
   Recomendo pelo menos 30-50 de cada categoria para um sinal minimamente
   estável; 150+ de cada é o ideal para calibração de produção.

   As duas classes precisam ter formatos e resoluções parecidos. Se as fotos
   reais forem JPEG grandes e as de IA PNG pequenos, as heurísticas "aprendem"
   formato e resolução em vez de origem. O relatório mede esse viés (seção 0).

2. Rode:

     python calibrate.py --real-dir dataset/Real --ai-dir dataset/AI --output-dir resultados

   Opções:
     --normalize auto   reduz todas as imagens ao menor lado maior do dataset e
                        regrava todas no mesmo formato antes de analisar
                        (metadados continuam lidos do original). Compare com a
                        execução sem a opção para ver o quanto o resultado
                        depende de formato/resolução.
     --skip-neural      não roda o detector neural (mais rápido, mas o composite
                        deixa de ser o de produção).
     --project-root     diretório com app.py e analyzers/ (padrão: o deste script).

   O CLIP é excluído nas imagens usadas para gerar os protótipos
   (build_clip_prototypes.py registra quais foram), para não avaliar o
   protótipo nos próprios dados de treino.

3. O script gera:
     - calibration_report.md   (leitura humana: rankeia métricas por AUC,
                                 sugere thresholds, mostra confusão atual)
     - calibration_data.csv    (todas as métricas extraídas, uma linha por
                                 imagem — útil para você plotar/explorar)
     - calibration_raw.json    (mesmo dado em JSON, para uso programático)

O QUE FAZER COM O RESULTADO
----------------------------
Métricas com AUC próximo de 0.5 não separam nada no seu dataset — o
analisador correspondente pode estar medindo ruído, ou a heurística não é
válida para o tipo de imagem que você está classificando. Métricas com AUC
alto (>0.80) são sinais fortes; use o threshold sugerido para substituir o
valor "chutado" no código do analisador correspondente.
"""

import argparse
import csv
import hashlib
import json
import os
import shutil
import sys
import tempfile
import time
import traceback

import numpy as np
from PIL import Image
from scipy.stats import rankdata, spearmanr

IMAGE_EXTENSIONS = {'.jpg', '.jpeg', '.png', '.webp', '.bmp', '.tiff', '.tif'}


# --------------------------------------------------------------------------
# Coleta de dados
# --------------------------------------------------------------------------

def list_images(directory):
    if not os.path.isdir(directory):
        raise FileNotFoundError(f"Diretório não encontrado: {directory}")
    paths = []
    for name in sorted(os.listdir(directory)):
        ext = os.path.splitext(name)[1].lower()
        if ext in IMAGE_EXTENSIONS:
            paths.append(os.path.join(directory, name))
    return paths


def flatten_metrics(analyses, prefix_sep='.'):
    """
    Achata o dicionário de análises em pares chave->valor numéricos, com
    prefixo do analisador (ex: 'noise.poisson_correlation', 'spectral.alpha').
    Ignora valores não-numéricos (strings, listas, base64 de visualização).

    Analisadores que falharam ficam de fora (score None, sem métricas). Antes
    entravam com o score 50 de fallback, o que puxava a AUC deles para 0.5 e
    escondia que não tinham rodado.
    """
    flat = {}
    for analyzer_name, result in analyses.items():
        if result.get('failed'):
            flat[f'{analyzer_name}{prefix_sep}score'] = None
            continue
        flat[f'{analyzer_name}{prefix_sep}score'] = result.get('score')
        metrics = result.get('details', {}).get('metrics', {})
        for metric_name, value in metrics.items():
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                flat[f'{analyzer_name}{prefix_sep}{metric_name}'] = float(value)
    return flat


def file_sha1(path):
    h = hashlib.sha1()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def image_info(path):
    """Características do arquivo que NÃO dizem nada sobre a origem da imagem.
    Se elas separam as classes, o dataset tem um viés que as heurísticas aprendem."""
    with Image.open(path) as img:
        w, h = img.size
        fmt = (img.format or 'unknown').lower()
    return {
        'format': fmt,
        'width': w,
        'height': h,
        'megapixels': w * h / 1e6,
        'max_side': max(w, h),
        'file_size_kb': os.path.getsize(path) / 1024.0,
    }


def normalize_image(path, out_dir, max_side, fmt):
    """
    Cópia da imagem com o mesmo tamanho máximo e o mesmo formato para todas as
    classes. Remove o atalho "IA = PNG pequeno, real = JPEG grande" que um
    dataset desequilibrado oferece às heurísticas forenses.
    """
    with Image.open(path) as img:
        img = img.convert('RGB')
    w, h = img.size
    if max(w, h) > max_side:
        scale = max_side / max(w, h)
        img = img.resize((max(1, round(w * scale)), max(1, round(h * scale))), Image.Resampling.LANCZOS)
    base = hashlib.sha1(path.encode('utf-8')).hexdigest()[:12]
    if fmt == 'png':
        out = os.path.join(out_dir, f'{base}.png')
        img.save(out, 'PNG')
    else:
        out = os.path.join(out_dir, f'{base}.jpg')
        img.save(out, 'JPEG', quality=90)
    return out


def load_clip_training_hashes(prototypes_path):
    """
    Devolve (existe, hashes) dos protótipos CLIP. hashes é None quando o arquivo
    foi gerado por uma versão antiga do build_clip_prototypes.py que não
    registrava quais imagens usou.
    """
    if not os.path.exists(prototypes_path):
        return False, None
    with np.load(prototypes_path) as data:
        if 'train_hashes' not in data:
            return True, None
        return True, {str(h) for h in data['train_hashes']}


def run_analyzers_on_dataset(real_paths, ai_paths, analyze_funcs, normalize=None,
                             clip_train_hashes=None):
    """
    Roda todos os analisadores em cada imagem do dataset.
    Retorna lista de dicts: {'path', 'label' (1=ai, 0=real), 'analyses', **metrics_achatadas}

    normalize: None ou (max_side, formato). Os metadados são sempre lidos do
    arquivo original (a cópia normalizada não tem metadados).
    clip_train_hashes: imagens usadas para gerar os protótipos CLIP. Nelas o
    CLIP é excluído, porque seria avaliado nos próprios dados de treino.
    """
    rows = []
    all_paths = [(p, 0) for p in real_paths] + [(p, 1) for p in ai_paths]
    total = len(all_paths)
    tmp_dir = tempfile.mkdtemp(prefix='spectra_calib_') if normalize else None

    try:
        for i, (path, label) in enumerate(all_paths, 1):
            print(f"[{i}/{total}] Analisando: {os.path.basename(path)}")
            info = image_info(path)
            sha1 = file_sha1(path)
            work_path = normalize_image(path, tmp_dir, *normalize) if normalize else path

            analyses = {}
            for key, func in analyze_funcs.items():
                target = path if key == 'metadata' else work_path
                try:
                    analyses[key] = func(target)
                except Exception as e:
                    print(f"  AVISO: {key} falhou em {path}: {e}")
                    analyses[key] = {'score': None, 'details': {'metrics': {}}, 'failed': True}

            contaminated = bool(clip_train_hashes) and sha1 in clip_train_hashes
            if contaminated and 'clip' in analyses:
                analyses['clip'] = {'score': None, 'failed': True, 'details': {
                    'metrics': {}, 'error': 'imagem usada no treino dos protótipos CLIP'}}

            row = {'path': path, 'label': label, '_info': info, '_sha1': sha1,
                   '_clip_contaminated': contaminated}
            row.update(flatten_metrics(analyses))
            row['_analyses'] = analyses
            rows.append(row)
    finally:
        if tmp_dir:
            shutil.rmtree(tmp_dir, ignore_errors=True)

    return rows


# --------------------------------------------------------------------------
# Estatística: AUC via Mann-Whitney U (rank-based) e threshold ótimo (Youden)
# --------------------------------------------------------------------------

def compute_auc(values, labels):
    """
    AUC = probabilidade de que um exemplo positivo (label=1, IA) tenha valor
    maior que um exemplo negativo (label=0, real), estimada por ranking
    (equivalente à estatística U de Mann-Whitney / Wilcoxon).
    Não depende de sklearn.
    """
    values = np.asarray(values, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.int64)

    n_pos = int(np.sum(labels == 1))
    n_neg = int(np.sum(labels == 0))
    if n_pos == 0 or n_neg == 0:
        return None

    ranks = rankdata(values)
    sum_ranks_pos = float(np.sum(ranks[labels == 1]))
    auc = (sum_ranks_pos - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)
    return float(auc)


def best_threshold_youden(values, labels):
    """
    Encontra o threshold que maximiza a estatística J de Youden (TPR - FPR),
    testando cada valor único observado como ponto de corte.
    Retorna (threshold, direção, tpr, fpr, j_statistic).
    'direção' = 'higher_is_ai' se valores altos indicam IA, 'higher_is_real' caso contrário.
    """
    values = np.asarray(values, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.int64)

    n_pos = int(np.sum(labels == 1))
    n_neg = int(np.sum(labels == 0))
    if n_pos == 0 or n_neg == 0:
        return None

    candidates = np.unique(values)
    # também testa pontos médios entre valores consecutivos (thresholds mais "limpos")
    if len(candidates) > 1:
        midpoints = (candidates[:-1] + candidates[1:]) / 2.0
        candidates = np.unique(np.concatenate([candidates, midpoints]))

    best = None
    for direction in ('higher_is_ai', 'higher_is_real'):
        for t in candidates:
            if direction == 'higher_is_ai':
                pred_ai = values >= t
            else:
                pred_ai = values < t

            tp = int(np.sum(pred_ai & (labels == 1)))
            fp = int(np.sum(pred_ai & (labels == 0)))
            fn = int(np.sum((~pred_ai) & (labels == 1)))
            tn = int(np.sum((~pred_ai) & (labels == 0)))

            tpr = tp / n_pos if n_pos else 0.0
            fpr = fp / n_neg if n_neg else 0.0
            j = tpr - fpr

            if best is None or j > best['j']:
                best = {
                    'threshold': float(t), 'direction': direction,
                    'tpr': tpr, 'fpr': fpr, 'j': j,
                    'tp': tp, 'fp': fp, 'fn': fn, 'tn': tn,
                }

    return best


def confusion_matrix_report(scores, labels, threshold=50):
    """Matriz de confusão simples usando um corte fixo (composite score >= threshold => 'IA')."""
    scores = np.asarray(scores, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.int64)
    pred_ai = scores >= threshold

    tp = int(np.sum(pred_ai & (labels == 1)))
    fp = int(np.sum(pred_ai & (labels == 0)))
    fn = int(np.sum((~pred_ai) & (labels == 1)))
    tn = int(np.sum((~pred_ai) & (labels == 0)))

    total = tp + fp + fn + tn
    accuracy = (tp + tn) / total if total else 0.0
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0

    return {
        'threshold': threshold, 'tp': tp, 'fp': fp, 'fn': fn, 'tn': tn,
        'accuracy': accuracy, 'precision': precision, 'recall': recall, 'f1': f1,
    }


# --------------------------------------------------------------------------
# Regressão logística simples (gradiente descendente, sem sklearn) —
# alternativa a pesos "chutados" no composite score, aprendida a partir do
# próprio dataset rotulado.
# --------------------------------------------------------------------------

def train_logistic_regression(X, y, epochs=3000, lr=0.5, l2=0.01):
    """
    Regressão logística com features padronizadas (z-score).
    X: matriz (n_amostras, n_features) já com apenas os 6 scores dos analisadores.
    y: rótulos (0=real, 1=ia).
    Retorna (weights, bias, mean, std) para poder aplicar em novas imagens.
    """
    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)

    mean = X.mean(axis=0)
    std = X.std(axis=0)
    std[std == 0] = 1.0
    Xn = (X - mean) / std

    n, d = Xn.shape
    w = np.zeros(d)
    b = 0.0

    for _ in range(epochs):
        z = Xn @ w + b
        p = 1.0 / (1.0 + np.exp(-z))
        grad_w = Xn.T @ (p - y) / n + l2 * w
        grad_b = np.mean(p - y)
        w -= lr * grad_w
        b -= lr * grad_b

    return w, b, mean, std


def logistic_predict_proba(X, w, b, mean, std):
    X = np.asarray(X, dtype=np.float64)
    Xn = (X - mean) / std
    z = Xn @ w + b
    return 1.0 / (1.0 + np.exp(-z))


# --------------------------------------------------------------------------
# Relatório
# --------------------------------------------------------------------------

ANALYZER_ORDER = ['metadata', 'neural', 'clip', 'noise', 'statistical', 'wavelet', 'spectral', 'artifacts']

# Faixa em que o veredito do app é "Inconclusivo" (get_verdict em app.py).
INCONCLUSIVE_BAND = (41, 59)

# Poder discriminativo (max(AUC, 1-AUC)) a partir do qual uma característica que
# não deveria importar (formato, resolução, tamanho do arquivo) vira alerta.
CONFOUND_ALERT = 0.80
# |ρ de Spearman| entre uma métrica e a resolução a partir do qual a métrica é suspeita.
RESOLUTION_RHO_ALERT = 0.70


def _subset(rows, col):
    """(valores, rótulos) só das imagens em que a coluna existe."""
    pairs = [(r.get(col), r['label']) for r in rows if r.get(col) is not None]
    return [v for v, _ in pairs], [lbl for _, lbl in pairs]


def _both_classes(labels, minimum=2):
    return sum(1 for lbl in labels if lbl == 0) >= minimum and sum(1 for lbl in labels if lbl == 1) >= minimum


def _confound_report(rows):
    """AUC de características do arquivo que não têm relação com a origem da imagem."""
    labels = [r['label'] for r in rows]
    features = {
        'megapixels': [r['_info']['megapixels'] for r in rows],
        'lado maior (px)': [r['_info']['max_side'] for r in rows],
        'tamanho do arquivo (KB)': [r['_info']['file_size_kb'] for r in rows],
    }
    for fmt in sorted({r['_info']['format'] for r in rows}):
        features[f'formato = {fmt}'] = [1.0 if r['_info']['format'] == fmt else 0.0 for r in rows]

    out = []
    for name, values in features.items():
        auc = compute_auc(values, labels)
        if auc is None:
            continue
        out.append({'feature': name, 'auc': auc, 'power': max(auc, 1 - auc)})
    out.sort(key=lambda x: -x['power'])
    return out


def _composition(rows):
    comp = {}
    for label, name in ((0, 'real'), (1, 'ia')):
        sub = [r['_info'] for r in rows if r['label'] == label]
        if not sub:
            continue
        mps = np.array([i['megapixels'] for i in sub])
        formats = {}
        for i in sub:
            formats[i['format']] = formats.get(i['format'], 0) + 1
        sizes = {}
        for i in sub:
            key = f"{i['width']}x{i['height']}"
            sizes[key] = sizes.get(key, 0) + 1
        comp[name] = {
            'n': len(sub),
            'formats': formats,
            'megapixels_min': float(mps.min()),
            'megapixels_median': float(np.median(mps)),
            'megapixels_max': float(mps.max()),
            'most_common_size': max(sizes.items(), key=lambda kv: kv[1]),
        }
    return comp


def build_report(rows, current_composite_scores, verdict_func, out_dir, run_info):
    labels = [r['label'] for r in rows]
    megapixels = [r['_info']['megapixels'] for r in rows]

    # --- 0. Composição e vieses do dataset ---
    composition = _composition(rows)
    confounds = _confound_report(rows)

    # --- Disponibilidade dos analisadores ---
    availability = {}
    for a in ANALYZER_ORDER:
        col = f'{a}.score'
        if not any(col in r for r in rows):
            continue
        ok = sum(1 for r in rows if r.get(col) is not None)
        availability[a] = {'ok': ok, 'failed': len(rows) - ok}

    # --- 1. Ranking de métricas individuais por AUC ---
    metric_names = sorted({
        k for r in rows for k in r.keys()
        if not k.startswith('_') and k not in ('path', 'label')
    })

    metric_results = []
    for m in metric_names:
        values, sub_labels = _subset(rows, m)
        if not _both_classes(sub_labels):
            continue  # analisador falhou em quase todas as imagens de uma classe
        auc = compute_auc(values, sub_labels)
        if auc is None:
            continue
        # AUC < 0.5 significa que a direção está invertida; normalizamos para "poder discriminativo"
        discriminative_power = max(auc, 1 - auc)
        bt = best_threshold_youden(values, sub_labels)
        mp_sub = [r['_info']['megapixels'] for r in rows if r.get(m) is not None]
        rho = None
        if len(set(values)) > 1 and len(set(mp_sub)) > 1:
            rho = float(spearmanr(values, mp_sub).statistic)
        metric_results.append({
            'metric': m, 'auc': auc, 'discriminative_power': discriminative_power,
            'n': len(values),
            'suggested_threshold': bt['threshold'] if bt else None,
            'direction': bt['direction'] if bt else None,
            'tpr_at_threshold': bt['tpr'] if bt else None,
            'fpr_at_threshold': bt['fpr'] if bt else None,
            'rho_megapixels': rho,
        })

    metric_results.sort(key=lambda x: x['discriminative_power'], reverse=True)

    # --- 2. Matriz de confusão do composite score ATUAL (app.py) ---
    current_cm = confusion_matrix_report(current_composite_scores, labels, threshold=50)
    lo, hi = INCONCLUSIVE_BAND
    n_inconclusive = sum(1 for s in current_composite_scores if lo <= s <= hi)
    composite_auc = compute_auc(current_composite_scores, labels)
    composite_rho = float(spearmanr(current_composite_scores, megapixels).statistic) \
        if len(set(current_composite_scores)) > 1 else None

    # --- 3. Matriz de confusão por analisador individual (score bruto >=50) ---
    per_analyzer_cm = {}
    for analyzer in ANALYZER_ORDER:
        values, sub_labels = _subset(rows, f'{analyzer}.score')
        if not _both_classes(sub_labels):
            continue
        per_analyzer_cm[analyzer] = confusion_matrix_report(values, sub_labels, threshold=50)
        per_analyzer_cm[analyzer]['auc'] = compute_auc(values, sub_labels)
        per_analyzer_cm[analyzer]['n'] = len(values)

    # --- 4. Regressão logística aprendida a partir dos scores ---
    # Só usa analisadores que rodaram em TODAS as imagens.
    analyzer_order = [a for a in ANALYZER_ORDER
                      if a in availability and availability[a]['failed'] == 0]
    X = [[r.get(f'{a}.score') for a in analyzer_order] for r in rows]
    y = labels

    logistic_report = None
    if analyzer_order and len(set(y)) == 2 and len(y) >= 10:
        w, b, mean, std = train_logistic_regression(np.array(X), np.array(y))
        proba = logistic_predict_proba(np.array(X), w, b, mean, std)
        pred = (proba >= 0.5).astype(int)
        acc = float(np.mean(pred == np.array(y)))
        logistic_report = {
            'weights': dict(zip(analyzer_order, w.tolist(), strict=True)),
            'bias': float(b),
            'feature_mean': dict(zip(analyzer_order, mean.tolist(), strict=True)),
            'feature_std': dict(zip(analyzer_order, std.tolist(), strict=True)),
            'train_accuracy': acc,
            'n_samples': len(y),
        }

    # --- Escreve CSV ---
    info_cols = ['format', 'width', 'height', 'megapixels', 'file_size_kb']
    csv_path = os.path.join(out_dir, 'calibration_data.csv')
    with open(csv_path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(['path', 'label'] + [f'file.{c}' for c in info_cols]
                        + ['composite_score', 'clip_contaminated'] + metric_names)
        for r, comp in zip(rows, current_composite_scores, strict=True):
            writer.writerow([r['path'], r['label']] + [r['_info'][c] for c in info_cols]
                            + [comp, int(r['_clip_contaminated'])]
                            + ['' if r.get(m) is None else r.get(m) for m in metric_names])

    # --- Escreve JSON bruto ---
    json_path = os.path.join(out_dir, 'calibration_raw.json')
    with open(json_path, 'w', encoding='utf-8') as f:
        json.dump({
            'run': run_info,
            'composition': composition,
            'confounds': confounds,
            'availability': availability,
            'metric_ranking': metric_results,
            'current_composite_confusion': current_cm,
            'current_composite_auc': composite_auc,
            'current_composite_inconclusive': n_inconclusive,
            'per_analyzer_confusion': per_analyzer_cm,
            'logistic_regression': logistic_report,
            'n_real': int(sum(1 for lbl in labels if lbl == 0)),
            'n_ai': int(sum(1 for lbl in labels if lbl == 1)),
        }, f, indent=2, ensure_ascii=False)

    # --- Escreve Markdown legível ---
    md_path = os.path.join(out_dir, 'calibration_report.md')
    with open(md_path, 'w', encoding='utf-8') as f:
        f.write("# Relatório de Calibração — Spectra\n\n")
        f.write(f"Dataset: {sum(1 for lbl in labels if lbl == 0)} imagens reais, "
                f"{sum(1 for lbl in labels if lbl == 1)} imagens de IA. "
                f"Gerado em {run_info['date']}.\n\n")
        if run_info.get('normalize'):
            side, fmt = run_info['normalize']
            f.write(f"**Modo normalizado:** todas as imagens foram reduzidas para no máximo "
                    f"{side} px no lado maior e regravadas como {fmt.upper()} antes da análise "
                    f"(metadados lidos do arquivo original).\n\n")
        else:
            f.write("Modo original: cada imagem foi analisada no formato e na resolução em que "
                    "está. Compare com `--normalize auto` para ver o quanto o resultado depende "
                    "de formato e resolução.\n\n")

        # 0. Composição e vieses
        f.write("## 0. Composição do dataset e vieses\n\n")
        f.write("| Classe | N | Formatos | Megapixels (mín / mediana / máx) | Tamanho mais comum |\n")
        f.write("|---|---|---|---|---|\n")
        for name, c in composition.items():
            fmts = ', '.join(f"{k}: {v}" for k, v in sorted(c['formats'].items()))
            size, count = c['most_common_size']
            f.write(f"| {name} | {c['n']} | {fmts} | {c['megapixels_min']:.2f} / "
                    f"{c['megapixels_median']:.2f} / {c['megapixels_max']:.2f} | "
                    f"{size} ({count}×) |\n")
        f.write("\nCaracterísticas do arquivo que **não** dizem nada sobre a origem da imagem. "
                "Se alguma delas separa as classes, qualquer métrica correlacionada com ela "
                "vai parecer boa sem ser:\n\n")
        f.write("| Característica | AUC | Poder discriminativo |\n|---|---|---|\n")
        flagged = []
        for c in confounds:
            mark = ' ⚠️' if c['power'] >= CONFOUND_ALERT else ''
            if mark:
                flagged.append(c['feature'])
            f.write(f"| {c['feature']} | {c['auc']:.3f} | {c['power']:.3f}{mark} |\n")
        f.write("\n")
        if flagged:
            f.write(f"⚠️ **Viés no dataset:** {', '.join(flagged)} separa(m) as classes sozinho(s) "
                    f"(poder ≥ {CONFOUND_ALERT:.2f}). Os limiares sugeridos abaixo podem estar "
                    "aprendendo formato/resolução, não origem. Equilibre o dataset (mesmos "
                    "formatos e resoluções nas duas classes) ou rode com `--normalize auto`.\n\n")

        # Disponibilidade
        f.write("## 1. Analisadores que rodaram\n\n")
        f.write("| Analisador | OK | Falhou |\n|---|---|---|\n")
        for a, av in availability.items():
            f.write(f"| {a} | {av['ok']} | {av['failed']} |\n")
        f.write("\n")
        if availability.get('neural', {}).get('ok', 0) == 0 and 'neural' in availability:
            f.write("⚠️ **O detector neural não rodou** (peso de 60–72% no app). Este relatório "
                    "NÃO mede o desempenho que o app tem com os modelos instalados.\n\n")
        elif 'neural' not in availability:
            f.write("⚠️ Rodado com `--skip-neural`: o detector neural (peso de 60–72% no app) "
                    "ficou de fora, então o composite abaixo não é o de produção.\n\n")
        n_contaminated = sum(1 for r in rows if r['_clip_contaminated'])
        if run_info.get('clip_prototypes') == 'sem_registro':
            f.write("⚠️ Os protótipos CLIP não registram com quais imagens foram gerados. Se "
                    "vieram deste dataset, as métricas do CLIP estão infladas. Gere de novo com "
                    "`python build_clip_prototypes.py` para que o registro seja salvo.\n\n")
        elif n_contaminated:
            f.write(f"O CLIP foi excluído em {n_contaminated} imagem(ns) que foram usadas para "
                    "gerar os protótipos (seria avaliar nos dados de treino).\n\n")

        f.write("## 2. Desempenho do composite score ATUAL (app.py, corte em 50)\n\n")
        f.write(_cm_table(current_cm))
        f.write("\n")
        if composite_auc is not None:
            f.write(f"AUC do composite: {composite_auc:.3f}. ")
        f.write(f"Na faixa inconclusiva ({lo}–{hi}): {n_inconclusive} de {len(rows)} imagens.")
        if composite_rho is not None:
            f.write(f" Correlação (Spearman) do composite com megapixels: {composite_rho:+.2f}.")
        f.write("\n\n")
        if current_cm['accuracy'] < 0.75:
            f.write("⚠️ Acurácia abaixo de 75% — indica que os pesos/thresholds atuais "
                    "não estão bem calibrados para este dataset.\n\n")

        f.write("## 3. Desempenho de cada analisador isoladamente (score bruto, corte em 50)\n\n")
        f.write("| Analisador | N | AUC | Acurácia | Precisão | Recall | F1 |\n")
        f.write("|---|---|---|---|---|---|---|\n")
        for a, cm in per_analyzer_cm.items():
            f.write(f"| {a} | {cm['n']} | {cm['auc']:.3f} | {cm['accuracy']:.2%} | "
                    f"{cm['precision']:.2%} | {cm['recall']:.2%} | {cm['f1']:.2%} |\n")
        f.write("\nAUC próximo de 0.50 = o analisador não está discriminando nada no seu "
                "dataset (é ruído). AUC > 0.80 = sinal forte.\n\n")

        f.write("## 4. Ranking de métricas internas por poder discriminativo (AUC)\n\n")
        f.write("Estas são as métricas cruas por trás de cada score — use para recalibrar "
                "os thresholds hardcoded no código de cada analisador. A coluna ρ mostra a "
                "correlação da métrica com a resolução (megapixels); "
                f"|ρ| ≥ {RESOLUTION_RHO_ALERT:.2f} (⚠️) indica que ela pode estar medindo "
                "resolução em vez de origem.\n\n")
        f.write("| Métrica | N | AUC | Direção | Threshold sugerido | TPR | FPR | ρ megapixels |\n")
        f.write("|---|---|---|---|---|---|---|---|\n")
        for m in metric_results[:40]:
            direction_label = ("valor alto → IA" if m['direction'] == 'higher_is_ai'
                               else "valor baixo → IA")
            rho = m['rho_megapixels']
            rho_txt = '—' if rho is None else f"{rho:+.2f}" + (
                ' ⚠️' if abs(rho) >= RESOLUTION_RHO_ALERT else '')
            f.write(f"| `{m['metric']}` | {m['n']} | {m['auc']:.3f} | {direction_label} | "
                    f"{m['suggested_threshold']:.4f} | {m['tpr_at_threshold']:.2%} | "
                    f"{m['fpr_at_threshold']:.2%} | {rho_txt} |\n")
        f.write("\n")

        if logistic_report:
            f.write("## 5. Alternativa: pesos aprendidos por regressão logística\n\n")
            f.write(f"Treinada nos scores de {len(analyzer_order)} analisadores que rodaram em "
                    f"todas as imagens ({logistic_report['n_samples']} amostras). Acurácia de "
                    f"treino: {logistic_report['train_accuracy']:.2%} (referência, não validação "
                    f"cruzada — dataset pequeno tende a superestimar; use com cautela e "
                    f"idealmente valide em imagens novas).\n\n")
            f.write("| Analisador | Peso aprendido |\n|---|---|\n")
            for a, w in logistic_report['weights'].items():
                sign = "puxa para IA" if w > 0 else "puxa para real"
                f.write(f"| {a} | {w:+.4f} ({sign}) |\n")
            f.write(f"\nBias: {logistic_report['bias']:+.4f}\n\n")
            f.write("Compare esses pesos com os `base_weights` hardcoded em "
                    "`calculate_composite_score` (app.py) — se a ordem de importância for "
                    "muito diferente, é sinal de que a ponderação manual atual não reflete "
                    "o que realmente separa real de IA no seu dataset.\n\n")

        f.write("## Como usar este relatório\n\n")
        f.write("1. Comece pela seção 0: se formato ou resolução separam as classes, conserte o "
                "dataset antes de confiar em qualquer número abaixo.\n"
                "2. Na seção 3, um analisador com AUC ~0.5 está adicionando ruído ao composite "
                "score, não sinal — considere reduzir seu peso ou revisar sua lógica.\n"
                "3. Na seção 4, só troque um threshold hardcoded pelo sugerido se a métrica "
                "tiver AUC alto **e** ρ baixo com a resolução.\n"
                "4. Repita a calibração após as mudanças, idealmente com imagens novas "
                "(não as mesmas usadas para calibrar), para confirmar que a acurácia "
                "realmente melhorou e não foi só overfitting no dataset de calibração.\n")

    return md_path, csv_path, json_path


def _cm_table(cm):
    return (
        f"| | Previsto: Real | Previsto: IA |\n"
        f"|---|---|---|\n"
        f"| **Real de verdade** | {cm['tn']} (TN) | {cm['fp']} (FP) |\n"
        f"| **IA de verdade** | {cm['fn']} (FN) | {cm['tp']} (TP) |\n\n"
        f"Acurácia: {cm['accuracy']:.2%} | Precisão: {cm['precision']:.2%} | "
        f"Recall: {cm['recall']:.2%} | F1: {cm['f1']:.2%}\n"
    )


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------

def _parse_normalize(value):
    if value is None:
        return None
    if value == 'auto':
        return 'auto'
    try:
        side = int(value)
    except ValueError:
        raise argparse.ArgumentTypeError("use um número de pixels ou 'auto'") from None
    if side < 64:
        raise argparse.ArgumentTypeError('mínimo de 64 px')
    return side


def main():
    parser = argparse.ArgumentParser(description="Calibração empírica do Spectra")
    parser.add_argument('--real-dir', required=True, help='Pasta com imagens reais rotuladas')
    parser.add_argument('--ai-dir', required=True, help='Pasta com imagens de IA rotuladas')
    parser.add_argument('--project-root', default=os.path.dirname(os.path.abspath(__file__)),
                        help='Diretório do projeto (contém app.py e analyzers/). '
                             'Padrão: a pasta deste script.')
    parser.add_argument('--output-dir', default='.', help='Onde salvar os relatórios')
    parser.add_argument('--skip-neural', action='store_true',
                        help='Não roda o detector neural (mais rápido, mas o composite deixa '
                             'de ser o de produção).')
    parser.add_argument('--normalize', type=_parse_normalize, default=None, metavar='PX|auto',
                        help="Reduz todas as imagens para no máximo PX no lado maior e regrava "
                             "no mesmo formato antes de analisar. 'auto' usa o menor lado maior "
                             "do dataset. Remove o viés de formato/resolução entre as classes.")
    parser.add_argument('--normalize-format', choices=('jpeg', 'png'), default='jpeg',
                        help='Formato das cópias normalizadas (padrão: jpeg, qualidade 90).')
    args = parser.parse_args()

    sys.path.insert(0, args.project_root)
    try:
        from analyzers.metadata_analyzer import analyze_metadata
        from analyzers.wavelet_analyzer import analyze_wavelet
        from analyzers.clip_analyzer import analyze_clip, PROTOTYPES_PATH
        from analyzers.spectral_analyzer import analyze_spectral
        from analyzers.noise_analyzer import analyze_noise
        from analyzers.statistical_analyzer import analyze_statistical
        from analyzers.artifact_analyzer import analyze_artifacts
        from app import calculate_composite_score, get_verdict
    except ImportError as e:
        print(f"ERRO: não consegui importar o projeto em '{args.project_root}'.\n"
              f"Confirme que a pasta contém app.py e o pacote analyzers/.\nDetalhe: {e}")
        sys.exit(1)

    # A mesma lista do app, incluindo o neural: antes ele ficava de fora e o
    # relatório media um composite diferente do de produção.
    analyze_funcs = {'metadata': analyze_metadata}
    if not args.skip_neural:
        from analyzers.neural_analyzer import analyze_neural
        analyze_funcs['neural'] = analyze_neural
    analyze_funcs.update({
        'clip': analyze_clip,
        'wavelet': analyze_wavelet,
        'noise': analyze_noise,
        'spectral': analyze_spectral,
        'statistical': analyze_statistical,
        'artifacts': analyze_artifacts,
    })

    real_paths = list_images(args.real_dir)
    ai_paths = list_images(args.ai_dir)
    print(f"Encontradas {len(real_paths)} imagens reais e {len(ai_paths)} imagens de IA.")
    if len(real_paths) < 5 or len(ai_paths) < 5:
        print("AVISO: dataset muito pequeno (<5 por classe). O resultado será instável — "
              "trate como indicativo, não conclusivo.")

    normalize = None
    if args.normalize is not None:
        side = args.normalize
        if side == 'auto':
            side = min(image_info(p)['max_side'] for p in real_paths + ai_paths)
        normalize = (int(side), args.normalize_format)
        print(f"Normalizando: lado maior <= {normalize[0]} px, formato {normalize[1].upper()}.")

    has_prototypes, clip_hashes = load_clip_training_hashes(PROTOTYPES_PATH)
    if has_prototypes and clip_hashes is None:
        clip_status = 'sem_registro'
        print("AVISO: os protótipos CLIP não registram as imagens de treino; se vieram deste "
              "dataset, as métricas do CLIP estão infladas.")
    else:
        clip_status = 'com_registro' if has_prototypes else 'ausente'

    start = time.time()
    rows = run_analyzers_on_dataset(real_paths, ai_paths, analyze_funcs,
                                    normalize=normalize, clip_train_hashes=clip_hashes)
    print(f"Análise concluída em {time.time() - start:.1f}s")

    composite_scores = []
    for r in rows:
        try:
            composite_scores.append(calculate_composite_score(r['_analyses']))
        except Exception:
            traceback.print_exc()
            composite_scores.append(50)

    run_info = {
        'date': time.strftime('%Y-%m-%d %H:%M'),
        'normalize': list(normalize) if normalize else None,
        'skip_neural': args.skip_neural,
        'clip_prototypes': clip_status,
    }

    os.makedirs(args.output_dir, exist_ok=True)
    md_path, csv_path, json_path = build_report(rows, composite_scores, get_verdict,
                                                args.output_dir, run_info)

    print("\n=== Relatório gerado ===")
    print(f"  {md_path}")
    print(f"  {csv_path}")
    print(f"  {json_path}")


if __name__ == '__main__':
    main()
