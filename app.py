import os
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from flask import Flask, request, jsonify, send_from_directory
from PIL import Image

from analyzers.metadata_analyzer import analyze_metadata
from analyzers.wavelet_analyzer import analyze_wavelet
from analyzers.clip_analyzer import analyze_clip
from analyzers.neural_analyzer import analyze_neural
from analyzers.spectral_analyzer import analyze_spectral
from analyzers.noise_analyzer import analyze_noise
from analyzers.statistical_analyzer import analyze_statistical
from analyzers.artifact_analyzer import analyze_artifacts

app = Flask(__name__, static_folder='static', static_url_path='')
app.config['MAX_CONTENT_LENGTH'] = 32 * 1024 * 1024  # 32MB max

ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'webp', 'bmp', 'tiff'}
UPLOAD_FOLDER = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'uploads')
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# Limite de pixels: o tamanho do arquivo não protege a memória. Um PNG de 140 KB
# com 12000x12000 px consumia ~10 GB de RAM ao passar pelos analisadores.
# 50 MP cobre câmeras de até 8000x6000. Ajustável via SPECTRA_MAX_MEGAPIXELS.
MAX_PIXELS = int(float(os.environ.get('SPECTRA_MAX_MEGAPIXELS', '50')) * 1_000_000)
MIN_SIDE = 64              # abaixo disso não há informação forense suficiente
MIN_LUMINANCE_STD = 1.0    # imagem praticamente de cor única (sem conteúdo analisável)

# Analisadores que entram no score composto (spectral/artifacts são informativos).
# Com menos de MIN_SCORED_ANALYZERS válidos o veredito vira "análise insuficiente".
SCORED_ANALYZERS = ('neural', 'clip', 'noise', 'statistical', 'wavelet')
MIN_SCORED_ANALYZERS = 3

# Score mínimo quando os metadados trazem uma assinatura explícita de IA.
AI_SIGNATURE_FLOOR = 85


class InvalidImageError(ValueError):
    """Upload rejeitado. A mensagem é segura para mostrar ao usuário."""


def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS


def validate_image(path):
    """
    Valida o arquivo ANTES de rodar os analisadores e devolve (formato, (w, h), modo).

    - Recusa arquivos que não são imagem ou estão truncados/corrompidos
      (img.load() decodifica tudo; antes um JPEG truncado passava e 7 de 8
      analisadores falhavam, mas a resposta ainda trazia um veredito).
    - Recusa imagens acima de MAX_PIXELS (lido do cabeçalho, sem decodificar).
    - Recusa imagens minúsculas ou de cor única, que antes recebiam score de IA
      (uma imagem lisa saía com 81, "Suspeito — Tendência IA").
    """
    try:
        with Image.open(path) as img:
            image_format = img.format or 'Unknown'
            width, height = img.size
            mode = img.mode

            if width * height > MAX_PIXELS:
                raise InvalidImageError(
                    f'Imagem muito grande: {width}x{height} px '
                    f'(limite de {MAX_PIXELS // 1_000_000} megapixels).'
                )
            if min(width, height) < MIN_SIDE:
                raise InvalidImageError(
                    f'Imagem muito pequena: {width}x{height} px '
                    f'(mínimo de {MIN_SIDE} px em cada lado).'
                )

            img.load()
            thumb = img.convert('L')
            thumb.thumbnail((256, 256))
            luminance_std = float(np.std(np.asarray(thumb, dtype=np.float32)))
    except InvalidImageError:
        raise
    except Exception as e:
        raise InvalidImageError('O arquivo não é uma imagem válida ou está corrompido/incompleto.') from e

    if luminance_std < MIN_LUMINANCE_STD:
        raise InvalidImageError(
            'A imagem é praticamente de uma cor só e não tem conteúdo suficiente para análise forense.'
        )

    return image_format, (width, height), mode


def _sanitize_error(text, path):
    """Remove caminhos do servidor de mensagens de erro que vão para o cliente."""
    text = str(text)
    for secret in (path, UPLOAD_FOLDER, os.path.dirname(os.path.abspath(__file__))):
        if secret:
            text = text.replace(secret, '<arquivo>')
            text = text.replace(secret.replace('\\', '\\\\'), '<arquivo>')
    return text


def _sanitize_analysis_errors(analyses, path):
    for data in analyses.values():
        if not data.get('failed'):
            continue
        details = data.get('details') or {}
        if 'error' in details:
            details['error'] = _sanitize_error(details['error'], path)
        if data.get('findings'):
            data['findings'] = [_sanitize_error(f, path) for f in data['findings']]


DEEP_ANALYZERS = ('neural', 'clip')


def _run_analyzer(func, path):
    try:
        return func(path)
    except Exception as e:
        # 'failed': True marca explicitamente que este NÃO é um resultado válido.
        # calculate_composite_score e calculate_concordance excluem esses
        # analisadores do cálculo em vez de tratar o score 50 como neutro real.
        traceback.print_exc()
        return {
            'score': 50,
            'failed': True,
            'details': {'metrics': {}, 'error': str(e)},
            'findings': [f'Erro na análise: {str(e)}']
        }


def warmup_models():
    """
    Carrega os modelos neurais e o CLIP antes da primeira requisição. Sem isso o
    download/carregamento (centenas de MB) acontecia dentro do primeiro upload.
    Sem as dependências instaladas não faz nada. Os locks dos analisadores fazem
    uma requisição que chegue durante o aquecimento esperar em vez de falhar.
    """
    from analyzers.neural_analyzer import warmup_neural
    from analyzers.clip_analyzer import warmup_clip
    for name, fn in (('neural', warmup_neural), ('clip', warmup_clip)):
        try:
            started = time.time()
            if fn():
                print(f"[Spectra] Modelo {name} pronto em {time.time() - started:.1f}s")
        except Exception:
            traceback.print_exc()


def model_status():
    """Estado dos modelos de deep learning, sem forçar o carregamento."""
    from analyzers.neural_analyzer import get_neural_status
    from analyzers.clip_analyzer import get_clip_status
    return {'neural': get_neural_status(), 'clip': get_clip_status()}


def calculate_composite_score(analyses):
    """
    Calculate dynamically weighted composite score from all forensic analyses.
    Adapts weights based on metadata signal presence to prevent biasing images without EXIF.

    O analisador Neural (Hugging Face pré-treinado) é o mais confiável e tem
    peso dominante. Os demais analisadores funcionam como evidências forenses
    complementares para refinar o score em casos limítrofes.
    """
    base_weights = {
        'metadata':    0.15,   # dinâmico — aumentado se há sinal EXIF forte
        'noise':       0.20,   # ruído de sensor Poisson-Gaussiano
        'spectral':    0.0,    # FFT — informativo: regras não separavam as classes (AUC 0.40)
        'statistical': 0.12,   # entropia e Lei de Benford
        'wavelet':     0.10,   # DWT multi-escala
        'artifacts':   0.0,    # bordas/bokeh — informativo: regras não separavam as classes (AUC 0.40)
        'clip':        0.20,   # espaço latente multimodal
        'neural':      0.60,   # detector pré-treinado HF — peso dominante
    }

    # --- Ajuste dinâmico do metadata ---
    meta = analyses.get('metadata', {})
    has_meta_signal = meta.get('has_signal', False)
    meta_score = meta.get('score', 50)

    if has_meta_signal and meta_score >= 90:
        base_weights['metadata'] = 0.40  # tag de IA forte → aumenta muito
    elif has_meta_signal and meta_score <= 15:
        base_weights['metadata'] = 0.30  # EXIF autentico de câmera → sinal forte
    elif not has_meta_signal:
        base_weights['metadata'] = 0.0   # sem EXIF → exclui do cálculo

    # --- Boost dinâmico do neural quando certeza é Alta ---
    neural = analyses.get('neural', {})
    if neural and not neural.get('failed'):
        n_metrics = neural.get('details', {}).get('metrics', {})
        certainty = n_metrics.get('certeza_classificacao', 'Baixa')
        if certainty == 'Alta':
            base_weights['neural'] = 0.72   # boost: certeza alta → ainda mais dominante
        elif certainty == 'Média':
            base_weights['neural'] = 0.60   # mantém peso normal

    total_score = 0.0
    total_weight = 0.0

    for key, weight in base_weights.items():
        if weight <= 0:
            continue
        # Analisadores que falharam são EXCLUÍDOS do composite.
        if key in analyses and 'score' in analyses[key] and not analyses[key].get('failed'):
            total_score += weight * analyses[key]['score']
            total_weight += weight

    composite = total_score / total_weight if total_weight > 0 else 50.0  # 50 = inconclusivo

    # Piso para assinatura explícita de IA nos metadados (gerador nomeado,
    # parâmetros de geração, IPTC trainedAlgorithmicMedia). Metadados podem ser
    # removidos, mas quase ninguém forja uma assinatura de IA numa foto real;
    # sem o piso, um neural com 10% e certeza alta derrubava o resultado para ~45.
    if meta.get('explicit_ai_signature') and not meta.get('failed'):
        composite = max(composite, AI_SIGNATURE_FLOOR)

    return int(round(min(max(composite, 0), 100)))


def calculate_concordance(analyses):
    """
    Calculate inter-analyzer concordance and agreement ratio.
    Returns confidence level ('high', 'medium', 'low') and agreement ratio.
    """
    scores = []
    # spectral e artifacts ficam de fora: são informativos (peso 0) e quase
    # sempre ficam em 50, o que distorceria a concordância para "inconclusivo".
    for key in ['noise', 'statistical', 'wavelet', 'clip', 'neural']:
        if key in analyses and 'score' in analyses[key] and not analyses[key].get('failed'):
            scores.append(analyses[key]['score'])

    meta = analyses.get('metadata', {})
    if meta.get('has_signal', False) and 'score' in meta and not meta.get('failed'):
        scores.append(meta['score'])

    if len(scores) < 3:
        return 'low', 0.0

    classifications = []
    for s in scores:
        if s <= 38:
            classifications.append('real')
        elif s >= 62:
            classifications.append('ai')
        else:
            classifications.append('inconclusive')

    from collections import Counter
    counts = Counter(classifications)
    most_common, most_count = counts.most_common(1)[0]

    agreement_ratio = most_count / len(scores)
    score_std = float(np.std(scores)) if len(scores) > 1 else 30.0

    if agreement_ratio >= 0.75 and score_std < 18:
        return 'high', agreement_ratio
    elif agreement_ratio >= 0.55 or score_std < 24:
        return 'medium', agreement_ratio
    else:
        return 'low', agreement_ratio


def get_verdict(score):
    """Get human-readable verdict and category level based on calibrated score."""
    if score <= 25:
        return 'Provavelmente Autêntica (Foto Real)', 'real'
    elif score <= 40:
        return 'Tendência Autêntica (Baixo Risco IA)', 'inconclusive-real'
    elif score <= 59:
        return 'Inconclusivo (Sinais Mistos)', 'inconclusive'
    elif score <= 74:
        return 'Suspeito — Tendência IA', 'suspect'
    else:
        return 'Provavelmente Gerada por IA', 'ai'


def generate_summary(score, verdict, confidence, analyses):
    """Generate an informative technical summary of the forensic findings."""
    summary_parts = []

    if score <= 25:
        summary_parts.append(
            "A análise forense multi-espectral indica alta probabilidade de a imagem ser uma captura autêntica de câmera física."
        )
    elif score <= 40:
        summary_parts.append(
            "Os indicadores forenses apontam predominância de características naturais de captura óptica, com baixo indício de síntese por IA."
        )
    elif score <= 59:
        summary_parts.append(
            "Os padrões forenses apresentam sinais mistos ou insuficientes para uma classificação categórica entre foto real e geração por IA."
        )
    elif score <= 74:
        summary_parts.append(
            "Foram detectadas anomalias estatísticas e padrões de síntese característicos de modelos de difusão de inteligência artificial."
        )
    else:
        summary_parts.append(
            "Múltiplos analisadores identificaram fortes assinaturas forenses de síntese algorítmica por IA (Difusão/VAE/Redes Neurais)."
        )

    key_findings = []

    def usable(key):
        """Só gera achados de analisadores que rodaram com sucesso.
        Um analisador que falhou devolve métricas vazias, e os valores padrão
        dos .get() abaixo produziriam achados falsos."""
        data = analyses.get(key)
        return bool(data) and not data.get('failed') and bool(
            key == 'metadata' or data.get('details', {}).get('metrics')
        )

    # Ordem de prioridade: metadados com sinal, detectores de deep learning e,
    # por fim, as regras forenses que mais pesaram no score.
    if usable('metadata'):
        meta = analyses['metadata']
        if meta.get('has_signal') and meta.get('findings'):
            for f in meta['findings'][:2]:
                key_findings.append(f)

    if usable('neural'):
        neural_data = analyses['neural']
        n_metrics = neural_data.get('details', {}).get('metrics', {})
        ai_prob = n_metrics.get('probabilidade_ai', 0.5)
        real_prob = n_metrics.get('probabilidade_real', 0.5)
        model_name = n_metrics.get('modelo_pretreinado') or (
            'ensemble de 2 modelos' if 'motor_1_modelo' in n_metrics else 'Hugging Face')
        if ai_prob >= 0.70:
            key_findings.append(f"Detector Neural ({model_name}) identificou padrões de geração sintética com probabilidade de {ai_prob:.1%}")
        elif real_prob >= 0.70:
            key_findings.append(f"Detector Neural ({model_name}) classificou como foto autêntica com probabilidade de {real_prob:.1%}")

    if usable('clip'):
        clip_data = analyses['clip']
        clip_metrics = clip_data.get('details', {}).get('metrics', {})
        diff = clip_metrics.get('similarity_diff', 0.0)
        mode = clip_data.get('details', {}).get('mode', 'unknown')
        mode_label = "(protótipos do dataset)" if mode == 'prototype' else "(texto — instale protótipos)"
        if diff > 0.04:
            key_findings.append(f"Embedding CLIP posicionado na região de imagens sintéticas no espaço latente {mode_label}")
        elif diff < -0.04:
            key_findings.append(f"Embedding CLIP posicionado na região de fotografias reais no espaço latente {mode_label}")

    # Regras forenses: os próprios analisadores registram quais regras dispararam
    # (analyzers/_signals.py), então o texto sempre corresponde ao que mexeu no
    # score — antes app.py repetia limiares diferentes dos usados no cálculo.
    forensic = []
    for key in ('noise', 'statistical', 'wavelet'):
        if usable(key):
            for s in analyses[key].get('details', {}).get('signals', []):
                forensic.append((abs(s['delta']), s['text']))
    forensic.sort(key=lambda item: -item[0])
    key_findings.extend(text for _, text in forensic[:3])

    for key in ('spectral', 'artifacts'):
        if usable(key):
            for s in analyses[key].get('details', {}).get('signals', []):
                key_findings.append(f"{s['text']} (analisador informativo)")

    if confidence == 'high':
        summary_parts.append("Os analisadores forenses estão em forte concordância técnica.")
    elif confidence == 'low':
        summary_parts.append("Houve dispersão entre os analisadores — avalie os detalhes métricos individuais.")

    return {
        'text': ' '.join(summary_parts),
        'key_findings': key_findings[:5]
    }


@app.errorhandler(413)
def too_large(_e):
    # O Flask responde 413 em HTML; a interface espera JSON com 'error'.
    limit_mb = app.config['MAX_CONTENT_LENGTH'] // (1024 * 1024)
    return jsonify({'success': False, 'error': f'O arquivo excede o limite de {limit_mb} MB.'}), 413


@app.route('/')
def index():
    return send_from_directory('static', 'index.html')


@app.route('/api/health', methods=['GET'])
def health():
    models = model_status()
    # 'degraded' quando a dependência de deep learning não está instalada ou um
    # modelo já tentou carregar e falhou: o veredito vira só heurística forense.
    degraded = any(not m['available'] or m['error'] for m in models.values())
    return jsonify({
        'status': 'degraded' if degraded else 'ok',
        'version': '2.2.0-transfer-learning',
        'analyzers': ['metadata', 'wavelet', 'spectral', 'noise', 'statistical', 'artifacts', 'clip', 'neural'],
        'models': models,
        'max_megapixels': MAX_PIXELS // 1_000_000,
    })


@app.route('/analyze', methods=['POST'])
def analyze():
    """Main analysis endpoint. Accepts image upload and runs all analyzers."""
    start_time = time.time()

    if 'image' not in request.files:
        return jsonify({'success': False, 'error': 'Nenhuma imagem enviada'}), 400

    file = request.files['image']
    if file.filename == '':
        return jsonify({'success': False, 'error': 'Nenhum arquivo selecionado'}), 400

    if not allowed_file(file.filename):
        return jsonify({
            'success': False,
            'error': f'Formato não suportado. Use: {", ".join(sorted(ALLOWED_EXTENSIONS))}'
        }), 400

    original_path = None
    try:
        ext = os.path.splitext(file.filename)[1].lower() if '.' in file.filename else '.png'
        temp_name = f"upload_{int(time.time() * 1000)}_{os.urandom(4).hex()}{ext}"
        original_path = os.path.join(UPLOAD_FOLDER, temp_name)

        file.save(original_path)
        file_size = os.path.getsize(original_path)

        try:
            image_format, image_size, image_mode = validate_image(original_path)
        except InvalidImageError as e:
            return jsonify({'success': False, 'error': str(e)}), 400

        analyses = {}
        analyzer_configs = [
            ('metadata', analyze_metadata, original_path),
            ('neural', analyze_neural, original_path),
            ('clip', analyze_clip, original_path),
            ('wavelet', analyze_wavelet, original_path),
            ('spectral', analyze_spectral, original_path),
            ('noise', analyze_noise, original_path),
            ('statistical', analyze_statistical, original_path),
            ('artifacts', analyze_artifacts, original_path),
        ]

        # Duas filas em paralelo: os modelos de deep learning (torch libera o GIL
        # durante a inferência) e os analisadores forenses. Cada fila continua
        # sequencial, então o pico de memória dos forenses não se soma.
        deep = [c for c in analyzer_configs if c[0] in DEEP_ANALYZERS]
        forensic = [c for c in analyzer_configs if c[0] not in DEEP_ANALYZERS]
        with ThreadPoolExecutor(max_workers=1) as pool:
            deep_future = pool.submit(lambda: [(k, _run_analyzer(f, p)) for k, f, p in deep])
            for key, func, path in forensic:
                analyses[key] = _run_analyzer(func, path)
            analyses.update(dict(deep_future.result()))

        _sanitize_analysis_errors(analyses, original_path)

        # Inclui também os analisadores que capturaram o próprio erro e
        # devolveram 'failed': True (ex.: modelo neural não carregado).
        failed_analyzers = [k for k, _, _ in analyzer_configs if analyses.get(k, {}).get('failed')]
        scored_ok = [k for k in SCORED_ANALYZERS
                     if k in analyses and not analyses[k].get('failed')]
        neural_ok = 'neural' in scored_ok

        score = calculate_composite_score(analyses)
        verdict, verdict_level = get_verdict(score)

        confidence, agreement = calculate_concordance(analyses)

        warnings = []
        explicit_ai = bool(analyses.get('metadata', {}).get('explicit_ai_signature'))
        # Com assinatura explícita de IA o veredito se sustenta pelos metadados.
        insufficient = len(scored_ok) < MIN_SCORED_ANALYZERS and not explicit_ai
        if insufficient:
            # Poucos analisadores válidos: um número aqui seria quase aleatório.
            score = 50
            verdict, verdict_level = 'Inconclusivo (Análise Insuficiente)', 'inconclusive'
            confidence = 'low'
            warnings.append(
                f'Só {len(scored_ok)} analisador(es) do score funcionaram '
                f'(mínimo {MIN_SCORED_ANALYZERS}); não foi possível emitir um veredito.'
            )
        elif not neural_ok:
            # O detector neural tem 60-72% do peso. Sem ele o resultado vem só de
            # heurísticas forenses, que no dataset de calibração ficaram perto do acaso.
            confidence = 'low'
            warnings.append(
                'Detector neural indisponível: o resultado se baseia apenas em heurísticas '
                'forenses, de baixa confiabilidade. Verifique /api/health e instale as '
                'dependências (pip install -r requirements.txt).'
            )

        summary = generate_summary(score, verdict, confidence, analyses)

        if failed_analyzers:
            summary['text'] += (
                f" Atenção: {len(failed_analyzers)} analisador(es) falharam durante o "
                f"processamento ({', '.join(failed_analyzers)}) e foram excluídos do "
                f"cálculo — o resultado reflete apenas os analisadores bem-sucedidos."
            )

        elapsed = round(time.time() - start_time, 2)

        return jsonify({
            'success': True,
            'score': score,
            'verdict': verdict,
            'verdict_level': verdict_level,
            'confidence': confidence,
            'agreement': round(agreement, 2),
            'summary': summary,
            'analyses': analyses,
            'failed_analyzers': failed_analyzers,
            'warnings': warnings,
            'image_info': {
                'filename': file.filename,
                'format': image_format,
                'mode': image_mode,
                'size': list(image_size),
                'file_size': file_size
            },
            'processing_time': elapsed
        })

    except Exception:
        # Detalhes só no log do servidor: str(e) podia expor caminhos internos.
        traceback.print_exc()
        return jsonify({'success': False, 'error': 'Erro interno ao processar a imagem.'}), 500

    finally:
        if original_path and os.path.exists(original_path):
            try:
                os.remove(original_path)
            except Exception:
                pass


def _run_config():
    """
    Configuração do servidor via variáveis de ambiente.

    Por padrão o servidor escuta só em 127.0.0.1 e sem debug: o debugger do
    Werkzeug permite executar código arbitrário, então nunca deve ficar exposto
    na rede. Para desenvolvimento local:
        set SPECTRA_DEBUG=1            (Windows)   /  export SPECTRA_DEBUG=1
    Para acessar de outro dispositivo da rede (sem debug):
        set SPECTRA_HOST=0.0.0.0
    """
    debug = os.environ.get('SPECTRA_DEBUG', '0').strip().lower() in ('1', 'true', 'yes')
    host = os.environ.get('SPECTRA_HOST', '127.0.0.1').strip()
    port = int(os.environ.get('SPECTRA_PORT', '5000'))
    if debug and host not in ('127.0.0.1', 'localhost', '::1'):
        print(f"[Spectra] AVISO: debug desativado porque o host '{host}' expõe o servidor na rede.")
        debug = False
    return {'debug': debug, 'host': host, 'port': port}


if __name__ == '__main__':
    app.run(**_run_config())
