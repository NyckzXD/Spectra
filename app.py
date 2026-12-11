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

# Pesos do score composto. Medidos em 700 imagens de validação (fotos reais vs
# Midjourney/DALL-E/SD, julienlucas/midjourney-dalle-sd-dataset), separadas das
# 300 usadas para escolher os modelos:
#   - as heurísticas forenses (noise, statistical, wavelet, spectral, artifacts)
#     tiveram AUC entre 0.41 e 0.58 — igual ou pior que o acaso — e na média
#     com o neural só pioravam o resultado. Ficam como INFORMATIVAS (peso 0):
#     aparecem nos cards, mas não mudam o score.
#   - o CLIP (AUC 0.82) não acrescentou nada ao neural: com peso 0.1–0.5 a AUC
#     ficou entre 0.975 e 0.977 e só aumentaram os inconclusivos. Informativo.
#   - o detector neural carrega o score. Desde dez/2026 usa GPTTrace v7 + Smaug,
#     treinados em geradores de 2025–26, com os limiares dos próprios autores
#     (resultados medidos no README e em analyzers/neural_analyzer.py).
WEIGHTS = {
    'neural': 1.0,
    'clip': 0.0,
}
INFORMATIONAL_ANALYZERS = ('clip', 'noise', 'statistical', 'wavelet', 'spectral', 'artifacts')

# Peso dos metadados quando trazem sinal (EXIF de câmera ou termo de IA). Não foi
# medido: os conjuntos de avaliação não têm EXIF. EXIF pode ser copiado ou
# removido, por isso o peso é menor que o do neural.
METADATA_SIGNAL_WEIGHT = 0.3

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


def _ok(analyses, key):
    data = analyses.get(key)
    return bool(data) and 'score' in data and not data.get('failed')


def calculate_composite_score(analyses):
    """
    Score 0–100 (0 = foto real, 100 = IA).

    Média ponderada de WEIGHTS sobre os analisadores que rodaram, mais os
    metadados quando trazem sinal. Analisadores que falharam ficam de fora.
    Sem nenhum analisador com peso, devolve 50 (inconclusivo).
    """
    weights = dict(WEIGHTS)

    meta = analyses.get('metadata', {})
    if meta.get('has_signal') and not meta.get('failed'):
        weights['metadata'] = METADATA_SIGNAL_WEIGHT

    total_score = 0.0
    total_weight = 0.0
    for key, weight in weights.items():
        if weight > 0 and _ok(analyses, key):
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
    Confiança ('high' | 'medium' | 'low') e fração de motores neurais que
    concordam com o lado da média.

    Antes contava a concordância entre analisadores forenses que não separavam
    as classes, o que dava "confiança alta" a resultados aleatórios. Agora vem
    do detector neural: distância da média até 50% e acordo entre os motores.
    """
    meta = analyses.get('metadata', {})
    if meta.get('explicit_ai_signature') and not meta.get('failed'):
        return 'high', 1.0

    if not _ok(analyses, 'neural'):
        return 'low', 0.0

    neural = analyses['neural']
    certainty = neural.get('details', {}).get('metrics', {}).get('certeza_classificacao', 'Baixa')
    engines = list((neural.get('details', {}).get('engines') or {}).values())
    mean_side = neural['score'] >= 50
    agreement = (sum(1 for e in engines if (e.get('score', 50) >= 50) == mean_side) / len(engines)
                 if engines else 1.0)

    level = {'Alta': 'high', 'Média': 'medium'}.get(certainty, 'low')

    # Metadados de câmera contra um neural que aponta IA (ou o contrário) é
    # conflito de evidências: rebaixa um nível.
    if meta.get('has_signal') and not meta.get('failed'):
        meta_side = meta.get('score', 50) >= 50
        if meta_side != mean_side and level != 'low':
            level = 'medium' if level == 'high' else 'low'

    return level, agreement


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
        summary_parts.append("Os detectores indicam que a imagem provavelmente é uma foto real.")
    elif score <= 40:
        summary_parts.append("Os detectores tendem a considerar a imagem uma foto real, sem certeza.")
    elif score <= 59:
        summary_parts.append("Os detectores não chegaram a uma conclusão sobre a origem da imagem.")
    elif score <= 74:
        summary_parts.append("Os detectores encontraram indícios de que a imagem foi gerada por IA.")
    else:
        summary_parts.append("Os detectores encontraram indícios fortes de que a imagem foi gerada por IA.")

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
        details = analyses['neural'].get('details', {})
        engines = list((details.get('engines') or {}).values())
        n_ai = sum(1 for e in engines if e.get('score', 50) >= 50)
        key_findings.append(
            f"Detector neural: score {analyses['neural']['score']}/100 "
            f"({n_ai} de {len(engines)} modelos apontam IA)"
        )

    if usable('clip') and WEIGHTS.get('clip', 0) > 0:
        clip_data = analyses['clip']
        clip_metrics = clip_data.get('details', {}).get('metrics', {})
        diff = clip_metrics.get('similarity_diff', 0.0)
        mode = clip_data.get('details', {}).get('mode', 'unknown')
        mode_label = "(protótipos do dataset)" if mode == 'prototype' else "(texto — instale protótipos)"
        if diff > 0.04:
            key_findings.append(f"Embedding CLIP posicionado na região de imagens sintéticas no espaço latente {mode_label}")
        elif diff < -0.04:
            key_findings.append(f"Embedding CLIP posicionado na região de fotografias reais no espaço latente {mode_label}")

    # As regras forenses (noise, statistical, wavelet, spectral, artifacts) não
    # entram nos achados principais: são informativas e, medidas, não separaram
    # foto real de IA. Os achados delas continuam nos cards de cada analisador.

    if confidence == 'high':
        summary_parts.append("Os modelos concordam entre si e estão longe do limite de decisão.")
    elif confidence == 'low':
        summary_parts.append("Os modelos discordam ou ficaram perto do limite — trate o resultado com cautela.")

    summary_parts.append(
        "É um indício estatístico, não uma prova: detectores erram, principalmente com "
        "geradores recentes e imagens editadas ou recomprimidas."
    )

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
        for key in INFORMATIONAL_ANALYZERS:
            if _ok(analyses, key):
                analyses[key]['informational'] = True

        score = calculate_composite_score(analyses)
        verdict, verdict_level = get_verdict(score)

        confidence, agreement = calculate_concordance(analyses)

        warnings = []
        explicit_ai = bool(analyses.get('metadata', {}).get('explicit_ai_signature'))
        if not _ok(analyses, 'neural') and not explicit_ai:
            # Sem o neural sobram metadados (quase sempre ausentes) e heurísticas
            # que, medidas, não separam foto real de IA. Um número aqui seria chute.
            score = 50
            verdict, verdict_level = 'Inconclusivo (Detector Neural Indisponível)', 'inconclusive'
            confidence = 'low'
            warnings.append(
                'Detector neural indisponível: sem ele não é possível emitir um veredito. '
                'Verifique /api/health e instale as dependências (pip install -r requirements.txt).'
            )
        elif not _ok(analyses, 'neural'):
            warnings.append(
                'Detector neural indisponível: o veredito vem só da assinatura de IA nos metadados.'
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
