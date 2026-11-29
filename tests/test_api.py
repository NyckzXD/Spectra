"""
Testes do endpoint /analyze e das proteções de entrada.

Os analisadores de deep learning (neural/CLIP) são substituídos por stubs, então
os testes rodam rápido, sem torch e sem baixar modelos.

    python -m pytest tests -q
"""
import io
import os
import sys
import threading
import time

import numpy as np
import pytest
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import app as spectra  # noqa: E402
from analyzers import neural_analyzer  # noqa: E402


def _failed(msg='indisponível'):
    return {'score': 50, 'failed': True, 'details': {'metrics': {}, 'error': msg}, 'findings': [msg]}


def _neural_ok(prob_ai=0.9):
    return {
        'score': int(prob_ai * 100),
        'failed': False,
        'details': {'metrics': {
            'probabilidade_ai': prob_ai,
            'probabilidade_real': 1 - prob_ai,
            'certeza_classificacao': 'Alta',
            'modelo_pretreinado': 'stub/model',
        }},
        'findings': [],
    }


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(spectra, 'analyze_neural', lambda path: _failed())
    monkeypatch.setattr(spectra, 'analyze_clip', lambda path: _failed())
    return spectra.app.test_client()


def _encode(img, fmt):
    buf = io.BytesIO()
    img.save(buf, fmt)
    return buf.getvalue()


def _textured_image(size=(320, 240)):
    rng = np.random.default_rng(0)
    w, h = size
    y, x = np.mgrid[0:h, 0:w]
    base = 120 + 60 * np.sin(x / 25.0) * np.cos(y / 35.0)
    arr = np.stack([base + rng.normal(0, 4, (h, w)) for _ in range(3)], axis=-1)
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))


def _post(client, data, name):
    return client.post('/analyze', data={'image': (io.BytesIO(data), name)},
                       content_type='multipart/form-data')


def test_sem_arquivo(client):
    assert client.post('/analyze').status_code == 400


def test_arquivo_que_nao_e_imagem_nao_expoe_caminho(client):
    r = _post(client, b'isto nao e uma imagem', 'x.jpg')
    assert r.status_code == 400
    err = r.get_json()['error']
    assert spectra.UPLOAD_FOLDER not in err and 'upload_' not in err


def test_jpeg_truncado_e_rejeitado(client):
    data = _encode(_textured_image(), 'JPEG')
    r = _post(client, data[:len(data) // 3], 'x.jpg')
    assert r.status_code == 400


def test_imagem_minuscula_e_rejeitada(client):
    r = _post(client, _encode(Image.new('RGB', (8, 8)), 'PNG'), 'x.png')
    assert r.status_code == 400
    assert 'pequena' in r.get_json()['error']


def test_imagem_de_cor_unica_e_rejeitada(client):
    r = _post(client, _encode(Image.new('RGB', (300, 300), (120, 30, 200)), 'JPEG'), 'x.jpg')
    assert r.status_code == 400
    assert 'cor' in r.get_json()['error']


def test_limite_de_megapixels(client):
    # Arquivo de poucos KB, mas 56 MP: precisa ser barrado antes de decodificar.
    data = _encode(Image.new('L', (8000, 7000), 0), 'PNG')
    assert len(data) < 1_000_000
    t = time.time()
    r = _post(client, data, 'bomba.png')
    assert r.status_code == 400
    assert 'megapixels' in r.get_json()['error']
    assert time.time() - t < 5


def test_sem_neural_avisa_e_baixa_confianca(client):
    r = _post(client, _encode(_textured_image(), 'PNG'), 'ok.png')
    assert r.status_code == 200
    body = r.get_json()
    assert body['success'] is True
    assert 'neural' in body['failed_analyzers']
    assert body['confidence'] == 'low'
    assert any('neural' in w.lower() for w in body['warnings'])


def test_com_neural_sem_aviso(client, monkeypatch):
    monkeypatch.setattr(spectra, 'analyze_neural', lambda path: _neural_ok(0.95))
    body = _post(client, _encode(_textured_image(), 'PNG'), 'ok.png').get_json()
    assert body['warnings'] == []
    assert body['score'] >= 60


def test_sem_neural_nao_ha_veredito(client):
    # As heurísticas forenses rodam, mas não separam foto real de IA: sem o
    # neural o app não pode transformar ruído num veredito.
    body = _post(client, _encode(_textured_image(), 'PNG'), 'ok.png').get_json()
    assert body['verdict'] == 'Inconclusivo (Detector Neural Indisponível)'
    assert body['score'] == 50 and body['confidence'] == 'low'


def test_forenses_sao_informativas_e_nao_mudam_o_score(client, monkeypatch):
    monkeypatch.setattr(spectra, 'analyze_neural', lambda path: _neural_ok(0.95))
    first = _post(client, _encode(_textured_image(), 'PNG'), 'ok.png').get_json()

    def boom(path):
        raise RuntimeError(f'falhou ao ler {path}')
    for name in ('analyze_noise', 'analyze_statistical', 'analyze_wavelet'):
        monkeypatch.setattr(spectra, name, boom)
    second = _post(client, _encode(_textured_image(), 'PNG'), 'ok.png').get_json()

    assert first['analyses']['noise']['informational'] is True
    assert first['score'] == second['score']
    # A exceção trazia o caminho do upload; ele não pode chegar ao cliente.
    err = second['analyses']['noise']['details']['error']
    assert spectra.UPLOAD_FOLDER not in err and 'upload_' not in err


def test_uploads_sao_apagados(client):
    before = set(os.listdir(spectra.UPLOAD_FOLDER))
    _post(client, _encode(_textured_image(), 'PNG'), 'ok.png')
    _post(client, b'lixo', 'x.png')
    assert set(os.listdir(spectra.UPLOAD_FOLDER)) == before


def test_health_informa_modelos(client):
    body = client.get('/api/health').get_json()
    assert body['status'] in ('ok', 'degraded')
    assert set(body['models']) == {'neural', 'clip'}
    for m in body['models'].values():
        assert {'available', 'loaded', 'error'} <= set(m)


def test_carregamento_neural_concorrente(monkeypatch):
    """A 2ª thread não pode ver 'inicializado' com os modelos ainda None."""
    engines = {k: dict(v, model=None, loaded=False, error=None)
               for k, v in neural_analyzer._engines.items()}
    monkeypatch.setattr(neural_analyzer, '_engines', engines)
    monkeypatch.setattr(neural_analyzer, '_initialization_done', False)

    def slow_load(key):
        with neural_analyzer._load_lock:
            if not engines[key]['loaded']:
                time.sleep(0.3)
                engines[key]['model'] = object()
                engines[key]['loaded'] = True
            return True
    monkeypatch.setattr(neural_analyzer, '_load_engine', slow_load)

    seen = []
    first = threading.Thread(target=neural_analyzer._init_neural_engines)
    first.start()
    time.sleep(0.05)
    neural_analyzer._init_neural_engines()
    seen.append(all(e['model'] is not None for e in engines.values()))
    first.join()
    assert seen == [True]


def test_arquivo_acima_do_limite_responde_json(client):
    data = b'0' * (spectra.app.config['MAX_CONTENT_LENGTH'] + 1024)
    r = _post(client, data, 'grande.jpg')
    assert r.status_code == 413
    assert 'MB' in r.get_json()['error']


def test_frontend_usa_o_mesmo_limite_e_faixas_do_backend():
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    js = open(os.path.join(root, 'static', 'js', 'app.js'), encoding='utf-8').read()
    mb = spectra.app.config['MAX_CONTENT_LENGTH'] // (1024 * 1024)
    assert f'MAX_UPLOAD_BYTES = {mb} * 1024 * 1024' in js
    # Faixas de cor = limites de get_verdict.
    for limit in (25, 40, 59, 74):
        assert f'score <= {limit}' in js
        assert spectra.get_verdict(limit)[1] != spectra.get_verdict(limit + 1)[1]


def test_get_verdict_faixas():
    assert spectra.get_verdict(0)[1] == 'real'
    assert spectra.get_verdict(30)[1] == 'inconclusive-real'
    assert spectra.get_verdict(50)[1] == 'inconclusive'
    assert spectra.get_verdict(65)[1] == 'suspect'
    assert spectra.get_verdict(100)[1] == 'ai'


def test_analise_paralela_traz_todos_os_analisadores(client, monkeypatch):
    monkeypatch.setattr(spectra, 'analyze_neural', lambda path: _neural_ok(0.95))
    body = _post(client, _encode(_textured_image(), 'PNG'), 'ok.png').get_json()
    assert set(body['analyses']) == {'metadata', 'neural', 'clip', 'wavelet', 'spectral',
                                     'noise', 'statistical', 'artifacts'}
    assert body['analyses']['neural']['score'] == 95
