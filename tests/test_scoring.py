"""
Testes de metadados, piso de score, resumo e utilitários de calibração.

    python -m pytest tests -q
"""
import importlib.util
import os
import sys

import numpy as np
import pytest
from PIL import Image, PngImagePlugin

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import app as spectra  # noqa: E402
import calibrate  # noqa: E402
from analyzers import analyze_metadata, analyze_noise, analyze_statistical, analyze_wavelet  # noqa: E402
from analyzers._signals import Signals  # noqa: E402

XMP_TEMPLATE = (
    '<x:xmpmeta xmlns:x="adobe:ns:meta/"><rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">'
    '<rdf:Description xmlns:Iptc4xmpExt="http://iptc.org/std/Iptc4xmpExt/2008-02-29/" '
    'Iptc4xmpExt:DigitalSourceType="http://cv.iptc.org/newscodes/digitalsourcetype/{value}"/>'
    '</rdf:RDF></x:xmpmeta>'
)


def _png(tmp_path, name, texts):
    info = PngImagePlugin.PngInfo()
    for k, v in texts.items():
        info.add_text(k, v)
    path = tmp_path / name
    Image.new('RGB', (96, 96), (90, 120, 150)).save(path, 'PNG', pnginfo=info)
    return str(path)


def _textured(tmp_path, name='t.png'):
    rng = np.random.default_rng(0)
    y, x = np.mgrid[0:256, 0:320]
    base = 120 + 60 * np.sin(x / 25.0) * np.cos(y / 35.0)
    arr = np.stack([base + rng.normal(0, 4, base.shape) for _ in range(3)], axis=-1)
    path = tmp_path / name
    Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8)).save(path)
    return str(path)


# --- Metadados -------------------------------------------------------------

def test_iptc_digital_capture_nao_e_ia(tmp_path):
    # O campo DigitalSourceType existe em fotos de câmera; só o valor importa.
    padding = ' ' * 800  # o valor fica depois do caractere 500, como em XMP reais
    path = _png(tmp_path, 'cam.png', {'XML:com.adobe.xmp': padding + XMP_TEMPLATE.format(value='digitalCapture')})
    r = analyze_metadata(path)
    assert not r['explicit_ai_signature']
    assert r['score'] < 90


def test_iptc_trained_algorithmic_media_e_ia_mesmo_depois_de_500_chars(tmp_path):
    padding = ' ' * 800
    path = _png(tmp_path, 'ai.png', {'XML:com.adobe.xmp': padding + XMP_TEMPLATE.format(value='trainedAlgorithmicMedia')})
    r = analyze_metadata(path)
    assert r['explicit_ai_signature'] and r['score'] >= 90


def test_um_rotulo_de_parametro_sozinho_nao_e_ia(tmp_path):
    path = _png(tmp_path, 'receita.png', {'Description': 'Receita de bolo. Steps: misture tudo e asse.'})
    r = analyze_metadata(path)
    assert not r['explicit_ai_signature']
    assert r['score'] == 50


def test_parametros_a1111_sao_ia(tmp_path):
    params = 'a cat, Steps: 30, Sampler: DPM++ 2M, CFG scale: 7, Seed: 123, Model hash: abc'
    path = _png(tmp_path, 'a1111.png', {'parameters': params})
    r = analyze_metadata(path)
    assert r['explicit_ai_signature'] and r['score'] >= 90


# --- Score composto --------------------------------------------------------

def _meta(explicit, score=98):
    return {'score': score, 'has_signal': True, 'explicit_ai_signature': explicit, 'findings': []}


def _neural(prob_ai):
    return {'score': int(prob_ai * 100), 'details': {'metrics': {'certeza_classificacao': 'Alta'}}}


def test_assinatura_explicita_e_piso_do_composite():
    analyses = {'metadata': _meta(True), 'neural': _neural(0.10),
                'noise': {'score': 50}, 'statistical': {'score': 50}, 'wavelet': {'score': 50}}
    assert spectra.calculate_composite_score(analyses) >= spectra.AI_SIGNATURE_FLOOR


def test_sem_assinatura_explicita_neural_decide():
    analyses = {'metadata': _meta(False, score=90), 'neural': _neural(0.10),
                'noise': {'score': 50}, 'statistical': {'score': 50}, 'wavelet': {'score': 50}}
    assert spectra.calculate_composite_score(analyses) < spectra.AI_SIGNATURE_FLOOR


# --- Achados e resumo ------------------------------------------------------

def test_signals_score_e_achados():
    s = Signals(50)
    s.add(-22, 'a')
    s.add(8, 'b')
    s.add(-40, 'c')
    assert s.score == 0  # clamp
    assert s.findings()[0].startswith('c ')
    assert [d['text'] for d in s.as_details()] == ['c', 'a', 'b']


@pytest.mark.parametrize('func', [analyze_noise, analyze_statistical, analyze_wavelet])
def test_score_do_analisador_bate_com_os_sinais(tmp_path, func):
    r = func(_textured(tmp_path))
    deltas = sum(s['delta'] for s in r['details']['signals'])
    assert r['score'] == int(round(min(max(50 + deltas, 0), 100)))
    assert len(r['findings']) == len(r['details']['signals'])


def _neural_result(probs):
    engines = {f'engine_{i}': {'score': int(p * 100), 'ai_prob': p} for i, p in enumerate(probs, 1)}
    mean = sum(probs) / len(probs)
    cert = 'Alta' if abs(2 * mean - 1) > 0.5 else ('Média' if abs(2 * mean - 1) > 0.2 else 'Baixa')
    if len({p >= 0.5 for p in probs}) > 1:
        cert = 'Baixa'
    return {'score': int(mean * 100), 'details': {
        'metrics': {'probabilidade_ai': mean, 'certeza_classificacao': cert}, 'engines': engines}}


def test_resumo_nao_usa_heuristicas_forenses(tmp_path):
    path = _textured(tmp_path)
    analyses = {
        'metadata': analyze_metadata(path),
        'neural': _neural_result([0.9, 0.8, 0.7]),
        'noise': analyze_noise(path),
        'statistical': analyze_statistical(path),
        'wavelet': analyze_wavelet(path),
    }
    fired = {s['text'] for k in ('noise', 'statistical', 'wavelet')
             for s in analyses[k]['details']['signals']}
    summary = spectra.generate_summary(80, 'x', 'high', analyses)
    assert summary['key_findings'][0].startswith('Detector neural: score 80/100')
    assert '3 de 3 modelos' in summary['key_findings'][0]
    assert not set(summary['key_findings']) & fired
    assert 'não uma prova' in summary['text']


def test_confianca_vem_do_neural():
    assert spectra.calculate_concordance({'neural': _neural_result([0.95, 0.9, 0.97])})[0] == 'high'
    # Motores discordando do lado → certeza baixa, mesmo com média alta.
    level, agreement = spectra.calculate_concordance({'neural': _neural_result([0.99, 0.95, 0.2])})
    assert level == 'low' and agreement == pytest.approx(2 / 3)
    # EXIF de câmera contra neural que aponta IA rebaixa a confiança.
    meta = {'score': 5, 'has_signal': True, 'explicit_ai_signature': False}
    assert spectra.calculate_concordance(
        {'neural': _neural_result([0.95, 0.9, 0.97]), 'metadata': meta})[0] == 'medium'
    assert spectra.calculate_concordance({'neural': {'score': 50, 'failed': True}})[0] == 'low'


# --- Calibração ------------------------------------------------------------

def test_flatten_ignora_analisador_que_falhou():
    flat = calibrate.flatten_metrics({
        'noise': {'score': 50, 'failed': True, 'details': {'metrics': {'x': 1.0}}},
        'wavelet': {'score': 30, 'details': {'metrics': {'k': 2.0}}},
    })
    assert flat['noise.score'] is None and 'noise.x' not in flat
    assert flat['wavelet.score'] == 30 and flat['wavelet.k'] == 2.0


def test_normalize_image_padroniza_formato_e_tamanho(tmp_path):
    src = tmp_path / 'grande.png'
    Image.new('RGB', (2000, 1000), (10, 20, 30)).save(src)
    out = calibrate.normalize_image(str(src), str(tmp_path), 640, 'jpeg')
    with Image.open(out) as img:
        assert img.format == 'JPEG' and max(img.size) == 640


def test_confound_detecta_resolucao():
    rows = []
    for i in range(4):
        rows.append({'label': 0, '_info': {'megapixels': 20 + i, 'max_side': 6000, 'file_size_kb': 5000, 'format': 'jpeg'}})
        rows.append({'label': 1, '_info': {'megapixels': 0.2, 'max_side': 640, 'file_size_kb': 300, 'format': 'png'}})
    report = {c['feature']: c['power'] for c in calibrate._confound_report(rows)}
    assert report['megapixels'] == 1.0 and report['formato = png'] == 1.0


# --- Ensemble neural -------------------------------------------------------

def test_calibrated_score():
    from analyzers.neural_analyzer import calibrated_score
    assert calibrated_score(0.0, 0.34) == 0
    assert calibrated_score(0.34, 0.34) == 50
    assert calibrated_score(1.0, 0.34) == 100
    assert calibrated_score(0.17, 0.34) == 25
    assert calibrated_score(0.999, 0.999) == 50  # limiar perto de 1 (Smogy)


def _fake_engines(na, monkeypatch, specs, probs):
    engines = {f'engine_{i}': dict(na._new_engine(spec), model=object(), loaded=True)
               for i, spec in enumerate(specs, 1)}
    monkeypatch.setattr(na, '_engines', engines)
    monkeypatch.setattr(na, '_initialization_done', True)
    by_key = dict(zip(engines, probs, strict=True))

    def run(key, img):
        eng = engines[key]
        s = na.calibrated_score(by_key[key], eng['threshold'])
        return {'model_id': eng['model_id'], 'model_short': key, 'ai_prob': by_key[key],
                'threshold': eng['threshold'], 'score': s, 'certainty': na._certainty(s)}
    monkeypatch.setattr(na, '_run_single_engine', run)


@pytest.mark.parametrize('probs, score, certainty, code', [
    ([0.9, 0.8, 0.95], 88, 'Alta', 'consensus_ai'),
    ([0.1, 0.2, 0.05], 12, 'Alta', 'consensus_real'),
    ([0.99, 0.95, 0.10], 68, 'Baixa', 'divergence'),
])
def test_ensemble_personalizado_usa_media_dos_scores(tmp_path, monkeypatch, probs, score, certainty, code):
    from analyzers import neural_analyzer as na
    specs = [{'model_id': f'x/m{i}', 'role': 'r', 'license': 'l'} for i in range(1, 4)]  # limiar 0.5
    _fake_engines(na, monkeypatch, specs, probs)
    r = na.analyze_neural(_textured(tmp_path))
    assert r['score'] == score
    assert r['details']['metrics']['certeza_classificacao'] == certainty
    assert r['details']['concordance_code'] == code


def test_motores_padrao_usam_limiar_dos_autores(tmp_path, monkeypatch):
    from analyzers import neural_analyzer as na
    # Nada calibrado nos nossos dados: os limiares são os publicados pelos autores.
    assert {e['model_id']: e['threshold'] for e in na.DEFAULT_ENGINES} == {
        'nakas/gpttrace-img-v7': 0.5, 'abacusai/Smaug-AI-Image-Detector': 0.5}
    assert all(e.get('revision') for e in na.DEFAULT_ENGINES), 'revisões devem ser fixas'
    _fake_engines(na, monkeypatch, na.DEFAULT_ENGINES, [0.9, 0.7])
    r = na.analyze_neural(_textured(tmp_path))
    assert r['score'] == 80  # média de 90 e 70
    assert r['details']['concordance_code'] == 'consensus_ai'


def test_gpttrace_views_igual_ao_detector_dos_autores():
    from analyzers.neural_analyzer import gpttrace_views
    cfg = {'res': 448, 'mean': [0.5] * 3, 'std': [0.5] * 3}
    img = Image.new('RGB', (900, 600), (255, 0, 0))
    v = gpttrace_views(img, cfg)
    assert v.shape == (2, 3, 448, 448) and v.dtype == np.float32
    # vermelho puro → canal R = (1 - 0.5) / 0.5 = 1, G/B = -1
    assert np.allclose(v[:, 0], 1.0) and np.allclose(v[:, 1:], -1.0)


@pytest.mark.parametrize('size, crops, expected', [
    ((1200, 800), 3, 3), ((800, 1200), 3, 3), ((300, 200), 3, 3), ((1000, 700), 1, 1)])
def test_smaug_views(size, crops, expected):
    from analyzers.neural_analyzer import SMAUG_CROP, smaug_views
    vs = smaug_views(Image.new('RGB', size), crops)
    assert len(vs) == expected and all(v.size == (SMAUG_CROP, SMAUG_CROP) for v in vs)


def test_prob_gpttrace_subtrai_offset_dos_autores():
    from analyzers import neural_analyzer as na

    class FakeSession:
        def run(self, _outputs, feeds):
            assert feeds['pixel_values'].shape == (2, 3, 448, 448)
            return [np.array([[2.0], [1.4]], np.float32), None]  # média 1.7

    eng = {'model': FakeSession(), 'processor': 'pixel_values',
           'cfg': {'res': 448, 'mean': [0.5] * 3, 'std': [0.5] * 3, 'offset': 1.7}}
    assert na._prob_gpttrace(eng, Image.new('RGB', (500, 500))) == pytest.approx(0.5, abs=1e-6)


def test_prob_smaug_media_dos_logits_dos_recortes(monkeypatch):
    torch = pytest.importorskip('torch')
    from analyzers import neural_analyzer as na

    class FakeST:
        def encode(self, items, batch_size, convert_to_tensor):
            assert len(items) == 3 and all('image' in i for i in items)
            return torch.tensor([[1.0], [-1.0], [3.0]])  # média 1.0

    monkeypatch.delenv('SPECTRA_SMAUG_CROPS', raising=False)
    p = na._prob_smaug({'model': FakeST()}, Image.new('RGB', (1000, 700)))
    assert p == pytest.approx(1 / (1 + np.exp(-1.0)), abs=1e-6)


def test_ensemble_sem_motores_falha(tmp_path, monkeypatch):
    from analyzers import neural_analyzer as na
    engines = {'engine_1': dict(na._new_engine({'model_id': 'x/m', 'role': 'r', 'license': 'l'}),
                                loaded=True, error='sem rede')}
    monkeypatch.setattr(na, '_engines', engines)
    monkeypatch.setattr(na, '_initialization_done', True)
    r = na.analyze_neural(_textured(tmp_path))
    assert r['failed'] and 'sem rede' in r['details']['error']


# --- C2PA ----------------------------------------------------------------
# Fixtures assinadas com o certificado de TESTE oficial do c2pa-python
# (contentauth/c2pa-python/tests/fixtures). c2pa_algorithmic.jpg é o C.jpg de lá.

FIXTURES = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'fixtures')
needs_c2pa = pytest.mark.skipif(importlib.util.find_spec('c2pa') is None, reason='c2pa-python não instalado')


@needs_c2pa
def test_c2pa_declarando_ia_e_assinatura_explicita():
    r = analyze_metadata(os.path.join(FIXTURES, 'c2pa_ai.jpg'))
    assert r['explicit_ai_signature'] and r['score'] >= 90
    assert r['details']['c2pa']['ai'] is True
    assert 'C2PA' in r['findings'][0]


@needs_c2pa
def test_c2pa_declarando_captura_e_sinal_de_foto_real():
    r = analyze_metadata(os.path.join(FIXTURES, 'c2pa_camera.jpg'))
    assert not r['explicit_ai_signature'] and r['has_signal'] and r['score'] <= 10


@needs_c2pa
def test_c2pa_algorithmic_media_nao_e_ia():
    # IPTC algorithmicMedia = criado por algoritmo SEM treino (procedural), não IA generativa.
    r = analyze_metadata(os.path.join(FIXTURES, 'c2pa_algorithmic.jpg'))
    assert r['details']['c2pa']['source_types'] == ['algorithmicmedia']
    assert not r['explicit_ai_signature'] and r['score'] < 90


def test_c2pa_nunca_busca_manifesto_remoto():
    from analyzers.metadata_analyzer import C2PA_SETTINGS
    assert C2PA_SETTINGS['verify']['remote_manifest_fetch'] is False
    assert C2PA_SETTINGS['verify']['ocsp_fetch'] is False


@needs_c2pa
def test_sem_c2pa_devolve_none(tmp_path):
    r = analyze_metadata(_textured(tmp_path))
    assert r['details']['c2pa'] is None
