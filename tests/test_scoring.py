"""
Testes de metadados, piso de score, resumo e utilitários de calibração.

    python -m pytest tests -q
"""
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


def test_resumo_so_usa_regras_que_dispararam(tmp_path):
    path = _textured(tmp_path)
    analyses = {
        'metadata': analyze_metadata(path),
        'noise': analyze_noise(path),
        'statistical': analyze_statistical(path),
        'wavelet': analyze_wavelet(path),
    }
    fired = {s['text'] for k in ('noise', 'statistical', 'wavelet')
             for s in analyses[k]['details']['signals']}
    summary = spectra.generate_summary(50, 'x', 'medium', analyses)
    assert summary['key_findings'], 'esperava ao menos um achado'
    for finding in summary['key_findings']:
        assert finding in fired
    assert not any('AUC' in f for f in summary['key_findings'])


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
