"""
Detector neural: média de classificadores pré-treinados, cada um com a
calibração publicada pelos próprios autores (sem limiares ajustados nos
nossos dados).

Motores padrão — treinados em geradores de 2025–26 (GPT Image, Nano Banana,
FLUX.2, Midjourney 7, Seedream, Qwen-Image, ...):

  nakas/gpttrace-img-v7          PE-Core-L, 448 px, ONNX       CC BY-SA 4.0
      Limiar dos autores: logit calibrado 0 = 3% de fotos reais acima.
  abacusai/Smaug-AI-Image-Detector  EmbeddingGemma 2, 3 recortes  Apache-2.0
      Limiar dos autores: probabilidade 0.5.

Os números de acerto publicados pelos autores (GPTTrace: 94.9% das IAs com 3%
de falso positivo; Smaug: AUC 0.973 em imagens do Reddit) não foram
reproduzidos por terceiros. Veja o README para o que medimos.

Motores antigos (geradores de 2022–24, limiares que ajustamos no
julienlucas/midjourney-dalle-sd-dataset) continuam disponíveis em
LEGACY_ENGINES para comparação, via SPECTRA_NEURAL_MODELS.

Cada score por motor é reescalado para que o limiar do motor vire 50. O score
final é a média desses scores. Quando os motores discordam do lado, a certeza
vira 'Baixa'. O resultado é um indício, nunca uma prova.

SPECTRA_NEURAL_MODELS (ids separados por vírgula) substitui a lista padrão.
"""
import importlib.util
import json
import math
import os
import threading

import numpy as np
from PIL import Image, ImageOps

DEFAULT_ENGINES = [
    {
        'model_id': 'nakas/gpttrace-img-v7',
        'kind': 'gpttrace-onnx',
        # Revisão fixa: o repositório recebe versões novas com frequência.
        'revision': 'a77e13dfb7486a11303844cc570337dc0771e8fa',
        # Mesmo grafo do fp32 com pesos guardados em fp16 (634 MB em vez de 1.2 GB);
        # segundo os autores, difere do fp32 em no máximo 0.005 logits.
        'onnx_file': 'onnx/model_fp16w.onnx',
        'role': 'GPTTrace v7 (PE-Core-L)',
        'license': 'cc-by-sa-4.0',
        'threshold': 0.5,  # sigmoide do logit calibrado pelos autores
    },
    {
        'model_id': 'abacusai/Smaug-AI-Image-Detector',
        'kind': 'smaug',
        'revision': 'c7c95951e04a87b884a4ad479401b1128c3903bd',
        'role': 'Smaug (EmbeddingGemma 2)',
        'license': 'apache-2.0',
        'threshold': 0.5,  # "0.5 is a good default threshold" (card dos autores)
    },
]

LEGACY_ENGINES = [
    {'model_id': 'haywoodsloan/ai-image-detector-deploy', 'kind': 'hf-classifier',
     'role': 'SwinV2 (2024)', 'license': 'apache-2.0', 'threshold': 0.90},
    {'model_id': 'buildborderless/CommunityForensics-DeepfakeDet-ViT', 'kind': 'hf-classifier',
     'role': 'Community Forensics (2025)', 'license': 'mit', 'threshold': 0.05},
    {'model_id': 'Smogy/SMOGY-Ai-images-detector', 'kind': 'hf-classifier',
     'role': 'Swin (2024)', 'license': 'cc-by-nc-4.0', 'threshold': 0.999},
]


def calibrated_score(prob: float, threshold: float) -> int:
    """Reescala linear por partes: 0→0, threshold→50, 1→100."""
    threshold = min(max(threshold, 1e-6), 1 - 1e-6)
    if prob < threshold:
        s = 50.0 * prob / threshold
    else:
        s = 50.0 + 50.0 * (prob - threshold) / (1.0 - threshold)
    return int(round(min(max(s, 0.0), 100.0)))


def _sigmoid(z: float) -> float:
    return 1.0 / (1.0 + math.exp(-z)) if z >= 0 else math.exp(z) / (1.0 + math.exp(z))


def _engine_specs():
    override = os.environ.get('SPECTRA_NEURAL_MODELS', '').strip()
    if not override:
        return DEFAULT_ENGINES
    known = {e['model_id']: e for e in DEFAULT_ENGINES + LEGACY_ENGINES}
    return [known.get(mid, {'model_id': mid, 'kind': 'hf-classifier', 'role': 'Personalizado',
                            'license': '?', 'threshold': 0.5})
            for mid in (m.strip() for m in override.split(',')) if mid]


def _new_engine(spec):
    return {
        'model_id': spec['model_id'],
        'kind': spec.get('kind', 'hf-classifier'),
        'revision': spec.get('revision'),
        'onnx_file': spec.get('onnx_file'),
        'role': spec['role'],
        'license': spec['license'],
        'threshold': spec.get('threshold', 0.5),
        'processor': None,
        'model': None,
        'cfg': None,
        'arch': None,
        'single_logit': False,
        'loaded': False,
        'error': None,
    }


# Module-level singletons — os modelos são carregados uma vez.
_engines = {f'engine_{i}': _new_engine(spec) for i, spec in enumerate(_engine_specs(), 1)}

_hf_device = None
_initialization_done = False
# Protege o carregamento preguiçoso. Sem o lock, uma segunda requisição que
# chegava durante o primeiro carregamento (download de centenas de MB) via
# _initialization_done=True com os modelos ainda None e falhava.
_load_lock = threading.RLock()

# Mapeamento explícito de labels conhecidos → classe IA ou REAL (motores hf-classifier)
LABEL_MAP_AI = {
    'fake', 'artificial', 'ai', 'ai-generated', 'generated',
    'synthetic', 'synthetic_image', 'aiart', 'diffusion', '1'
}
LABEL_MAP_REAL = {
    'real', 'human', 'authentic', 'natural', 'photo', 'photograph',
    'human_art', 'not_ai', '0'
}


def _norm_label(label) -> str:
    return str(label).lower().strip().replace(' ', '_').replace('-', '_')


def _resolve_probs(id2label, probs_tensor) -> tuple[float, float]:
    """Mapeia as probabilidades de um classificador para (prob_ai, prob_real)."""
    ai_prob = None
    real_prob = None
    for idx, label in id2label.items():
        lbl = _norm_label(label)
        prob_val = float(probs_tensor[int(idx)].item())
        if lbl in LABEL_MAP_AI:
            ai_prob = prob_val
        elif lbl in LABEL_MAP_REAL:
            real_prob = prob_val
    if ai_prob is not None and real_prob is None:
        real_prob = 1.0 - ai_prob
    elif real_prob is not None and ai_prob is None:
        ai_prob = 1.0 - real_prob
    elif ai_prob is None and real_prob is None:
        ai_prob = real_prob = 0.5
    return float(ai_prob), float(real_prob)


# --- Pré-processamento (reimplementado a partir do código publicado pelos autores) ---

def gpttrace_views(img, cfg) -> np.ndarray:
    """
    As duas vistas do GPTTrace (detector.py do repositório): recorte central de
    res×res após redimensionar o lado menor para res, e a imagem inteira
    espremida em res×res. Bicúbico, média/desvio 0.5, NCHW float32.
    Sem rotação EXIF: os autores não aplicaram no treino nem na avaliação.
    """
    res = int(cfg['res'])
    mean = np.array(cfg['mean'], np.float32)
    std = np.array(cfg['std'], np.float32)
    img = img.convert('RGB')
    w, h = img.size
    s = res / min(w, h)
    r = img.resize((max(res, round(w * s)), max(res, round(h * s))), Image.BICUBIC)
    cx, cy = (r.width - res) // 2, (r.height - res) // 2
    vs = [r.crop((cx, cy, cx + res, cy + res)), img.resize((res, res), Image.BICUBIC)]
    return np.stack([(np.asarray(v, np.float32) / 255 - mean) / std for v in vs]).transpose(0, 3, 1, 2)


SMAUG_CROP, SMAUG_SIDE, SMAUG_BUDGET = 528, 576, 140


def smaug_views(img, crops=3):
    """
    Recortes do Smaug (smaug_image_detect.py do repositório): lado menor para
    576 px (ou ampliado para 528 se menor), depois recortes de 528×528 no
    início, centro e fim do lado maior. Aplica a rotação EXIF, como os autores.
    """
    img = ImageOps.exif_transpose(img).convert('RGB')
    w, h = img.size
    if min(w, h) > SMAUG_SIDE:
        s = SMAUG_SIDE / min(w, h)
        img = img.resize((round(w * s), round(h * s)), Image.LANCZOS)
    elif min(w, h) < SMAUG_CROP:
        s = SMAUG_CROP / min(w, h)
        img = img.resize((math.ceil(w * s), math.ceil(h * s)), Image.BICUBIC)
    w, h = img.size
    c = SMAUG_CROP
    cx, cy = (w - c) // 2, (h - c) // 2
    if crops == 1:
        return [img.crop((cx, cy, cx + c, cy + c))]
    if w >= h:
        return [img.crop((x, cy, x + c, cy + c)) for x in (0, cx, w - c)]
    return [img.crop((cx, y, cx + c, y + c)) for y in (0, cy, h - c)]


# --- Carregamento ------------------------------------------------------------

def _load_engine(engine_key: str):
    """Carrega o modelo de um motor (uma tentativa por processo)."""
    with _load_lock:
        return _load_engine_locked(engine_key)


def _load_engine_locked(engine_key: str):
    eng = _engines[engine_key]
    if eng['loaded']:
        return eng['model'] is not None
    # Marcado como tentado já aqui: os retornos abaixo são todos definitivos
    # e o lock impede que outra thread veja o estado intermediário.
    eng['loaded'] = True

    loaders = {'hf-classifier': _load_hf_classifier, 'gpttrace-onnx': _load_gpttrace, 'smaug': _load_smaug}
    try:
        print(f"[Spectra Neural] Carregando {eng['model_id']} ...")
        loaders[eng['kind']](eng)
        print(f"[Spectra Neural] Carregado: {eng['model_id']} ({eng['arch']})")
        return True
    except ImportError as e:
        eng['error'] = f"Dependência ausente: '{e.name or e}'. Instale com: pip install -r requirements.txt"
    except Exception as e:
        eng['error'] = f"{eng['model_id']}: {e}"
    print(f"[Spectra Neural] Falha ao carregar {eng['model_id']}: {eng['error']}")
    eng['model'] = None
    return False


def _torch_device():
    global _hf_device
    if _hf_device is None:
        import torch
        _hf_device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    return _hf_device


def _load_hf_classifier(eng):
    from transformers import AutoImageProcessor, AutoModelForImageClassification
    kw = {'revision': eng['revision']} if eng['revision'] else {}
    processor = AutoImageProcessor.from_pretrained(eng['model_id'], **kw)
    # Só safetensors: pesos em pickle (.bin) podem executar código ao carregar.
    model = AutoModelForImageClassification.from_pretrained(eng['model_id'], use_safetensors=True, **kw)
    model.to(_torch_device()).eval()
    # Saída única = logit de "fake" (sigmoide), como no Community Forensics.
    single_logit = model.config.num_labels == 1
    if not single_logit:
        labels = {_norm_label(v) for v in model.config.id2label.values()}
        if not labels & (LABEL_MAP_AI | LABEL_MAP_REAL):
            raise ValueError(f"labels desconhecidos {sorted(labels)}")
    eng.update(processor=processor, model=model, single_logit=single_logit,
               arch=getattr(model.config, 'model_type', 'transformer'))


def _load_gpttrace(eng):
    import onnxruntime as ort
    from huggingface_hub import hf_hub_download
    cfg_path = hf_hub_download(eng['model_id'], 'config.json', revision=eng['revision'])
    with open(cfg_path, encoding='utf-8') as f:
        cfg = json.load(f)
    onnx_path = hf_hub_download(eng['model_id'], eng['onnx_file'], revision=eng['revision'])
    available = ort.get_available_providers()
    providers = [p for p in ('CUDAExecutionProvider', 'CPUExecutionProvider') if p in available]
    session = ort.InferenceSession(onnx_path, providers=providers)
    eng.update(model=session, cfg=cfg, arch='pe-core-l (onnx)',
               processor=session.get_inputs()[0].name)


def _load_smaug(eng):
    import torch
    from sentence_transformers import SentenceTransformer
    device = _torch_device()
    st = SentenceTransformer(
        eng['model_id'], revision=eng['revision'], device=str(device),
        # Sem a torre de áudio (o detector só usa imagem), como no script dos autores.
        config_kwargs={'audio_config': None},
        # bf16 na GPU; fp32 no CPU (os autores dizem que o modelo é instável em fp16).
        model_kwargs={'torch_dtype': torch.bfloat16 if device.type == 'cuda' else torch.float32},
    )
    ip = st[0].processor.image_processor
    ip.max_soft_tokens = ip.image_seq_length = SMAUG_BUDGET  # igual ao treino
    eng.update(model=st, arch='embedding-gemma2')


def _init_neural_engines():
    """Garante a inicialização de todos os motores."""
    global _initialization_done
    if _initialization_done:
        return
    with _load_lock:
        if _initialization_done:
            return
        for key in _engines:
            _load_engine(key)
        # Só depois do carregamento: quem chegar antes espera no lock.
        _initialization_done = True


_DEPS = ('torch', 'transformers', 'onnxruntime', 'sentence_transformers')


def _deps_ok():
    return all(importlib.util.find_spec(m) is not None for m in _DEPS)


def warmup_neural() -> bool:
    """Carrega os motores no startup (sem dependências instaladas, não faz nada)."""
    if not _deps_ok():
        return False
    _init_neural_engines()
    return any(eng['model'] is not None for eng in _engines.values())


def get_neural_status() -> dict:
    """Estado dos motores neurais para /api/health (não força o carregamento)."""
    deps = _deps_ok()
    engines = {
        key: {'model_id': eng['model_id'], 'license': eng['license'],
              'loaded': eng['model'] is not None, 'error': eng['error']}
        for key, eng in _engines.items()
    }
    loaded = any(e['loaded'] for e in engines.values())
    error = None
    if not deps:
        missing = [m for m in _DEPS if importlib.util.find_spec(m) is None]
        error = f"Dependências ausentes: {', '.join(missing)}. Instale com: pip install -r requirements.txt"
    elif _initialization_done and not loaded:
        error = next((e['error'] for e in engines.values() if e['error']),
                     'Nenhum modelo neural pôde ser carregado.')
    return {'available': deps, 'initialized': _initialization_done, 'loaded': loaded,
            'error': error, 'engines': engines}


# --- Inferência --------------------------------------------------------------

def _certainty(score: int) -> str:
    """Distância do score calibrado até o limite de decisão (50)."""
    diff = abs(score - 50) / 50.0
    return 'Alta' if diff > 0.5 else ('Média' if diff > 0.2 else 'Baixa')


def _prob_hf_classifier(eng, img_rgb) -> float:
    import torch
    inputs = eng['processor'](images=img_rgb, return_tensors="pt")
    inputs = {k: v.to(_torch_device()) for k, v in inputs.items()}
    with torch.no_grad():
        logits = eng['model'](**inputs).logits
    if eng['single_logit']:
        return float(torch.sigmoid(logits)[0, 0])
    probs = torch.softmax(logits, dim=-1)[0]
    return _resolve_probs(eng['model'].config.id2label, probs)[0]


def _prob_gpttrace(eng, img) -> float:
    cfg = eng['cfg']
    logits = eng['model'].run(None, {eng['processor']: gpttrace_views(img, cfg)})[0]
    # Média dos logits das duas vistas menos o offset dos autores: 0 = 3% de FP.
    z = float(np.mean(logits)) - float(cfg.get('offset', 0.0))
    return _sigmoid(z)


def _prob_smaug(eng, img) -> float:
    import torch
    crops = int(os.environ.get('SPECTRA_SMAUG_CROPS', '3'))
    crops = 1 if crops == 1 else 3
    views = [{'image': v} for v in smaug_views(img, crops)]
    with torch.no_grad():
        logits = eng['model'].encode(views, batch_size=len(views), convert_to_tensor=True).float().view(-1)
    return _sigmoid(float(logits.mean()))


_PROB = {'hf-classifier': _prob_hf_classifier, 'gpttrace-onnx': _prob_gpttrace, 'smaug': _prob_smaug}


def _run_single_engine(engine_key: str, img):
    """Executa inferência em um motor e retorna métricas estruturadas."""
    eng = _engines[engine_key]
    if eng['model'] is None:
        return None
    # O GPTTrace usa a imagem sem rotação EXIF; os outros convertem por conta própria.
    source = img if eng['kind'] in ('gpttrace-onnx', 'smaug') else img.convert('RGB')
    ai_prob = _PROB[eng['kind']](eng, source)
    score = calibrated_score(ai_prob, eng['threshold'])
    return {
        'role': eng['role'],
        'model_id': eng['model_id'],
        'model_short': eng['model_id'].split('/')[-1],
        'architecture': eng['arch'],
        'license': eng['license'],
        # Probabilidade do modelo, na escala calibrada pelos autores.
        'ai_prob': round(ai_prob, 4),
        'real_prob': round(1 - ai_prob, 4),
        'threshold': eng['threshold'],
        # Score calibrado: 50 = limiar do motor.
        'score': score,
        'certainty': _certainty(score),
    }


def _concordance(results):
    scores = [r['score'] for r in results]
    if len(scores) < 2:
        return 'single', 'Apenas um motor disponível'
    if all(s >= 60 for s in scores):
        return 'consensus_ai', 'Consenso IA (todos os motores indicam geração por IA)'
    if all(s <= 40 for s in scores):
        return 'consensus_real', 'Consenso autêntico (todos os motores indicam foto real)'
    if any(s >= 60 for s in scores) and any(s <= 40 for s in scores):
        return 'divergence', 'Divergência entre os motores'
    return 'partial', 'Concordância parcial / sinais moderados'


def analyze_neural(image_path: str) -> dict:
    """
    Média dos scores calibrados dos motores carregados (50 = limiar de cada um).

    A certeza combinada cai para 'Baixa' quando os motores discordam do lado
    (uns acima e outros abaixo de 50), mesmo que a média fique longe de 50.
    """
    _init_neural_engines()

    active = [key for key, eng in _engines.items() if eng['model'] is not None]
    if not active:
        err_msg = next((eng['error'] for eng in _engines.values() if eng['error']),
                       'Nenhum modelo neural pôde ser carregado.')
        return {
            'score': 50,
            'failed': True,
            'details': {'metrics': {}, 'error': err_msg, 'help': 'pip install -r requirements.txt'},
            'findings': [f'Detector neural não disponível: {err_msg}']
        }

    try:
        with Image.open(image_path) as src:
            src.load()
            img = src.copy()

        results = {}
        for key in active:
            res = _run_single_engine(key, img)
            if res is not None:
                results[key] = res

        ordered = list(results.values())
        score = int(round(sum(r['score'] for r in ordered) / len(ordered)))

        certainty = _certainty(score)
        if len({r['score'] >= 50 for r in ordered}) > 1:
            certainty = 'Baixa'

        code, text = _concordance(ordered)
        findings = [
            f"{r['model_short']}: score {r['score']} "
            f"({'aponta IA' if r['score'] >= 50 else 'aponta foto real'}; "
            f"probabilidade {r['ai_prob']:.1%}, limiar {r['threshold']:g})"
            for r in ordered
        ]
        offline = [eng['model_id'] for key, eng in _engines.items() if key not in results]
        if offline:
            findings.append(f"Motores indisponíveis: {', '.join(offline)}")

        return {
            'score': score,
            'failed': False,
            'details': {
                'metrics': {
                    'motores_apontando_ia': f"{sum(1 for r in ordered if r['score'] >= 50)} de {len(ordered)}",
                    'certeza_classificacao': certainty,
                    'concordancia_neural': text,
                    'motores_ativos': f"{len(ordered)} de {len(_engines)}",
                },
                'engines': results,
                'concordance_code': code,
                'concordance_text': text,
            },
            'findings': findings,
        }

    except Exception as e:
        return {
            'score': 50,
            'failed': True,
            'details': {'metrics': {}, 'error': str(e)},
            'findings': [f'Erro na inferência neural: {str(e)}']
        }
