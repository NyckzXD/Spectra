"""
Detector neural: média de três classificadores pré-treinados do Hugging Face.

Escolhidos por medição (scratch de avaliação, nov/2026), em 300 imagens do
julienlucas/midjourney-dalle-sd-dataset, com fotos reais vs Midjourney/DALL-E/SD:

  modelo                                         AUC    licença
  haywoodsloan/ai-image-detector-deploy (SwinV2) 0.95   apache-2.0
  Smogy/SMOGY-Ai-images-detector (Swin)          0.92   cc-by-nc-4.0 (uso não comercial)
  buildborderless/CommunityForensics-...-ViT     0.88   mit
  média dos três                                 0.97
  (antigos: Organika/sdxl-detector 0.76, umm-maybe/AI-image-detector 0.67)

Calibração (limiares escolhidos nas mesmas 300 imagens e conferidos em outras
700, que não participaram de nenhuma escolha):
  - Cada modelo tem a própria escala (o Community Forensics quase nunca passa
    de 0.5; o Smogy satura perto de 1). O 'threshold' de cada motor é o ponto
    com ~5% de fotos reais acima dele. O score por motor é reescalado para que
    esse ponto vire 50; assim "o motor aponta IA" significa o mesmo nos três.
  - O score final reescala a MÉDIA das probabilidades com ENSEMBLE_THRESHOLD.
    Na validação: AUC 0.975, 91.6% de acerto no corte 50, 2% das fotos reais
    classificadas como suspeitas/IA.
  - Quando os motores discordam do lado, a certeza vira 'Baixa': na validação o
    erro foi de 25% nesses casos contra 3.5% quando os três concordam.

Limitações: esses números vêm de geradores de 2022–2024. Benchmarks de 2026
mostram que detectores abertos erram muito em Flux, Midjourney v7 e GPT-image.
O resultado é um indício, nunca uma prova.

SPECTRA_NEURAL_MODELS (ids separados por vírgula) substitui a lista padrão;
por exemplo, para remover o Smogy em uso comercial. Modelos fora da lista usam
limiar 0.5, e o score final passa a ser a média dos scores por motor.
"""
import importlib.util
import os
import threading

from PIL import Image

DEFAULT_ENGINES = [
    {
        'model_id': 'haywoodsloan/ai-image-detector-deploy',
        'role': 'SwinV2',
        'license': 'apache-2.0',
        'threshold': 0.90,
    },
    {
        'model_id': 'buildborderless/CommunityForensics-DeepfakeDet-ViT',
        'role': 'Community Forensics (ViT, CVPR 2025)',
        'license': 'mit',
        'threshold': 0.05,
    },
    {
        'model_id': 'Smogy/SMOGY-Ai-images-detector',
        'role': 'Swin',
        'license': 'cc-by-nc-4.0',
        'threshold': 0.999,
    },
]

# Limiar da média das probabilidades dos três motores padrão (vira o score 50).
ENSEMBLE_THRESHOLD = 0.34


def calibrated_score(prob: float, threshold: float) -> int:
    """Reescala linear por partes: 0→0, threshold→50, 1→100."""
    threshold = min(max(threshold, 1e-6), 1 - 1e-6)
    if prob < threshold:
        s = 50.0 * prob / threshold
    else:
        s = 50.0 + 50.0 * (prob - threshold) / (1.0 - threshold)
    return int(round(min(max(s, 0.0), 100.0)))


def _engine_specs():
    override = os.environ.get('SPECTRA_NEURAL_MODELS', '').strip()
    if not override:
        return DEFAULT_ENGINES
    known = {e['model_id']: e for e in DEFAULT_ENGINES}
    return [known.get(mid, {'model_id': mid, 'role': 'Personalizado', 'license': '?', 'threshold': 0.5})
            for mid in (m.strip() for m in override.split(',')) if mid]


def _new_engine(spec):
    return {
        'model_id': spec['model_id'],
        'role': spec['role'],
        'license': spec['license'],
        'threshold': spec.get('threshold', 0.5),
        'processor': None,
        'model': None,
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

# Mapeamento explícito de labels conhecidos → classe IA ou REAL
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
    """
    Mapeia as probabilidades do modelo para (prob_ai, prob_real) de forma robusta,
    usando o dicionário de labels do modelo e o mapeamento explícito.
    """
    ai_prob = None
    real_prob = None

    for idx, label in id2label.items():
        lbl = _norm_label(label)
        prob_val = float(probs_tensor[int(idx)].item())

        if lbl in LABEL_MAP_AI:
            ai_prob = prob_val
        elif lbl in LABEL_MAP_REAL:
            real_prob = prob_val

    # Se apenas uma foi mapeada, calcula a complementar
    if ai_prob is not None and real_prob is None:
        real_prob = 1.0 - ai_prob
    elif real_prob is not None and ai_prob is None:
        ai_prob = 1.0 - real_prob
    elif ai_prob is None and real_prob is None:
        ai_prob = 0.5
        real_prob = 0.5

    return float(ai_prob), float(real_prob)


def _load_engine(engine_key: str):
    """Carrega o modelo de um motor (uma tentativa por processo)."""
    with _load_lock:
        return _load_engine_locked(engine_key)


def _load_engine_locked(engine_key: str):
    global _hf_device
    eng = _engines[engine_key]

    if eng['loaded']:
        return eng['model'] is not None

    # Marcado como tentado já aqui: os retornos abaixo são todos definitivos
    # e o lock impede que outra thread veja o estado intermediário.
    eng['loaded'] = True
    model_id = eng['model_id']

    try:
        import torch
        from transformers import AutoImageProcessor, AutoModelForImageClassification

        if _hf_device is None:
            _hf_device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

        print(f"[Spectra Neural] Carregando {model_id} ...")
        processor = AutoImageProcessor.from_pretrained(model_id)
        # Só safetensors: pesos em pickle (.bin) podem executar código ao carregar.
        model = AutoModelForImageClassification.from_pretrained(model_id, use_safetensors=True)
        model.to(_hf_device)
        model.eval()

        # Saída única = logit de "fake" (sigmoide), como no Community Forensics.
        single_logit = model.config.num_labels == 1
        if not single_logit:
            labels = {_norm_label(v) for v in model.config.id2label.values()}
            if not labels & (LABEL_MAP_AI | LABEL_MAP_REAL):
                eng['error'] = f"{model_id}: labels desconhecidos {sorted(labels)}"
                print(f"[Spectra Neural] {eng['error']}")
                return False

        eng['processor'] = processor
        eng['model'] = model
        eng['single_logit'] = single_logit
        eng['arch'] = getattr(model.config, 'model_type', 'transformer')
        print(f"[Spectra Neural] Carregado: {model_id} ({eng['arch']})")
        return True

    except ImportError as e:
        # Antes dizia sempre 'transformers', mesmo quando faltava o torch.
        eng['error'] = f"Dependência ausente: '{e.name or e}'. Instale com: pip install torch transformers"
        return False
    except Exception as e:
        eng['error'] = f"{model_id}: {e}"
        print(f"[Spectra Neural] Falha ao carregar {model_id}: {e}")
        return False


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


def warmup_neural() -> bool:
    """Carrega os motores no startup (sem dependências instaladas, não faz nada)."""
    if not all(importlib.util.find_spec(m) is not None for m in ('torch', 'transformers')):
        return False
    _init_neural_engines()
    return any(eng['model'] is not None for eng in _engines.values())


def get_neural_status() -> dict:
    """Estado dos motores neurais para /api/health (não força o carregamento)."""
    deps = all(importlib.util.find_spec(m) is not None for m in ('torch', 'transformers'))
    engines = {
        key: {'model_id': eng['model_id'], 'license': eng['license'],
              'loaded': eng['model'] is not None, 'error': eng['error']}
        for key, eng in _engines.items()
    }
    loaded = any(e['loaded'] for e in engines.values())
    error = None
    if not deps:
        error = 'Dependências ausentes: instale torch e transformers.'
    elif _initialization_done and not loaded:
        error = next((e['error'] for e in engines.values() if e['error']),
                     'Nenhum modelo neural pôde ser carregado.')
    return {
        'available': deps,
        'initialized': _initialization_done,
        'loaded': loaded,
        'error': error,
        'engines': engines,
    }


def _certainty(score: int) -> str:
    """Distância do score calibrado até o limite de decisão (50)."""
    diff = abs(score - 50) / 50.0
    return 'Alta' if diff > 0.5 else ('Média' if diff > 0.2 else 'Baixa')


def _run_single_engine(engine_key: str, img_rgb):
    """Executa inferência em um motor e retorna métricas estruturadas."""
    eng = _engines[engine_key]
    if eng['model'] is None:
        return None

    import torch

    inputs = eng['processor'](images=img_rgb, return_tensors="pt")
    inputs = {k: v.to(_hf_device) for k, v in inputs.items()}

    with torch.no_grad():
        logits = eng['model'](**inputs).logits

    if eng['single_logit']:
        ai_prob = float(torch.sigmoid(logits)[0, 0])
        real_prob = 1.0 - ai_prob
    else:
        probs = torch.softmax(logits, dim=-1)[0]
        ai_prob, real_prob = _resolve_probs(eng['model'].config.id2label, probs)

    score = calibrated_score(ai_prob, eng['threshold'])
    return {
        'role': eng['role'],
        'model_id': eng['model_id'],
        'model_short': eng['model_id'].split('/')[-1],
        'architecture': eng['arch'],
        'license': eng['license'],
        # Probabilidade crua do modelo (cada um tem a própria escala).
        'ai_prob': round(ai_prob, 4),
        'real_prob': round(real_prob, 4),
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
    Média das probabilidades de IA dos motores carregados.

    A certeza combinada cai para 'Baixa' quando os motores discordam do lado
    (uns acima e outros abaixo de 50%), mesmo que a média fique longe de 0.5.
    """
    _init_neural_engines()

    active = [key for key, eng in _engines.items() if eng['model'] is not None]
    if not active:
        err_msg = next((eng['error'] for eng in _engines.values() if eng['error']),
                       'Nenhum modelo neural pôde ser carregado.')
        return {
            'score': 50,
            'failed': True,
            'details': {
                'metrics': {},
                'error': err_msg,
                'help': 'pip install -r requirements.txt',
            },
            'findings': [f'Detector neural não disponível: {err_msg}']
        }

    try:
        with Image.open(image_path) as img:
            img_rgb = img.convert('RGB')

        results = {}
        for key in active:
            res = _run_single_engine(key, img_rgb)
            if res is not None:
                results[key] = res

        ordered = list(results.values())
        ai_prob = sum(r['ai_prob'] for r in ordered) / len(ordered)

        default_ids = [e['model_id'] for e in DEFAULT_ENGINES]
        if [r['model_id'] for r in ordered] == default_ids:
            # Conjunto completo e calibrado: reescala a média das probabilidades.
            score = calibrated_score(ai_prob, ENSEMBLE_THRESHOLD)
        else:
            # Motor faltando ou lista personalizada: o limiar da média não vale;
            # usa a média dos scores calibrados de cada motor.
            score = int(round(sum(r['score'] for r in ordered) / len(ordered)))

        certainty = _certainty(score)
        sides = {r['score'] >= 50 for r in ordered}
        if len(sides) > 1:
            # Motores em lados opostos: na validação, 25% de erro contra 3.5%.
            certainty = 'Baixa'

        code, text = _concordance(ordered)
        findings = [
            f"{r['model_short']}: score {r['score']} "
            f"({'aponta IA' if r['score'] >= 50 else 'aponta foto real'}; "
            f"probabilidade crua {r['ai_prob']:.1%}, limiar {r['threshold']:g})"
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
                    # Média das probabilidades cruas; o score é essa média calibrada.
                    'media_probabilidades_brutas': round(ai_prob, 4),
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
