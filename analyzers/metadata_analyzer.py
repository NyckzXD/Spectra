import re
from PIL import Image
from PIL.ExifTags import TAGS

# Campos que contêm texto livre digitado por humanos (legendas, descrições, autoria).
# Palavras de gerador de IA que caem aqui NÃO devem contar como assinatura, pois
# termos como "runway", "muse", "imagen", "gemini", "sora" são palavras/nomes comuns
# do dia a dia e geram falsos positivos severos se buscados em texto livre.
FREE_TEXT_FIELDS = {
    'imagedescription', 'usercomment', 'artist', 'copyright', 'comment',
    'xpcomment', 'xpsubject', 'xptitle', 'title', 'subject'
}

# Termos inequívocos: nomes de produto/engine compostos ou com pontuação específica.
# Praticamente não aparecem por acaso em texto comum -> seguros para scan em qualquer campo.
UNAMBIGUOUS_AI_TAGS = [
    'stable diffusion', 'dall-e', 'dall·e', 'midjourney', 'comfyui', 'automatic1111',
    'a1111', 'novelai', 'adobe firefly', 'flux.1', 'invoke ai', 'invokeai',
    'foocus', 'fooocus', 'dreamstudio', 'dream studio',
    'craiyon', 'leonardo.ai', 'leonardo ai', 'playground ai', 'ideogram',
    'copilot designer', 'bing image creator', 'nightcafe', 'artbreeder',
    'kling ai', 'recraft ai',
]

# Rótulos de parâmetros de geração (formato do A1111/Forge: "Steps: 30, Sampler: ...").
# Um rótulo sozinho não prova nada (legendas e receitas também têm "Steps:"),
# então só conta quando pelo menos MIN_PARAM_TOKENS aparecem juntos.
GENERATION_PARAM_TOKENS = [
    'steps:', 'sampler:', 'cfg scale:', 'seed:', 'negative prompt:', 'model hash:',
    'denoising strength:', 'clip skip:', 'lora:', 'vae:', 'schedule type:',
]
MIN_PARAM_TOKENS = 3

# Valores IPTC DigitalSourceType que declaram mídia gerada por algoritmo/IA.
# O nome do campo ('digitalsourcetype') NÃO é sinal: fotos de câmera também o
# usam, com o valor 'digitalCapture'. Só o valor importa.
# 'algorithmicMedia' NÃO entra: pelo IPTC é mídia criada por algoritmo sem dados
# de treino (gráfico procedural, render), não IA generativa. Por substring,
# 'trainedalgorithmicmedia' também cobre 'compositewithtrainedalgorithmicmedia'.
IPTC_AI_SOURCE_TYPES = [
    'compositewithtrainedalgorithmicmedia',
    'trainedalgorithmicmedia',
]

# Campos guardados para exibição são cortados em 500 caracteres, mas a busca de
# assinaturas usa até SCAN_LIMIT: pacotes XMP são longos e o DigitalSourceType
# costuma ficar depois do caractere 500.
DISPLAY_LIMIT = 500
SCAN_LIMIT = 50_000

# --- C2PA (Content Credentials) ---------------------------------------------
# Manifesto assinado que geradores como Adobe Firefly, Google e OpenAI embutem.
# O PIL não lê esse formato (JUMBF); usamos o SDK oficial (c2pa-python).
# Só os tipos IPTC de IA generativa. 'algorithmicMedia' (algoritmo sem treino)
# e 'compositeSynthetic' (elementos sintéticos quaisquer, ex.: CGI) não provam IA.
C2PA_AI_SOURCE_TYPES = ('trainedalgorithmicmedia', 'compositewithtrainedalgorithmicmedia')
C2PA_CAPTURE_SOURCE_TYPES = ('digitalcapture', 'computationalcapture')
# O arquivo vem de quem fez o upload: nunca deixar o SDK buscar manifestos
# remotos nem fazer consultas OCSP, ou um arquivo poderia fazer o servidor
# acessar uma URL escolhida pelo atacante.
C2PA_SETTINGS = {'verify': {'remote_manifest_fetch': False, 'ocsp_fetch': False}}


def _source_types(node, out):
    """Coleta recursivamente todos os valores de digitalSourceType do manifesto."""
    if isinstance(node, dict):
        for k, v in node.items():
            if k.lower() == 'digitalsourcetype' and isinstance(v, str):
                out.append(v.rsplit('/', 1)[-1].lower())
            else:
                _source_types(v, out)
    elif isinstance(node, list):
        for v in node:
            _source_types(v, out)
    return out


def read_c2pa(image_path):
    """
    Lê o manifesto C2PA embutido. Retorna None quando não há manifesto, e um
    dict com 'error' quando o SDK não está instalado ou o manifesto é ilegível.
    """
    try:
        import c2pa
    except ImportError:
        return {'error': 'c2pa-python não instalado'}

    import json
    try:
        ctx = c2pa.Context(c2pa.Settings.from_dict(C2PA_SETTINGS))
        with c2pa.Reader(image_path, context=ctx) as reader:
            store = json.loads(reader.json())
            state = reader.get_validation_state()
    except Exception as e:  # sem manifesto ou formato não suportado
        if 'ManifestNotFound' in type(e).__name__ or 'NotSupported' in type(e).__name__:
            return None
        return {'error': f'{type(e).__name__}: {e}'[:200]}

    manifests = store.get('manifests') or {}
    active = manifests.get(store.get('active_manifest')) or {}
    generator = active.get('claim_generator') or ', '.join(
        str(g.get('name', '')) for g in (active.get('claim_generator_info') or []) if isinstance(g, dict))
    agents = []
    for a in active.get('assertions') or []:
        for act in ((a.get('data') or {}).get('actions') or []) if isinstance(a, dict) else []:
            agent = act.get('softwareAgent') if isinstance(act, dict) else None
            if isinstance(agent, dict):
                agent = agent.get('name')
            if agent:
                agents.append(str(agent))
    issuer = (active.get('signature_info') or {}).get('issuer')
    types_active = _source_types(active, [])
    types_all = _source_types(manifests, [])
    return {
        'generator': generator or None,
        'software_agents': sorted(set(agents))[:5],
        'issuer': issuer,
        'validation_state': str(state) if state is not None else None,
        'source_types': sorted(set(types_all)),
        # IA em qualquer manifesto (inclusive ingredientes: edição feita sobre imagem de IA).
        'ai': any(t in C2PA_AI_SOURCE_TYPES for t in types_all),
        # Captura declarada no manifesto ativo, sem IA em nenhum ponto da cadeia.
        'capture': any(t in C2PA_CAPTURE_SOURCE_TYPES for t in types_active),
    }

# Termos ambíguos: palavras/nomes comuns que só devem contar quando aparecem em
# campos TÉCNICOS/ESTRUTURAIS (Software, Make, Model, parameters, workflow),
# nunca em campos de texto livre digitados por humanos.
AMBIGUOUS_AI_TAGS = [
    'runway', 'pika', 'sora', 'kling', 'recraft', 'grok', 'xai',
    'gemini', 'imagen', 'parti', 'muse', 'flux',
]


def _build_scan_string(metadata: dict) -> str:
    """Concatena apenas campos técnicos/estruturais, excluindo texto livre do usuário."""
    parts = []
    for k, v in metadata.items():
        if str(k).lower() not in FREE_TEXT_FIELDS:
            parts.append(f"{k}: {v}")
    return " | ".join(parts).lower()


def _word_match(term: str, text: str) -> bool:
    """Casamento por palavra/frase inteira (evita 'lg' casando dentro de 'light')."""
    pattern = r'(?<![a-z0-9])' + re.escape(term) + r'(?![a-z0-9])'
    return re.search(pattern, text) is not None


def analyze_metadata(image_path: str) -> dict:
    """
    Analyzes image metadata to detect AI generation signatures or authentic camera origins.
    Checks EXIF, PNG tEXt chunks, IPTC/XMP markers, C2PA, and known AI generator tags.
    Returns: {'score': int, 'has_signal': bool, 'findings': [str], 'details': {'metadata': {key: value}}}
    """
    try:
        raw = {}
        with Image.open(image_path) as img:
            info = img.getexif()

            if info:
                for tag, value in info.items():
                    decoded = TAGS.get(tag, tag)
                    try:
                        raw[decoded] = str(value)[:SCAN_LIMIT]
                    except Exception:
                        raw[decoded] = '<unreadable>'

            # Check regular info dict (PNG tEXt chunks, XMP, etc.)
            for k, v in img.info.items():
                try:
                    raw[str(k)] = str(v)[:SCAN_LIMIT]
                except Exception:
                    raw[str(k)] = '<unreadable>'

        metadata = {k: v[:DISPLAY_LIMIT] for k, v in raw.items()}
        raw_lower_keys = {str(k).lower(): v for k, v in raw.items()}

        findings = []
        score = 50
        has_signal = False
        # Assinatura explícita de IA (gerador nomeado, parâmetros de geração ou
        # IPTC de mídia algorítmica). app.py usa como piso do score composto.
        explicit_ai = False

        # Photo editors
        editors = ['photoshop', 'gimp', 'lightroom', 'affinity', 'canva',
                   'snapseed', 'capture one', 'darktable', 'rawtherapee']

        # Camera/phone brands (mínimo de 4 caracteres para evitar colisão de substring,
        # ex: 'lg' casando dentro de 'light'/'background')
        camera_brands = ['canon', 'nikon', 'sony', 'fujifilm', 'olympus', 'panasonic',
                         'leica', 'pentax', 'hasselblad', 'apple', 'samsung', 'google',
                         'xiaomi', 'huawei', 'oppo', 'oneplus', 'motorola', 'realme', 'vivo']

        if not metadata:
            score = 50
            has_signal = False
            findings.append("Nenhum metadado presente (comum em mídias compartilhadas na web/redes sociais)")
        else:
            # meta_str_full: usado apenas para achar termos INEQUÍVOCOS (nomes compostos,
            # parâmetros com pontuação) que não geram falso positivo em texto livre.
            meta_str_full = str(raw).lower()
            # meta_str_technical: exclui campos de texto livre (descrições/legendas/autoria)
            # e é o único lugar onde termos AMBÍGUOS (palavras comuns) são buscados.
            meta_str_technical = _build_scan_string(raw)

            # 1. Check for explicit AI generator signatures
            found_ai = False
            for tag in UNAMBIGUOUS_AI_TAGS:
                if tag in meta_str_full:
                    score = 98
                    has_signal = True
                    explicit_ai = True
                    findings.append(f"Assinatura de gerador AI detectada nos metadados: '{tag}'")
                    found_ai = True
                    break

            if not found_ai:
                params = [t for t in GENERATION_PARAM_TOKENS if t in meta_str_full]
                if len(params) >= MIN_PARAM_TOKENS:
                    score = 96
                    has_signal = True
                    explicit_ai = True
                    findings.append(
                        "Parâmetros de geração de IA nos metadados: "
                        + ", ".join(t.rstrip(':') for t in params[:4])
                    )
                    found_ai = True

            if not found_ai:
                for tag in AMBIGUOUS_AI_TAGS:
                    if _word_match(tag, meta_str_technical):
                        score = 90
                        has_signal = True
                        findings.append(
                            f"Termo associado a gerador de IA encontrado em campo técnico: '{tag}'"
                        )
                        found_ai = True
                        break

            # 2. Check for AI prompt/workflow structures in PNG text chunks
            if not found_ai:
                prompt_keys = ['parameters', 'prompt', 'workflow', 'comment', 'description', 'usercomment']
                for key in prompt_keys:
                    if key in raw_lower_keys:
                        val = str(raw_lower_keys[key]).lower()
                        workflow_indicators = ['sampler', 'cfg', 'steps', 'seed', 'negative',
                                               'checkpoint', 'lora', 'scheduler', 'denoise']
                        matches = sum(1 for ind in workflow_indicators if ind in val)
                        if matches >= 3:
                            score = 95
                            has_signal = True
                            explicit_ai = True
                            findings.append(f"Parâmetros de geração de IA detectados no campo '{key}'")
                            found_ai = True
                            break

            # 3. Check C2PA / Content Credentials & IPTC AI markers
            if not found_ai:
                for marker in IPTC_AI_SOURCE_TYPES:
                    if marker in meta_str_full:
                        score = 92
                        has_signal = True
                        explicit_ai = True
                        findings.append(f"Marcador IPTC DigitalSourceType de mídia algorítmica: '{marker}'")
                        found_ai = True
                        break

            # 4. Check Camera EXIF if no AI markers found
            if not found_ai:
                has_camera_make = any(k in metadata for k in ['Make', 'make'])
                has_camera_model = any(k in metadata for k in ['Model', 'model'])
                has_datetime = any(k in metadata for k in ['DateTime', 'DateTimeOriginal', 'DateTimeDigitized'])
                has_exposure = any(k in metadata for k in ['ExposureTime', 'FNumber', 'ISOSpeedRatings',
                                                           'FocalLength', 'ExposureProgram', 'Software'])
                has_gps = any('gps' in str(k).lower() for k in metadata.keys())

                if has_camera_make and has_camera_model and (has_exposure or has_datetime):
                    score = 8
                    has_signal = True
                    findings.append("Metadados EXIF autênticos de câmera/sensor fotográfico detectados")

                    # Identify specific brand (busca em campos técnicos, por palavra inteira)
                    for brand in camera_brands:
                        if _word_match(brand, meta_str_technical):
                            score = 5
                            findings.append(f"Dispositivo de captura identificado: {brand.capitalize()}")
                            break

                    if has_gps:
                        score = max(score - 3, 2)
                        findings.append("Geolocalização GPS original presente (forte indício de captura física)")

                elif has_camera_make or has_camera_model:
                    score = 22
                    has_signal = True
                    findings.append("Metadados parciais de equipamento fotográfico encontrados")

                else:
                    # Generic metadata (e.g. dimensions, color profile) without camera or AI info
                    score = 50
                    has_signal = False
                    findings.append("Metadados técnicos padrão sem registros de câmera ou IA (neutro)")

                # Note photo editors if present (busca em campos técnicos, ex: tag Software)
                for editor in editors:
                    if editor in meta_str_technical:
                        findings.append(f"Software de edição identificado: {editor.capitalize()}")
                        break

        # C2PA tem precedência: é uma declaração assinada, não um campo de texto.
        c2pa_info = read_c2pa(image_path)
        if c2pa_info and not c2pa_info.get('error'):
            who = c2pa_info.get('generator') or c2pa_info.get('issuer') or 'emissor desconhecido'
            valid = (c2pa_info.get('validation_state') or '').lower()
            sig_note = '' if valid in ('valid', 'trusted') else (
                f" (assinatura não validada: {c2pa_info.get('validation_state')})")
            if c2pa_info['ai']:
                score = max(score, 97)
                has_signal = True
                explicit_ai = True
                findings.insert(0, f"Content Credentials (C2PA) declaram mídia gerada por IA — {who}{sig_note}")
            elif c2pa_info['capture'] and not explicit_ai:
                score = min(score, 5)
                has_signal = True
                findings.insert(0, f"Content Credentials (C2PA) declaram captura por câmera — {who}{sig_note}")
            else:
                findings.append(f"Content Credentials (C2PA) presentes, sem declaração de origem — {who}{sig_note}")

        return {
            'score': min(max(int(score), 0), 100),
            'has_signal': has_signal,
            'explicit_ai_signature': explicit_ai,
            'findings': findings if findings else ['Análise de metadados concluída'],
            'details': {'metadata': metadata, 'c2pa': c2pa_info}
        }

    except Exception as e:
        return {
            'score': 50,
            # 'failed' sinaliza ao app.py que este resultado NÃO é válido e deve
            # ser excluído do score composto, da concordância e do resumo.
            'failed': True,
            'has_signal': False,
            'explicit_ai_signature': False,
            'findings': [f"Erro na leitura de metadados: {str(e)}"],
            'details': {'metadata': {}}
        }