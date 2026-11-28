import os
import threading

from app import app, _run_config, warmup_models


def _should_preload(cfg):
    """
    Pré-carrega os modelos em segundo plano, salvo SPECTRA_PRELOAD=0.
    Com debug ligado, o reloader do Werkzeug roda este arquivo duas vezes
    (processo vigia + processo do servidor); só o do servidor carrega.
    """
    if os.environ.get('SPECTRA_PRELOAD', '1').strip().lower() in ('0', 'false', 'no'):
        return False
    return not cfg['debug'] or os.environ.get('WERKZEUG_RUN_MAIN') == 'true'


if __name__ == '__main__':
    cfg = _run_config()
    print("=" * 50)
    print("  SPECTRA — AI Image Forensic Analyzer")
    print(f"  Server running at http://{cfg['host']}:{cfg['port']}")
    if cfg['debug']:
        print("  Modo debug ATIVO (apenas local)")
    print("=" * 50)
    if _should_preload(cfg):
        threading.Thread(target=warmup_models, name='spectra-warmup', daemon=True).start()
    app.run(**cfg)
