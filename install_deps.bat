
@echo off
echo ============================================================
echo  Spectra — Instalando dependencias (PyTorch, Transformers, CLIP)
echo ============================================================
echo.

echo [1/2] Instalando pacotes...
python -m pip install -r requirements.txt

echo.
echo [2/2] Verificando instalacao...
python -c "import torch; print('[OK] torch:', torch.__version__)"
python -c "import transformers; print('[OK] transformers:', transformers.__version__)"
python -c "import open_clip; print('[OK] open_clip:', open_clip.__version__)"
python -c "import onnxruntime; print('[OK] onnxruntime:', onnxruntime.__version__)"
python -c "import sentence_transformers; print('[OK] sentence-transformers:', sentence_transformers.__version__)"
python -c "import c2pa; print('[OK] c2pa-python:', c2pa.sdk_version())"

echo.
echo ============================================================
echo  Instalacao concluida com sucesso!
echo.
echo  Inicie o servidor diretamente com:
echo    python main.py
echo ============================================================
pause
