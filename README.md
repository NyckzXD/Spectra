# Spectra

**Analisador de Imagens geradas por IA** — detecta se uma imagem foi gerada por inteligência artificial ou capturada por uma câmera física, combinando visão computacional profunda com modelo especialista pré-treinado (**Vision Transformer via Hugging Face**) e análise forense multi-espectral.

---

## Visão Geral

O Spectra é uma aplicação web que combina múltiplos analisadores forenses e neurais independentes para produzir uma pontuação de autenticidade composta para qualquer imagem enviada.

###  Detecção Neural 100% Pronta (Zero Treinamento Local)
O Spectra agora integra diretamente modelos de ponta da comunidade Hugging Face (como `umm-maybe/AI-image-detector`), pré-treinados em **centenas de milhares de imagens sintéticas** (Midjourney, Stable Diffusion, DALL-E, SDXL, Flux) e fotos reais.

**Você não precisa coletar datasets nem treinar modelos localmente**: ao iniciar o servidor e enviar uma imagem, os pesos são baixados automaticamente e a inferência é executada de forma instantânea.

---

## Arquitetura

```
spectra/
├── app.py                         # Aplicação Flask, pontuação composta, endpoints da API
├── main.py                        # Ponto de entrada (pré-carrega os modelos em segundo plano)
├── requirements.txt               # Instalação completa (core + torch/transformers/CLIP)
├── requirements-core.txt          # Servidor e analisadores forenses (versões exatas)
├── requirements-dev.txt           # Core + pytest + ruff (usado pelo CI)
├── calibrate.py                   # Mede AUC/limiares num dataset rotulado
├── build_clip_prototypes.py       # Gera os protótipos do CLIP a partir do dataset
├── test_accuracy.py               # Demonstração com imagens sintéticas (não é teste)
├── tests/                         # Testes automatizados (pytest)
├── analyzers/
│   ├── neural_analyzer.py         # Detector Neural Especialista (Hugging Face ViT)
│   ├── clip_analyzer.py           # Espaço latente multimodal (CLIP ViT-B/32)
│   ├── wavelet_analyzer.py        # Decomposição multi-escala DWT 2D
│   ├── metadata_analyzer.py       # EXIF, C2PA, tags de geradores de IA
│   ├── noise_analyzer.py          # Modelo de ruído de sensor Poisson-Gaussiano
│   ├── spectral_analyzer.py       # Análise no domínio de frequência de Fourier (FFT)
│   ├── statistical_analyzer.py    # Entropia de Shannon, Lei de Benford em gradientes
│   └── artifact_analyzer.py       # Nitidez de bordas, gradiente de profundidade de campo
├── static/                        # Frontend (HTML/CSS/JS)
└── dataset/                       # Amostras de referência
```

---

## Analisadores Forenses

| Analisador | Sinal examinado | Tipo de Análise |
|---|---|---|
| **Detector Neural (Hugging Face)** | Vision Transformer pré-treinado em centenas de milhares de imagens de IA | Deep Learning ViT |
| **CLIP** | Proximidade em espaço latente multimodal ViT-B/32 | Vision Transformer |
| **Wavelet (DWT)** | Kurtose e energia de coeficientes em múltiplas escalas | Frequência/Espacial |
| **Statistical** | Entropia de Shannon por canal, Lei de Benford em gradientes | Estatística |
| **Noise** | Correlação Poisson-Gaussiana, desvio-padrão do canal azul | Ruído de Sensor |
| **Metadata** | Campos EXIF de câmera, tags de geradores de IA, proveniência C2PA | Metadados |
| **Spectral** | Espectro de potência de Fourier, ajuste lei de potência 1/f, planura HF | Frequência (FFT) |
| **Artifacts** | Coeficiente de variação de nitidez de bordas, gradiente de bokeh | Óptica e Bordas |

---

## Como Instalar e Rodar

### 1. Instalar Dependências
```bash
pip install -r requirements.txt
```
*(ou execute o script `install_deps.bat` no Windows)*

Sem `torch`, `transformers` e `open-clip-torch`, o app funciona só com os analisadores forenses, de baixa confiabilidade. A interface avisa, e `GET /api/health` responde `"status": "degraded"`. Para instalar só o essencial: `pip install -r requirements-core.txt`.

### 2. Iniciar o Servidor
```bash
python main.py
```

Por padrão o servidor escuta apenas em `127.0.0.1` e **sem** modo debug. Configuração por variáveis de ambiente:

| Variável | Padrão | Uso |
|---|---|---|
| `SPECTRA_DEBUG` | `0` | `1` ativa o debug do Flask (só funciona com host local) |
| `SPECTRA_HOST` | `127.0.0.1` | `0.0.0.0` expõe na rede local (debug é desligado automaticamente) |
| `SPECTRA_PORT` | `5000` | Porta do servidor |
| `SPECTRA_MAX_MEGAPIXELS` | `50` | Maior imagem aceita (acima disso o upload é recusado) |
| `SPECTRA_PRELOAD` | `1` | `0` desliga o pré-carregamento dos modelos no startup |

Uploads têm limite de 32 MB e 50 megapixels.

```bat
set SPECTRA_DEBUG=1
python main.py
```

> Os analisadores **Spectral** e **Artifacts** estão em modo informativo (peso 0 no score final): suas regras antigas não separavam fotos reais de imagens de IA no dataset de calibração. Eles continuam exibindo métricas e só sinalizam anomalias extremas.

Acesse no navegador: `http://localhost:5000`
Faça o upload ou cole (`Ctrl+V`) qualquer imagem para obter a análise completa!

### 3. Testes

```bash
pip install -r requirements-dev.txt
python -m pytest -q
python -m ruff check .
```

Os testes não precisam de `torch`: o detector neural e o CLIP são substituídos por stubs. O GitHub Actions roda os mesmos comandos em cada push e pull request (`.github/workflows/tests.yml`).

### 4. Calibração

```bash
python calibrate.py --real-dir dataset/Real --ai-dir dataset/AI --output-dir resultados
python calibrate.py --real-dir dataset/Real --ai-dir dataset/AI --normalize auto --output-dir resultados/normalizado
```

O relatório começa mostrando se formato, resolução ou tamanho do arquivo separam as classes sozinhos. Nesse caso os limiares sugeridos medem o dataset, não a origem da imagem. A opção `--normalize auto` deixa todas as imagens no mesmo tamanho e formato antes de analisar.
