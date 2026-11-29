# Spectra

**Analisador de Imagens geradas por IA** — estima se uma imagem foi gerada por inteligência artificial ou capturada por uma câmera, usando três classificadores pré-treinados do Hugging Face, leitura de metadados e métricas forenses exibidas como informação complementar.

> **O resultado é um indício estatístico, não uma prova.** Detectores abertos erram, principalmente com geradores recentes (Flux, Midjourney v7, GPT-image) e com imagens editadas, recortadas ou recomprimidas. Não use o Spectra para acusar alguém.

---

## Como o score é calculado

| Componente | Entra no score? | Por quê |
|---|---|---|
| **Detector neural** — média de 3 modelos | **Sim** (define o score) | AUC 0,974 na validação |
| **Metadados** — assinatura explícita de IA (gerador, parâmetros, IPTC) | Piso de 85 | Quase ninguém forja uma assinatura de IA |
| **Metadados** — EXIF de câmera ou termo de IA ambíguo | Peso 0,3 | Não medido (os conjuntos de teste não têm EXIF) |
| CLIP | Não (informativo) | AUC 0,82, mas não melhorou o neural |
| Noise, Statistical, Wavelet, Spectral, Artifacts | Não (informativos) | AUC entre 0,37 e 0,57: igual ou pior que o acaso |

Sem o detector neural o app **não emite veredito** (responde "Inconclusivo"): o que sobra não separa foto real de IA.

### Modelos do detector neural

| Modelo | Arquitetura | Licença |
|---|---|---|
| [`haywoodsloan/ai-image-detector-deploy`](https://huggingface.co/haywoodsloan/ai-image-detector-deploy) | SwinV2 | Apache-2.0 |
| [`buildborderless/CommunityForensics-DeepfakeDet-ViT`](https://huggingface.co/buildborderless/CommunityForensics-DeepfakeDet-ViT) | ViT-Small ([Community Forensics, CVPR 2025](https://huggingface.co/papers/2411.04125)) | MIT |
| [`Smogy/SMOGY-Ai-images-detector`](https://huggingface.co/Smogy/SMOGY-Ai-images-detector) | Swin | **CC BY-NC 4.0 (uso não comercial)** |

Para uso comercial, remova o Smogy: `set SPECTRA_NEURAL_MODELS=haywoodsloan/ai-image-detector-deploy,buildborderless/CommunityForensics-DeepfakeDet-ViT`. Só pesos em safetensors são carregados. Na primeira execução são baixados cerca de 800 MB de pesos.

### Quanto ele acerta (medido)

Avaliação em fotos reais vs imagens de Midjourney, DALL-E e Stable Diffusion do [`julienlucas/midjourney-dalle-sd-dataset`](https://huggingface.co/datasets/julienlucas/midjourney-dalle-sd-dataset): os modelos e limiares foram escolhidos em 300 imagens e conferidos em outras **700, que não participaram de nenhuma escolha**.

| | Validação (700) |
|---|---|
| AUC | 0,974 |
| Acerto (corte em 50) | 91,7% |
| Fotos reais classificadas como "Suspeito" ou "IA" | 7 de 350 (2%) |
| Imagens de IA classificadas como "Provavelmente real" | 22 de 350 (6%) |
| Erro quando a confiança é **alta** / **baixa** | 3% / 19% |

A versão anterior (modelos `Organika/sdxl-detector` + `umm-maybe/AI-image-detector` e heurísticas com peso) tinha AUC 0,80 e 71% de acerto no conjunto de ajuste. **Esses números valem para geradores de 2022–2024.** Para Flux, Midjourney v7, GPT-image e Gemini o desempenho é desconhecido e provavelmente bem pior; meça com imagens suas usando `calibrate.py`.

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
│   ├── neural_analyzer.py         # Detector neural: média calibrada de 3 modelos HF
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

## Analisadores

| Analisador | Sinal examinado | No score | AUC na validação |
|---|---|---|---|
| **Detector Neural** | Média de 3 classificadores pré-treinados (SwinV2, ViT Community Forensics, Swin) | Sim | 0,974 |
| **Metadata** | EXIF de câmera, nomes de geradores de IA, parâmetros de geração, IPTC DigitalSourceType | Só com sinal | — |
| **CLIP** | Distância a protótipos de real/IA no espaço do CLIP ViT-B/32 | Não | 0,82 |
| **Statistical** | Entropia por canal, Lei de Benford nos gradientes, saturação, GLCM | Não | 0,57 |
| **Noise** | Ruído Poisson-Gaussiano, correlação de ruído entre canais | Não | 0,45 |
| **Wavelet** | Kurtose e energia do detalhe em várias escalas | Não | 0,37 |
| **Spectral** | Espectro de Fourier, ajuste da lei 1/f | Não | 0,50 |
| **Artifacts** | Variação de nitidez das bordas, contraste entre regiões | Não | 0,49 |

Os analisadores fora do score continuam nos cards, marcados como informativos. AUC abaixo de 0,5 significa que a regra aponta para o lado errado.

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
