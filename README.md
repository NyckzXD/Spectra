# Spectra

**Analisador de Imagens geradas por IA** — estima se uma imagem foi gerada por inteligência artificial ou capturada por uma câmera, usando dois detectores abertos treinados em geradores de 2025–26 (GPTTrace v7 e Smaug), leitura de metadados e Content Credentials (C2PA), e métricas forenses exibidas como informação complementar.

> **O resultado é um indício estatístico, não uma prova.** Detectores abertos erram, principalmente com geradores lançados depois do treino deles e com imagens editadas, recortadas ou recomprimidas. Não use o Spectra para acusar alguém.

---

## Como o score é calculado

| Componente | Entra no score? | Por quê |
|---|---|---|
| **Detector neural** — média de GPTTrace v7 e Smaug | **Sim** (define o score) | AUC 0,986 em imagens de 2026 (abaixo) |
| **Content Credentials (C2PA)** declarando mídia de IA | Score mínimo de 97 | Manifesto assinado pelo gerador (OpenAI, Adobe, Google…) |
| **Content Credentials (C2PA)** declarando captura por câmera | Puxa para 5 com peso 0,3 | Assinado pelo fabricante da câmera ou do celular |
| **Metadados** — assinatura explícita de IA (gerador, parâmetros, IPTC) | Piso de 85 | Quase ninguém forja uma assinatura de IA |
| **Metadados** — EXIF de câmera ou termo de IA ambíguo | Peso 0,3 | Não medido (os conjuntos de teste não têm EXIF) |
| CLIP | Não (informativo) | AUC 0,82, mas não melhorou o neural |
| Noise, Statistical, Wavelet, Spectral, Artifacts | Não (informativos) | AUC entre 0,37 e 0,57: igual ou pior que o acaso |

Sem o detector neural o app **não emite veredito** (responde "Inconclusivo"): o que sobra não separa foto real de IA.

### Modelos do detector neural

| Modelo | Base | Licença |
|---|---|---|
| [`nakas/gpttrace-img-v7`](https://huggingface.co/nakas/gpttrace-img-v7) | PE-Core-L, 448 px, 2 recortes (ONNX) | **CC BY-SA 4.0** (atribuição; derivados na mesma licença) |
| [`abacusai/Smaug-AI-Image-Detector`](https://huggingface.co/abacusai/Smaug-AI-Image-Detector) | EmbeddingGemma 2, 3 recortes de 528 px | Apache-2.0 (base sujeita aos termos do Gemma) |

**Cada modelo usa o limiar publicado pelos próprios autores** (GPTTrace: logit 0 após o offset 1,6993, ~3% de falso positivo segundo o autor; Smaug: probabilidade 0,5). Nenhum limiar foi ajustado em dados do Spectra. A probabilidade de cada modelo vira um score de 0 a 100 em que o limiar do autor fica em 50, e o score final é a média dos dois. Quando os dois discordam, a confiança é marcada como **Baixa**.

Os pesos ficam fixados numa revisão específica do Hugging Face e são lidos só em ONNX ou safetensors. Na primeira execução são baixados cerca de 1,5 GB. No CPU cada imagem leva ~11 s (GPTTrace ~5 s, Smaug ~6 s); com GPU, bem menos. Para usar um só modelo: `set SPECTRA_NEURAL_MODELS=nakas/gpttrace-img-v7`. Os três modelos da versão anterior continuam disponíveis pelo mesmo mecanismo (`haywoodsloan/ai-image-detector-deploy`, `buildborderless/CommunityForensics-DeepfakeDet-ViT`, `Smogy/SMOGY-Ai-images-detector`) com seus limiares calibrados.

### Quanto ele acerta (medido)

Sem limiar ajustado: todos os números abaixo usam o corte em 50 (o limiar dos autores).

**Imagens de 2026** — 150 fotos reais e 150 imagens de IA da configuração "reddit" do [OpenFake](https://huggingface.co/datasets/ComplexDataLab/OpenFake) (postagens de 2026 com geradores variados):

| | Novo: GPTTrace + Smaug | Só GPTTrace | Anterior: 3 modelos |
|---|---|---|---|
| AUC | **0,986** | 0,985 | 0,879 |
| Fotos reais acusadas de IA | **2 de 150 (1,3%)** | 9 (6,0%) | 8 (5,3%) |
| Imagens de IA detectadas | 64% | **94,7%** | 62,7% |

**Geradores de 2022–24** — 60 fotos reais e 60 imagens de Midjourney, DALL-E e Stable Diffusion do [`julienlucas/midjourney-dalle-sd-dataset`](https://huggingface.co/datasets/julienlucas/midjourney-dalle-sd-dataset):

| | Novo: GPTTrace + Smaug | Só GPTTrace | Anterior: 3 modelos |
|---|---|---|---|
| AUC | **0,997** | 1,000 | 0,986 |
| Fotos reais acusadas de IA | **1 de 60 (1,7%)** | 5 (8,3%) | 2 (3,3%) |
| Imagens de IA detectadas | 93,3% | **100%** | 86,7% |

Como ler:

- **A média é conservadora.** Ela quase nunca acusa uma foto real, mas no OpenFake deixou 37 de 150 imagens de IA na faixa "Tende a real" (26–40) e 18 em "Inconclusivo". Uma imagem que não aparece como IA **não** está provada real.
- **Quando os dois modelos concordam, o erro é baixo** (3% no OpenFake, 0% no julienlucas). Quando discordam, a confiança fica Baixa e o erro passa de 35%.
- **Possível contaminação:** o GPTTrace usou amostras do OpenFake na sua suíte interna de seleção de modelos, e o Smaug pode ter sido treinado com o OpenFake. Os números do OpenFake podem estar otimistas. O julienlucas não faz parte do treino declarado de nenhum dos dois.
- Os conjuntos são pequenos (300 e 120 imagens): diferenças de 1 a 2 pontos são ruído.

### Content Credentials (C2PA)

Imagens do ChatGPT/DALL-E, Adobe Firefly, Google, Microsoft e de câmeras e celulares recentes podem trazer um manifesto C2PA assinado. O Spectra lê o manifesto com [`c2pa-python`](https://github.com/contentauth/c2pa-python):

- `digitalSourceType` igual a `trainedAlgorithmicMedia` ou `compositeWithTrainedAlgorithmicMedia` → mídia de IA declarada (score mínimo de 97).
- `digitalCapture` ou `computationalCapture` → captura por câmera.
- `algorithmicMedia` (gráfico gerado por código, sem IA) **não** conta como IA.

A leitura é feita sem acesso à rede: manifestos remotos e consultas OCSP ficam desligados. Redes sociais costumam apagar o manifesto, então a ausência dele não diz nada.

---

## Arquitetura

```
spectra/
├── app.py                         # Aplicação Flask, pontuação composta, endpoints da API
├── main.py                        # Ponto de entrada (pré-carrega os modelos em segundo plano)
├── requirements.txt               # Instalação completa (core + torch/transformers/onnxruntime/CLIP)
├── requirements-core.txt          # Servidor e analisadores forenses (versões exatas)
├── requirements-dev.txt           # Core + pytest + ruff (usado pelo CI)
├── calibrate.py                   # Mede AUC/limiares num dataset rotulado
├── build_clip_prototypes.py       # Gera os protótipos do CLIP a partir do dataset
├── test_accuracy.py               # Demonstração com imagens sintéticas (não é teste)
├── tests/                         # Testes automatizados (pytest)
├── analyzers/
│   ├── neural_analyzer.py         # Detector neural: GPTTrace v7 (ONNX) + Smaug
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
| **Detector Neural** | Média de GPTTrace v7 e Smaug, com os limiares dos autores | Sim | 0,986 (OpenFake) / 0,997 (julienlucas) |
| **Metadata** | Content Credentials (C2PA), EXIF de câmera, nomes de geradores de IA, parâmetros de geração, IPTC DigitalSourceType | Só com sinal | — |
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

Sem `torch`, `transformers`, `onnxruntime`, `sentence-transformers` e `open-clip-torch`, o app funciona só com os analisadores forenses, de baixa confiabilidade. A interface avisa, e `GET /api/health` responde `"status": "degraded"`. Para instalar só o essencial: `pip install -r requirements-core.txt`.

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

Os testes não precisam de `torch`: o detector neural e o CLIP são substituídos por stubs. Os testes de C2PA são pulados se `c2pa-python` não estiver instalado. O GitHub Actions roda os mesmos comandos em cada push e pull request (`.github/workflows/tests.yml`).

### 4. Calibração

```bash
python calibrate.py --real-dir dataset/Real --ai-dir dataset/AI --output-dir resultados
python calibrate.py --real-dir dataset/Real --ai-dir dataset/AI --normalize auto --output-dir resultados/normalizado
```

O relatório começa mostrando se formato, resolução ou tamanho do arquivo separam as classes sozinhos. Nesse caso os limiares sugeridos medem o dataset, não a origem da imagem. A opção `--normalize auto` deixa todas as imagens no mesmo tamanho e formato antes de analisar.
