document.addEventListener('DOMContentLoaded', () => {
    // --- Segurança: escapa qualquer dado vindo do servidor antes de ir para innerHTML ---
    // Nome do arquivo, metadados EXIF/PNG e findings são controlados por quem envia a imagem.
    function escapeHtml(value) {
        return String(value ?? '')
            .replace(/&/g, '&amp;')
            .replace(/</g, '&lt;')
            .replace(/>/g, '&gt;')
            .replace(/"/g, '&quot;')
            .replace(/'/g, '&#39;');
    }

    function safeNumber(value, fallback = 0) {
        const n = Number(value);
        return Number.isFinite(n) ? n : fallback;
    }

    function prefersReducedMotion() {
        return window.matchMedia('(prefers-reduced-motion: reduce)').matches;
    }

    // --- Números no formato pt-BR (vírgula decimal) ---
    const LOCALE = 'pt-BR';
    const numberFormats = {};
    function formatNumber(value, maxDigits = 3, minDigits = 0) {
        const key = `${minDigits}-${maxDigits}`;
        if (!numberFormats[key]) {
            numberFormats[key] = new Intl.NumberFormat(LOCALE, {
                minimumFractionDigits: minDigits,
                maximumFractionDigits: maxDigits
            });
        }
        return numberFormats[key].format(value);
    }

    const percentFormat = new Intl.NumberFormat(LOCALE, {
        style: 'percent', minimumFractionDigits: 1, maximumFractionDigits: 1
    });

    function formatFileSize(bytes) {
        if (bytes < 1024) return `${formatNumber(bytes, 0)} B`;
        if (bytes < 1024 * 1024) return `${formatNumber(bytes / 1024, 1, 1)} KB`;
        return `${formatNumber(bytes / (1024 * 1024), 2, 2)} MB`;
    }

    // --- Ícones (SVG decorativos, herdam a cor do texto) ---
    function svgIcon(paths, size = 18) {
        return `<svg xmlns="http://www.w3.org/2000/svg" width="${size}" height="${size}" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true" focusable="false">${paths}</svg>`;
    }

    const ICONS = {
        metadata: '<path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z"/><polyline points="14 2 14 8 20 8"/><line x1="16" y1="13" x2="8" y2="13"/><line x1="16" y1="17" x2="8" y2="17"/>',
        neural: '<rect x="4" y="4" width="16" height="16" rx="2"/><rect x="9" y="9" width="6" height="6"/><path d="M9 1v3M15 1v3M9 20v3M15 20v3M20 9h3M20 14h3M1 9h3M1 14h3"/>',
        clip: '<polygon points="12 2 2 7 12 12 22 7 12 2"/><polyline points="2 17 12 22 22 17"/><polyline points="2 12 12 17 22 12"/>',
        wavelet: '<path d="M2 12c1.5-3 3.5-3 5 0s3.5 3 5 0 3.5-3 5 0 3.5 3 5 0"/>',
        spectral: '<line x1="4" y1="20" x2="4" y2="14"/><line x1="9" y1="20" x2="9" y2="6"/><line x1="14" y1="20" x2="14" y2="10"/><line x1="19" y1="20" x2="19" y2="3"/>',
        noise: '<circle cx="5" cy="5" r="1"/><circle cx="12" cy="7" r="1"/><circle cx="19" cy="5" r="1"/><circle cx="8" cy="12" r="1"/><circle cx="16" cy="13" r="1"/><circle cx="5" cy="19" r="1"/><circle cx="12" cy="18" r="1"/><circle cx="19" cy="19" r="1"/>',
        statistical: '<path d="M21.21 15.89A10 10 0 1 1 8 2.83"/><path d="M22 12A10 10 0 0 0 12 2v10z"/>',
        artifacts: '<circle cx="12" cy="12" r="9"/><line x1="22" y1="12" x2="18" y2="12"/><line x1="6" y1="12" x2="2" y2="12"/><line x1="12" y1="6" x2="12" y2="2"/><line x1="12" y1="22" x2="12" y2="18"/>',
        alert: '<path d="M10.29 3.86 1.82 18a2 2 0 0 0 1.71 3h16.94a2 2 0 0 0 1.71-3L13.71 3.86a2 2 0 0 0-3.42 0z"/><line x1="12" y1="9" x2="12" y2="13"/><line x1="12" y1="17" x2="12.01" y2="17"/>',
        check: '<path d="M22 11.08V12a10 10 0 1 1-5.93-9.14"/><polyline points="22 4 12 14.01 9 11.01"/>',
        split: '<circle cx="12" cy="12" r="10"/><line x1="12" y1="8" x2="12" y2="12"/><line x1="12" y1="16" x2="12.01" y2="16"/>',
        minus: '<circle cx="12" cy="12" r="10"/><line x1="8" y1="12" x2="16" y2="12"/>',
        expand: '<polyline points="15 3 21 3 21 9"/><polyline points="9 21 3 21 3 15"/><line x1="21" y1="3" x2="14" y2="10"/><line x1="3" y1="21" x2="10" y2="14"/>'
    };

    // --- Rótulos das métricas técnicas (as chaves vêm do backend em inglês) ---
    const METRIC_LABELS = {
        ai_prob: 'Probabilidade de IA',
        real_prob: 'Probabilidade de foto real',
        anomalous_peaks: 'Picos anômalos',
        avg_autocorrelation: 'Autocorrelação média',
        avg_channel_correlation: 'Correlação média entre canais',
        avg_detail_channel_corr: 'Correlação média do detalhe entre canais',
        avg_entropy: 'Entropia média',
        avg_noise_std: 'Desvio-padrão médio do ruído',
        benford_correlation: 'Correlação com a lei de Benford',
        benford_deviation: 'Desvio da lei de Benford',
        channel_correlation_gb: 'Correlação G–B',
        channel_correlation_rb: 'Correlação R–B',
        channel_correlation_rg: 'Correlação R–G',
        detail_corr_gb: 'Correlação do detalhe G–B',
        detail_corr_rb: 'Correlação do detalhe R–B',
        detail_corr_rg: 'Correlação do detalhe R–G',
        edge_orientation_entropy: 'Entropia da orientação das bordas',
        edge_sharpness_cv: 'Variação da nitidez das bordas (CV)',
        edge_sharpness_skew: 'Assimetria da nitidez das bordas',
        energy_coarse: 'Energia na escala grossa',
        energy_fine: 'Energia na escala fina',
        energy_medium: 'Energia na escala média',
        energy_ratio_fine_medium: 'Razão de energia fina/média',
        energy_ratio_medium_coarse: 'Razão de energia média/grossa',
        fine_detail_tail_ratio: 'Cauda do detalhe fino',
        glcm_contrast: 'Contraste (GLCM)',
        glcm_energy: 'Energia (GLCM)',
        glcm_homogeneity: 'Homogeneidade (GLCM)',
        hf_lf_energy_ratio: 'Razão de energia alta/baixa frequência',
        hf_spectral_flatness: 'Planura espectral em alta frequência',
        is_jpeg_source: 'Origem JPEG',
        jpeg_grid_ratio: 'Intensidade da grade JPEG',
        kurtosis_coarse: 'Curtose na escala grossa',
        kurtosis_fine: 'Curtose na escala fina',
        kurtosis_medium: 'Curtose na escala média',
        motores_apontando_ia: 'Motores apontando IA',
        n_ai: 'Motores apontando IA',
        n_real: 'Motores apontando foto real',
        orientation_coherence: 'Coerência de orientação',
        peak_strength: 'Força dos picos',
        poisson_correlation: 'Correlação de Poisson',
        power_law_fit_r2: 'Ajuste à lei de potência (R²)',
        sat_mean: 'Saturação média',
        sat_p90: 'Saturação (percentil 90)',
        sat_std: 'Desvio da saturação',
        sim_to_ai: 'Similaridade com imagens de IA',
        sim_to_real: 'Similaridade com fotos reais',
        similarity_diff: 'Diferença de similaridade',
        spatial_detail_cv: 'Variação espacial do detalhe (CV)',
        spectral_slope_alpha: 'Inclinação espectral (α)',
        texture_cv: 'Variação da textura (CV)',
        texture_variance: 'Variância da textura'
    };

    // Chave desconhecida: só troca "_" por espaço e põe a primeira letra em maiúscula.
    function metricLabel(key) {
        if (METRIC_LABELS[key]) return METRIC_LABELS[key];
        const text = String(key).replace(/_/g, ' ').trim();
        return text.charAt(0).toUpperCase() + text.slice(1);
    }

    // --- DOM References ---
    const $ = (id) => document.getElementById(id);
    const dropZone = $('dropZone');
    const fileInput = $('fileInput');
    const selectFileBtn = $('selectFileBtn');
    const uploadError = $('uploadError');
    const pasteShortcut = $('pasteShortcut');
    const analyzeBtn = $('analyzeBtn');
    const cancelBtn = $('cancelBtn');
    const cancelAnalysisBtn = $('cancelAnalysisBtn');
    const retryBtn = $('retryBtn');
    const errorBackBtn = $('errorBackBtn');
    const resetBtn = $('resetBtn');
    const resetBtnBottom = $('resetBtnBottom');
    const downloadReportBtn = $('downloadReportBtn');
    const themeToggleBtn = $('themeToggleBtn');
    const themeColorMeta = $('themeColorMeta');
    const loadingTitle = $('loadingTitle');
    const loadingElapsed = $('loadingElapsed');
    const loadingHint = $('loadingHint');
    const errorTitle = $('errorTitle');
    const scoreGauge = $('scoreGauge');
    const scoreScale = $('scoreScale');
    const lightbox = $('lightbox');
    const lightboxImg = $('lightboxImg');
    const lightboxClose = $('lightboxClose');
    const loadingImg = $('loadingImg');
    const loadingFileName = $('loadingFileName');
    const errorSpecimen = $('errorSpecimen');
    const errorImg = $('errorImg');

    const uploadSection = $('uploadSection');
    const loadingSection = $('loadingSection');
    const resultsSection = $('resultsSection');
    const errorSection = $('errorSection');

    const uploadContent = $('uploadContent');
    const uploadPreview = $('uploadPreview');
    const uploadPreviewImg = $('uploadPreviewImg');
    const previewFileName = $('previewFileName');
    const previewFileSize = $('previewFileSize');

    const imagePreview = $('imagePreview');
    const imageInfo = $('imageInfo');
    const resultsFileName = $('resultsFileName');
    const verdictBanner = $('verdictBanner');
    const verdictSummary = $('verdictSummary');
    const confidenceBadge = $('confidenceBadge');
    const confidenceText = $('confidenceText');
    const keyFindingsList = $('keyFindingsList');
    const keyFindingsSection = $('keyFindingsSection');
    const analysisGrid = $('analysisGrid');
    const processingTime = $('processingTime');
    const errorMessage = $('errorMessage');

    let selectedFile = null;
    let previewUrl = null;
    let lastScore = null;
    let lastReport = null;

    // Atalho de colar de acordo com o sistema
    if (/Mac|iPhone|iPad/.test(navigator.platform || navigator.userAgent)) {
        pasteShortcut.textContent = '⌘V';
    }

    // --- Theme Management ---
    function applyTheme(theme, { persist = false } = {}) {
        document.documentElement.setAttribute('data-theme', theme);
        themeToggleBtn.setAttribute('aria-pressed', String(theme === 'dark'));
        const barColor = getComputedStyle(document.documentElement).getPropertyValue('--bg-white').trim();
        if (barColor) themeColorMeta.setAttribute('content', barColor);
        if (persist) {
            try {
                localStorage.setItem('spectra-theme', theme);
            } catch (e) {}
        }

        // Redesenha o medidor com as cores do tema
        if (lastScore !== null && !resultsSection.classList.contains('hidden')) {
            drawScoreGauge(lastScore, false);
        }
    }

    themeToggleBtn.addEventListener('click', () => {
        const current = document.documentElement.getAttribute('data-theme');
        applyTheme(current === 'dark' ? 'light' : 'dark', { persist: true });
    });

    // Sem escolha salva, o site acompanha o tema do sistema (sem gravar nada).
    try {
        window.matchMedia('(prefers-color-scheme: dark)').addEventListener('change', (e) => {
            if (!localStorage.getItem('spectra-theme')) {
                applyTheme(e.matches ? 'dark' : 'light');
            }
        });
    } catch (e) {}

    applyTheme(document.documentElement.getAttribute('data-theme') || 'light');

    // Troca a tela visível e leva o foco junto, para teclado e leitor de tela.
    function showSection(section, focusTarget) {
        [uploadSection, loadingSection, resultsSection, errorSection].forEach(s => {
            s.classList.add('hidden');
        });
        section.classList.remove('hidden');
        if (focusTarget) focusTarget.focus();
    }

    // Mesmas faixas de get_verdict (app.py): 0–25 real, 26–40 tendência real,
    // 41–59 inconclusivo, 60–74 suspeito, 75–100 IA.
    function getBandForScore(score) {
        if (score <= 25) return 'real';
        if (score <= 40) return 'lean-real';
        if (score <= 59) return 'inconclusive';
        if (score <= 74) return 'suspect';
        return 'ai';
    }

    // Cores das faixas vêm do CSS (--band-*), com variante legível para texto (--band-*-text).
    function bandVar(score, kind = 'fill') {
        const band = getBandForScore(score);
        return kind === 'text' ? `var(--band-${band}-text)` : `var(--band-${band})`;
    }

    function resolveBandColor(score, kind = 'fill') {
        const band = getBandForScore(score);
        const name = kind === 'text' ? `--band-${band}-text` : `--band-${band}`;
        return getComputedStyle(document.documentElement).getPropertyValue(name).trim() || '#64748B';
    }

    // Igual a MAX_CONTENT_LENGTH do servidor.
    const MAX_UPLOAD_BYTES = 32 * 1024 * 1024;
    // A primeira análise pode esperar o carregamento dos modelos.
    const ANALYZE_TIMEOUT_MS = 180000;
    // Mesma lista de ALLOWED_EXTENSIONS do servidor.
    const ALLOWED_TYPES = ['image/png', 'image/jpeg', 'image/webp', 'image/bmp', 'image/tiff'];
    const ALLOWED_EXTENSIONS = /\.(png|jpe?g|webp|bmp|tiff?)$/i;

    // --- File Selection & Preview ---
    function setPreviewUrl(file) {
        if (previewUrl) URL.revokeObjectURL(previewUrl);
        previewUrl = file ? URL.createObjectURL(file) : null;
        return previewUrl;
    }

    function showPreview(file) {
        selectedFile = file;

        // Object URL em vez de base64: não copia o arquivo inteiro para a memória como texto.
        const url = setPreviewUrl(file);
        uploadPreviewImg.src = url;
        imagePreview.src = url;
        loadingImg.src = url;
        errorImg.src = url;

        previewFileName.textContent = file.name;
        loadingFileName.textContent = file.name;
        previewFileSize.textContent = formatFileSize(file.size);

        uploadContent.classList.add('hidden');
        uploadPreview.classList.remove('hidden');
        // O botão que abriu o seletor sumiu: o foco vai para a próxima ação.
        analyzeBtn.focus();
    }

    function resetUpload() {
        selectedFile = null;
        fileInput.value = '';
        clearUploadError();
        uploadContent.classList.remove('hidden');
        uploadPreview.classList.add('hidden');
        [uploadPreviewImg, imagePreview, loadingImg, errorImg].forEach(img => img.removeAttribute('src'));
        setPreviewUrl(null);
    }

    // Erro de validação aparece dentro do card de upload, sem trocar de tela.
    function showUploadError(message) {
        uploadError.textContent = message;
    }

    function clearUploadError() {
        uploadError.textContent = '';
    }

    function handleFile(file) {
        if (!file) return;
        const allowed = ALLOWED_TYPES.includes(file.type) || (!file.type && ALLOWED_EXTENSIONS.test(file.name));
        if (!allowed) {
            showUploadError('Esse formato não é aceito. Envie um PNG, JPEG, WebP, BMP ou TIFF.');
            return;
        }

        if (file.size > MAX_UPLOAD_BYTES) {
            showUploadError(`A imagem tem ${formatFileSize(file.size)} e passa do limite de ${MAX_UPLOAD_BYTES / (1024 * 1024)} MB. Envie um arquivo menor.`);
            return;
        }

        clearUploadError();
        showPreview(file);
    }

    function backToUpload({ fromHistory = false } = {}) {
        resetUpload();
        lastReport = null;
        lastScore = null;
        // Pelo Voltar do navegador o resultado fica guardado: o Avançar o traz de volta
        if (!fromHistory) {
            clearStoredReport();
            if (location.hash === RESULT_HASH) {
                history.replaceState(null, '', location.pathname + location.search);
            }
        }
        showSection(uploadSection, selectFileBtn);
    }

    // --- Event Listeners ---
    // Clique em qualquer ponto do card abre o seletor (atalho para mouse);
    // o botão "Selecionar imagem" é o caminho acessível por teclado.
    dropZone.addEventListener('click', (e) => {
        if (e.target.closest('button')) return;
        if (!uploadPreview.classList.contains('hidden')) return;
        fileInput.click();
    });

    selectFileBtn.addEventListener('click', (e) => {
        e.stopPropagation();
        fileInput.click();
    });

    fileInput.addEventListener('change', (e) => {
        if (e.target.files.length) {
            handleFile(e.target.files[0]);
        }
    });

    // Drag & Drop
    dropZone.addEventListener('dragover', (e) => {
        e.preventDefault();
        e.stopPropagation();
        dropZone.classList.add('dragover');
    });

    dropZone.addEventListener('dragleave', (e) => {
        e.preventDefault();
        e.stopPropagation();
        // Passar sobre um filho também dispara dragleave: só sai de fato ao deixar o card.
        if (dropZone.contains(e.relatedTarget)) return;
        dropZone.classList.remove('dragover');
    });

    dropZone.addEventListener('drop', (e) => {
        e.preventDefault();
        e.stopPropagation();
        dropZone.classList.remove('dragover');
        if (e.dataTransfer.files.length) {
            handleFile(e.dataTransfer.files[0]);
        }
    });

    // Soltar fora do card não pode abrir a imagem no lugar da página.
    // Com a tela de upload visível, a página inteira aceita o arquivo.
    document.addEventListener('dragover', (e) => {
        e.preventDefault();
        if (e.dataTransfer) {
            e.dataTransfer.dropEffect = uploadSection.classList.contains('hidden') ? 'none' : 'copy';
        }
    });

    document.addEventListener('drop', (e) => {
        e.preventDefault();
        if (uploadSection.classList.contains('hidden')) return;
        if (e.dataTransfer?.files.length) {
            handleFile(e.dataTransfer.files[0]);
        }
    });

    // Clipboard paste (Ctrl+V)
    document.addEventListener('paste', (e) => {
        if (uploadSection.classList.contains('hidden')) return;

        const items = e.clipboardData?.items;
        if (!items) return;

        for (const item of items) {
            if (item.type.startsWith('image/')) {
                const file = item.getAsFile();
                if (file) {
                    handleFile(file);
                    e.preventDefault();
                    break;
                }
            }
        }
    });

    analyzeBtn.addEventListener('click', (e) => {
        e.stopPropagation();
        if (selectedFile) analyzeImage(selectedFile);
    });

    cancelBtn.addEventListener('click', (e) => {
        e.stopPropagation();
        resetUpload();
        selectFileBtn.focus();
    });

    // Erro temporário (rede, tempo, servidor): repete com o mesmo arquivo.
    retryBtn.addEventListener('click', () => {
        if (selectedFile) analyzeImage(selectedFile);
        else backToUpload();
    });

    errorBackBtn.addEventListener('click', () => backToUpload());
    resetBtn.addEventListener('click', () => backToUpload());
    resetBtnBottom.addEventListener('click', () => backToUpload());

    // Cancela a análise em andamento: volta para a prévia com o mesmo arquivo.
    cancelAnalysisBtn.addEventListener('click', () => {
        if (!activeAnalysis) return;
        activeAnalysis.cancelled = true;
        activeAnalysis.controller.abort();
        activeAnalysis = null;
        stopLoadingFeedback();
        showSection(uploadSection, analyzeBtn);
    });

    // --- Error Display ---
    function showError(message, { retry = false } = {}) {
        errorMessage.textContent = message;
        retryBtn.classList.toggle('hidden', !(retry && selectedFile));
        // A imagem recusada aparece ao lado da mensagem: o usuário vê qual arquivo falhou
        errorSpecimen.classList.toggle('hidden', !selectedFile);
        errorSection.querySelector('.error-card').classList.toggle('has-specimen', Boolean(selectedFile));
        showSection(errorSection, errorTitle);
    }

    // O servidor já responde em português; isto cobre respostas sem mensagem.
    function describeHttpError(status, serverMessage) {
        if (serverMessage) return serverMessage;
        if (status === 413) {
            return `A imagem passa do limite de ${MAX_UPLOAD_BYTES / (1024 * 1024)} MB. Envie um arquivo menor.`;
        }
        if (status >= 500) {
            return 'O servidor encontrou um erro ao analisar a imagem. Tente de novo em instantes.';
        }
        if (status >= 400) {
            return `O servidor recusou a imagem (código ${status}). Confira o formato e tente de novo.`;
        }
        return 'A análise falhou por um erro desconhecido. Tente de novo.';
    }

    // --- Loading feedback: tempo real decorrido, sem etapas simuladas ---
    let activeAnalysis = null;
    let elapsedTimer = null;
    const SLOW_HINT_AFTER_S = 10;

    function formatElapsed(totalSeconds) {
        if (totalSeconds < 60) return `${totalSeconds} s`;
        const minutes = Math.floor(totalSeconds / 60);
        const seconds = totalSeconds % 60;
        return `${minutes} min ${seconds} s`;
    }

    function startLoadingFeedback() {
        stopLoadingFeedback();
        const start = performance.now();
        loadingElapsed.textContent = formatElapsed(0);
        loadingHint.textContent = '';
        elapsedTimer = setInterval(() => {
            const seconds = Math.floor((performance.now() - start) / 1000);
            loadingElapsed.textContent = formatElapsed(seconds);
            if (seconds === SLOW_HINT_AFTER_S) {
                loadingHint.textContent = `Ainda analisando. A primeira análise pode levar até ${ANALYZE_TIMEOUT_MS / 60000} minutos enquanto os modelos são carregados.`;
            }
        }, 1000);
    }

    function stopLoadingFeedback() {
        clearInterval(elapsedTimer);
        elapsedTimer = null;
    }

    // --- Analysis ---
    async function analyzeImage(file) {
        const analysis = { controller: new AbortController(), cancelled: false };
        activeAnalysis = analysis;

        startLoadingFeedback();
        showSection(loadingSection, loadingTitle);

        const formData = new FormData();
        formData.append('image', file);

        const timeoutId = setTimeout(() => analysis.controller.abort(), ANALYZE_TIMEOUT_MS);
        let resultData = null;

        try {
            const response = await fetch('/analyze', {
                method: 'POST',
                body: formData,
                signal: analysis.controller.signal
            });

            const data = await response.json().catch(() => null);

            if (analysis.cancelled) return;
            if (analysis.controller.signal.aborted) {
                throw new DOMException('Tempo esgotado', 'AbortError');
            }

            if (!response.ok || !data || data.success === false) {
                // 4xx é a imagem (formato, tamanho, conteúdo): repetir não muda nada.
                showError(describeHttpError(response.status, data?.error), { retry: response.status >= 500 });
                return;
            }

            resultData = data;

        } catch (error) {
            // Cancelado pelo usuário: a tela já voltou para a prévia.
            if (analysis.cancelled) return;
            console.error('Analysis failed:', error);
            if (error.name === 'AbortError') {
                showError(`A análise passou de ${ANALYZE_TIMEOUT_MS / 1000} s e foi interrompida. Tente uma imagem menor ou tente de novo em instantes.`, { retry: true });
                return;
            }
            // fetch() só rejeita por falha de rede; a mensagem do navegador vem em inglês.
            showError('Não foi possível falar com o servidor de análise. Confira se o Spectra está rodando e tente de novo.', { retry: true });
        } finally {
            clearTimeout(timeoutId);
            if (activeAnalysis === analysis) {
                activeAnalysis = null;
                stopLoadingFeedback();
            }
        }

        // Fora do try: um erro de renderização não pode virar "falha de rede".
        if (resultData) renderResults(resultData);
    }

    // --- Results Rendering ---
    function renderResults(data, { restored = false, previewSrc = null } = {}) {
        lastScore = data.score;
        lastReport = data;
        if (previewSrc) imagePreview.src = previewSrc;
        showSection(resultsSection);

        renderImageInfo(data.image_info);
        drawScoreGauge(data.score, !prefersReducedMotion());
        renderVerdict(data.score, data.verdict, data.confidence, data.summary);
        renderWarnings(data.warnings);
        renderKeyFindings(data.summary?.key_findings);
        renderAnalysisCards(data.analyses || {});
        revealOnEnter([...resultsSection.querySelectorAll('.results-overview > *, .analysis-title')]);

        processingTime.textContent = data.processing_time
            ? `Processado em ${formatNumber(safeNumber(data.processing_time), 1)} s`
            : '';

        if (!restored) {
            storeReport(data);
            // O endereço reflete a tela: Voltar retorna ao envio, recarregar mantém o resultado
            if (location.hash !== RESULT_HASH) history.pushState({ spectra: 'results' }, '', RESULT_HASH);
        }

        setTimeout(() => {
            resultsSection.scrollIntoView({ behavior: prefersReducedMotion() || restored ? 'auto' : 'smooth', block: 'start' });
            verdictBanner.focus({ preventScroll: true });
        }, 150);
    }

    // --- Resultado guardado na aba (sobrevive a recarregar; some ao fechar a aba) ---
    const RESULT_HASH = '#resultado';
    const STORAGE_KEY = 'spectra-last-report';

    // Miniatura em JPEG: o arquivo original pode ter dezenas de MB
    function makeThumbnail(img, maxSide = 1200) {
        if (!img.naturalWidth) return null;
        const scale = Math.min(1, maxSide / Math.max(img.naturalWidth, img.naturalHeight));
        const canvas = document.createElement('canvas');
        canvas.width = Math.round(img.naturalWidth * scale);
        canvas.height = Math.round(img.naturalHeight * scale);
        canvas.getContext('2d').drawImage(img, 0, 0, canvas.width, canvas.height);
        try {
            return canvas.toDataURL('image/jpeg', 0.85);
        } catch (e) {
            return null;
        }
    }

    function storeReport(data) {
        let preview = null;
        try {
            preview = makeThumbnail(imagePreview);
        } catch (e) {}
        const attempts = [
            { data, preview },
            // Sem espaço: guarda sem as visualizações em base64
            { data: { ...data, analyses: stripVisualizations(data.analyses) }, preview }
        ];
        for (const payload of attempts) {
            try {
                sessionStorage.setItem(STORAGE_KEY, JSON.stringify(payload));
                return;
            } catch (e) {}
        }
        clearStoredReport();
    }

    function readStoredReport() {
        try {
            const raw = sessionStorage.getItem(STORAGE_KEY);
            return raw ? JSON.parse(raw) : null;
        } catch (e) {
            return null;
        }
    }

    function clearStoredReport() {
        try {
            sessionStorage.removeItem(STORAGE_KEY);
        } catch (e) {}
    }

    function restoreFromStorage() {
        const stored = readStoredReport();
        if (!stored || !stored.data) return false;
        renderResults(stored.data, { restored: true, previewSrc: stored.preview });
        return true;
    }

    window.addEventListener('popstate', () => {
        if (location.hash === RESULT_HASH) {
            if (resultsSection.classList.contains('hidden') && !restoreFromStorage()) {
                history.replaceState(null, '', location.pathname + location.search);
            }
        } else if (!resultsSection.classList.contains('hidden')) {
            backToUpload({ fromHistory: true });
        }
    });

    function renderImageInfo(info) {
        if (!info) return;

        const sizeStr = Array.isArray(info.size)
            ? info.size.map(n => formatNumber(safeNumber(n), 0)).join(' × ')
            : info.size;

        resultsFileName.textContent = info.filename || '';

        const rows = [
            ['Arquivo', info.filename],
            ['Formato', info.format],
            ['Modo de cor', info.mode || '—'],
            ['Dimensões', `${sizeStr} px`],
            ['Tamanho', formatFileSize(safeNumber(info.file_size))]
        ];
        imageInfo.innerHTML = rows
            .map(([label, value]) => `<div class="info-item"><dt>${label}</dt><dd>${escapeHtml(value)}</dd></div>`)
            .join('');
    }

    function renderVerdict(score, verdictText, confidence, summary) {
        const band = getBandForScore(score);

        verdictBanner.textContent = verdictText;
        verdictBanner.style.color = bandVar(score, 'text');

        // Valor do medidor para leitor de tela (o canvas não tem texto próprio)
        scoreGauge.setAttribute('aria-label', `Probabilidade de IA: ${score} de 100. ${verdictText}`);

        // Legenda das faixas: destaca a faixa do score atual
        scoreScale.querySelectorAll('li').forEach(li => {
            const active = li.dataset.band === band;
            li.classList.toggle('is-active', active);
            if (active) li.setAttribute('aria-current', 'true');
            else li.removeAttribute('aria-current');
        });

        confidenceBadge.className = `confidence-badge ${confidence || 'medium'}`;
        const confLabels = { high: 'alta', medium: 'média', low: 'baixa' };
        confidenceText.textContent = `Confiança ${confLabels[confidence] || 'média'}`;

        if (summary?.text) {
            verdictSummary.textContent = summary.text;
            verdictSummary.classList.remove('hidden');
        } else {
            verdictSummary.classList.add('hidden');
        }

        $('verdictHero').style.setProperty('--verdict-color', bandVar(score));
    }

    // Avisos do servidor (ex.: detector neural indisponível, análise insuficiente).
    function renderWarnings(warnings) {
        const box = $('verdictWarnings');
        box.innerHTML = '';
        if (!Array.isArray(warnings) || warnings.length === 0) {
            box.classList.add('hidden');
            return;
        }
        warnings.forEach(text => {
            const p = document.createElement('p');
            p.textContent = text;
            box.appendChild(p);
        });
        box.classList.remove('hidden');
    }

    function renderKeyFindings(findings) {
        if (!findings || findings.length === 0) {
            keyFindingsSection.classList.add('hidden');
            return;
        }

        keyFindingsSection.classList.remove('hidden');
        keyFindingsList.innerHTML = findings
            .map(finding => `<li>${escapeHtml(finding)}</li>`)
            .join('');
    }

    let gaugeAnimationId = null;

    function drawScoreGauge(finalScore, animated = true) {
        const canvas = scoreGauge;
        const ctx = canvas.getContext('2d');
        const dpr = window.devicePixelRatio || 1;

        // Uma animação anterior (ex.: troca de tema no meio) não pode sobrescrever o desenho novo.
        if (gaugeAnimationId !== null) {
            cancelAnimationFrame(gaugeAnimationId);
            gaugeAnimationId = null;
        }

        canvas.width = 220 * dpr;
        canvas.height = 220 * dpr;
        canvas.style.width = '220px';
        canvas.style.height = '220px';
        ctx.scale(dpr, dpr);

        const centerX = 110;
        const centerY = 110;
        const radius = 88;
        const lineWidth = 14;
        const startAngle = 0.75 * Math.PI;

        const styles = getComputedStyle(document.documentElement);
        const trackColor = styles.getPropertyValue('--gauge-track').trim();
        const textColor = styles.getPropertyValue('--text-primary').trim();

        function drawFrame(score) {
            ctx.clearRect(0, 0, 220, 220);

            ctx.beginPath();
            ctx.arc(centerX, centerY, radius, startAngle, 2.25 * Math.PI);
            ctx.lineWidth = lineWidth;
            ctx.strokeStyle = trackColor;
            ctx.lineCap = 'round';
            ctx.stroke();

            const endAngle = startAngle + (score / 100) * (1.5 * Math.PI);
            ctx.beginPath();
            ctx.arc(centerX, centerY, radius, startAngle, endAngle);
            ctx.lineWidth = lineWidth;
            ctx.strokeStyle = resolveBandColor(score);
            ctx.lineCap = 'round';
            ctx.stroke();

            ctx.fillStyle = textColor;
            ctx.font = `800 52px Outfit, Inter, sans-serif`;
            ctx.textAlign = 'center';
            ctx.textBaseline = 'middle';
            ctx.fillText(`${score}`, centerX, centerY - 6);

            ctx.font = `600 12px Inter, sans-serif`;
            ctx.fillStyle = resolveBandColor(score, 'text');
            ctx.fillText('Probabilidade de IA', centerX, centerY + 30);
        }

        if (!animated) {
            drawFrame(finalScore);
            return;
        }

        const animationDuration = 1600;
        const startTime = performance.now();

        function animate(time) {
            const progress = Math.min((time - startTime) / animationDuration, 1);
            const easeOut = 1 - Math.pow(1 - progress, 3);
            drawFrame(Math.round(easeOut * finalScore));
            gaugeAnimationId = progress < 1 ? requestAnimationFrame(animate) : null;
        }

        gaugeAnimationId = requestAnimationFrame(animate);
    }

    // --- Analysis Cards ---
    function formatValue(value) {
        if (typeof value === 'boolean') return value ? 'Sim' : 'Não';
        if (typeof value === 'number') return formatNumber(value, Number.isInteger(value) ? 0 : 3);
        if (Array.isArray(value)) {
            return value.map(v => typeof v === 'number' ? formatNumber(v, 2) : escapeHtml(v)).join('; ');
        }
        if (typeof value === 'object' && value !== null) {
            return Object.entries(value).map(([k, v]) => `${escapeHtml(k)}: ${formatValue(v)}`).join(' | ');
        }
        return escapeHtml(value);
    }

    function renderDetailsTable(entries) {
        if (!entries.length) return '';
        const rows = entries.map(([k, v]) => {
            const val = typeof v === 'string' && v.length > 100
                ? `${escapeHtml(v.substring(0, 100))}…`
                : formatValue(v);
            return `<tr><th scope="row">${escapeHtml(k)}</th><td>${val}</td></tr>`;
        }).join('');
        return `<table class="metadata-table"><tbody>${rows}</tbody></table>`;
    }

    // Métricas brutas ficam recolhidas: o card mostra primeiro os achados e a visualização.
    function renderMetrics(metrics) {
        const entries = Object.entries(metrics || {});
        if (!entries.length) return '';
        const items = entries
            .map(([k, v]) => `<li><span class="metric-name">${escapeHtml(metricLabel(k))}</span><span class="metric-value num">${formatValue(v)}</span></li>`)
            .join('');
        return `<details class="card-more"><summary>Métricas técnicas (${entries.length})</summary><ul class="metrics-list">${items}</ul></details>`;
    }

    function renderMetadata(metadata) {
        const entries = Object.entries(metadata || {});
        if (!entries.length) return '';
        const LIMIT = 8;
        let html = renderDetailsTable(entries.slice(0, LIMIT));
        if (entries.length > LIMIT) {
            html += `<details class="card-more"><summary>Ver mais ${entries.length - LIMIT} campos</summary>${renderDetailsTable(entries.slice(LIMIT))}</details>`;
        }
        return html;
    }

    function renderNeuralDualEngines(details) {
        if (!details || !details.engines) return '';
        const engines = details.engines;
        const concordanceCode = details.concordance_code || 'partial';
        const concordanceText = details.concordance_text || '';

        let badgeClass = 'badge-partial';
        let badgeIcon = ICONS.minus;
        if (concordanceCode === 'consensus_ai') {
            badgeClass = 'badge-consensus-ai';
            badgeIcon = ICONS.alert;
        } else if (concordanceCode === 'consensus_real') {
            badgeClass = 'badge-consensus-real';
            badgeIcon = ICONS.check;
        } else if (concordanceCode === 'divergence') {
            badgeClass = 'badge-divergence';
            badgeIcon = ICONS.split;
        }

        let html = `
            <div class="neural-dual-container">
                <p class="neural-concordance-badge ${badgeClass}">
                    ${svgIcon(badgeIcon, 16)}
                    <span>${escapeHtml(concordanceText)}</span>
                </p>
                <div class="neural-engines-grid">
        `;

        // Quantos motores o servidor mandar, na ordem engine_1, engine_2, ...
        Object.keys(engines).sort().forEach((k, i) => {
            const eng = engines[k];
            if (!eng) return;
            const engScore = safeNumber(eng.score, 50);
            const certClass = eng.certainty === 'Alta' ? 'cert-high' : (eng.certainty === 'Média' ? 'cert-med' : 'cert-low');
            const role = `Motor ${i + 1} · ${eng.role || 'Neural'}`;

            html += `
                <div class="neural-engine-card">
                    <div class="engine-header">
                        <span class="engine-role-tag">${escapeHtml(role)}</span>
                        <span class="engine-certainty-badge ${certClass}">Certeza ${escapeHtml(String(eng.certainty || '—').toLowerCase())}</span>
                    </div>
                    <p class="engine-model-id" title="${escapeHtml(eng.model_id)}" translate="no">${escapeHtml(eng.model_short || eng.model_id)}</p>
                    <div class="engine-score-row">
                        <span class="engine-score-val num" style="color: ${bandVar(engScore, 'text')}">${engScore}%</span>
                        <span class="engine-arch-tag" translate="no">${escapeHtml(eng.architecture || 'Neural')}</span>
                    </div>
                    <div class="engine-minibar" aria-hidden="true">
                        <div class="engine-minibar-fill" style="width: ${engScore}%; background-color: ${bandVar(engScore)};"></div>
                    </div>
                    <p class="engine-probs-row num">
                        <span>IA: <strong>${percentFormat.format(safeNumber(eng.ai_prob))}</strong></span>
                        <span>Real: <strong>${percentFormat.format(safeNumber(eng.real_prob))}</strong></span>
                    </p>
                </div>
            `;
        });

        html += '</div></div>';
        return html;
    }

    function renderAnalysisCards(analyses) {
        analysisGrid.innerHTML = '';
        // Cards largos em pilha; os demais em colunas que se equilibram pela altura,
        // sem o vazio que uma grade de linhas deixa embaixo dos cards curtos.
        const columns = document.createElement('div');
        columns.className = 'analysis-columns';
        const entering = [];

        // O detector neural e os metadados vêm primeiro e ocupam a largura toda:
        // o neural define o score, os metadados mostram tabela.
        const cardDefs = [
            { key: 'neural', icon: ICONS.neural, wide: true, primary: true, title: 'Detector neural (Hugging Face)', desc: 'GPTTrace v7 + Smaug, treinados em geradores de 2025–26' },
            { key: 'metadata', icon: ICONS.metadata, wide: true, title: 'Metadados', desc: 'EXIF, C2PA e assinaturas de ferramentas de IA' },
            { key: 'clip', icon: ICONS.clip, title: 'Representação latente (CLIP)', desc: 'Espaço latente multimodal ViT' },
            { key: 'wavelet', icon: ICONS.wavelet, title: 'Wavelet (DWT)', desc: 'Decomposição em várias escalas e textura' },
            { key: 'spectral', icon: ICONS.spectral, title: 'Espectro (FFT)', desc: 'Domínio de frequência e picos' },
            { key: 'noise', icon: ICONS.noise, title: 'Ruído', desc: 'Padrões de ruído Poisson-gaussiano' },
            { key: 'statistical', icon: ICONS.statistical, title: 'Estatística de pixels', desc: 'Benford, entropia de canal e GLCM' },
            { key: 'artifacts', icon: ICONS.artifacts, title: 'Artefatos', desc: 'Gradientes de profundidade e nitidez' }
        ];

        cardDefs.forEach((def, index) => {
            const data = analyses[def.key];
            if (!data) return;

            const card = document.createElement('article');
            card.className = 'analysis-card'
                + (def.wide ? ' analysis-card--wide' : '')
                + (def.primary ? ' analysis-card--primary' : '');
            card.setAttribute('aria-labelledby', `card-title-${def.key}`);

            const cardScore = safeNumber(data.score, 50);
            const primaryTag = def.primary && !data.failed ? '<span class="card-tag">Define o score</span>' : '';

            let contentHTML = '';

            // Estado do analisador: falhou (excluído do score) ou apenas informativo (peso 0)
            if (data.failed) {
                const errMsg = data.details && data.details.error ? `: ${escapeHtml(data.details.error)}` : '';
                contentHTML += `<p class="card-status card-status-failed">O analisador falhou e ficou fora do score${errMsg}</p>`;
            } else if (data.informational) {
                contentHTML += '<p class="card-status card-status-info">Informativo, fora do score: nos testes não separou foto real de IA.</p>';
            }

            if (data.findings && data.findings.length > 0) {
                contentHTML += `<ul class="card-findings">${data.findings.map(f => `<li>${escapeHtml(f)}</li>`).join('')}</ul>`;
            }

            if (data.details) {
                if (def.key === 'neural' && data.details.engines) {
                    contentHTML += renderNeuralDualEngines(data.details);
                } else if (def.key === 'metadata' && data.details.metadata) {
                    contentHTML += renderMetadata(data.details.metadata);
                } else if (data.details.metrics) {
                    contentHTML += renderMetrics(data.details.metrics);
                }
            }

            // Visualização no rodapé do card; abre ampliada num diálogo.
            let visualHTML = '';
            if (data.visualization) {
                const src = `data:image/png;base64,${escapeHtml(data.visualization)}`;
                visualHTML = `
                    <div class="card-visual">
                        <button type="button" class="card-visual-btn" data-title="${escapeHtml(def.title)}" aria-label="Ampliar visualização: ${escapeHtml(def.title)}">
                            <img src="${src}" class="card-visualization" alt="Visualização: ${escapeHtml(def.title)}">
                            <span class="card-visual-hint">${svgIcon(ICONS.expand, 14)}Ampliar</span>
                        </button>
                    </div>`;
            } else if (def.key === 'statistical' && data.histogram_data) {
                visualHTML = `<div class="card-visual card-visual--chart"><canvas id="chart-${def.key}" role="img" aria-label="Histograma dos canais vermelho, verde e azul"></canvas></div>`;
            }

            card.innerHTML = `
                <header class="card-header">
                    <span class="card-icon">${svgIcon(def.icon, 20)}</span>
                    <div class="card-heading">
                        <h4 class="card-title" id="card-title-${def.key}">${def.title}</h4>
                        <p class="card-desc">${def.desc}</p>
                    </div>
                    ${primaryTag}
                </header>
                <p class="card-score-text num" style="color: ${bandVar(cardScore, 'text')}">Score ${cardScore}%</p>
                <div class="score-bar-container" aria-hidden="true">
                    <div class="score-bar-fill" style="background-color: ${bandVar(cardScore)};" data-target="${cardScore}%"></div>
                </div>
                <div class="card-content">
                    <div class="card-body">${contentHTML}</div>
                    ${visualHTML}
                </div>
            `;

            (def.wide ? analysisGrid : columns).appendChild(card);
            entering.push(card);

            if (def.key === 'statistical' && data.histogram_data) {
                setTimeout(() => renderHistogram(`chart-${def.key}`, data.histogram_data), 400);
            }
        });

        analysisGrid.appendChild(columns);

        // A barra de score enche quando o card entra na tela
        revealOnEnter(entering, (card) => {
            const bar = card.querySelector('.score-bar-fill');
            if (bar) bar.style.width = bar.getAttribute('data-target');
        });
    }

    // --- Entrada ao rolar: cada bloco sobe e aparece uma vez, quando entra na tela.
    // Sem script ou com movimento reduzido, tudo já fica visível desde o início.
    let revealObserver = null;
    const revealCallbacks = new WeakMap();

    function revealOnEnter(elements, onEnter) {
        const reduced = prefersReducedMotion() || !('IntersectionObserver' in window);
        elements.forEach((el, i) => {
            if (onEnter) revealCallbacks.set(el, onEnter);
            if (reduced) {
                el.classList.add('is-in');
                if (onEnter) onEnter(el);
                return;
            }
            el.classList.add('reveal');
            el.style.setProperty('--reveal-delay', `${(i % 3) * 80}ms`);
        });
        if (reduced) return;

        if (!revealObserver) {
            revealObserver = new IntersectionObserver((entries) => {
                entries.forEach(entry => {
                    if (!entry.isIntersecting) return;
                    const el = entry.target;
                    el.classList.add('is-in');
                    const cb = revealCallbacks.get(el);
                    if (cb) setTimeout(() => cb(el), 200);
                    revealObserver.unobserve(el);
                });
            }, { rootMargin: '0px 0px -8% 0px', threshold: 0.05 });
        }
        elements.forEach(el => revealObserver.observe(el));
    }

    function renderHistogram(canvasId, data) {
        const canvas = $(canvasId);
        if (!canvas || typeof Chart === 'undefined') return;

        const styles = getComputedStyle(document.documentElement);
        const tickColor = styles.getPropertyValue('--text-secondary').trim();

        new Chart(canvas, {
            type: 'bar',
            data: {
                labels: Array.from({ length: 32 }, (_, i) => `${i * 8}–${i * 8 + 7}`),
                datasets: [
                    { label: 'Vermelho', data: data.r || [], backgroundColor: 'rgba(220, 38, 38, 0.75)', barPercentage: 1.0, categoryPercentage: 1.0 },
                    { label: 'Verde', data: data.g || [], backgroundColor: 'rgba(5, 150, 105, 0.75)', barPercentage: 1.0, categoryPercentage: 1.0 },
                    { label: 'Azul', data: data.b || [], backgroundColor: 'rgba(37, 99, 235, 0.75)', barPercentage: 1.0, categoryPercentage: 1.0 }
                ]
            },
            options: {
                responsive: true,
                maintainAspectRatio: false,
                animation: prefersReducedMotion() ? false : undefined,
                scales: {
                    x: {
                        stacked: true,
                        grid: { display: false },
                        border: { display: false },
                        ticks: {
                            color: tickColor,
                            font: { size: 12 },
                            maxRotation: 0,
                            autoSkip: false,
                            callback: (value, i) => (i % 8 === 0 ? String(i * 8) : '')
                        }
                    },
                    y: { display: false, stacked: true }
                },
                plugins: {
                    legend: {
                        display: true,
                        position: 'bottom',
                        labels: { color: tickColor, boxWidth: 10, boxHeight: 10, font: { size: 12 } }
                    },
                    tooltip: { enabled: true }
                },
                interaction: { mode: 'index', intersect: false }
            }
        });
    }

    // --- Lightbox (diálogo nativo: foco preso, Esc fecha, fundo inerte) ---
    analysisGrid.addEventListener('click', (e) => {
        const btn = e.target.closest('.card-visual-btn');
        if (!btn) return;
        const img = btn.querySelector('img');
        lightboxImg.src = img.src;
        lightboxImg.alt = img.alt;
        lightbox.setAttribute('aria-label', btn.dataset.title ? `Visualização ampliada: ${btn.dataset.title}` : 'Visualização ampliada');
        document.documentElement.classList.add('is-locked');
        lightbox.showModal();
    });

    lightboxClose.addEventListener('click', () => lightbox.close());
    lightbox.addEventListener('click', (e) => {
        // Clique fora da imagem (no fundo do diálogo) fecha
        if (e.target === lightbox) lightbox.close();
    });
    lightbox.addEventListener('close', () => {
        document.documentElement.classList.remove('is-locked');
        lightboxImg.removeAttribute('src');
    });

    function stripVisualizations(analysesObj) {
        const analyses = {};
        Object.entries(analysesObj || {}).forEach(([key, value]) => {
            const { visualization, ...rest } = value || {};
            analyses[key] = rest;
        });
        return analyses;
    }

    // --- Relatório em JSON (sem as imagens em base64, que só servem para a tela) ---
    downloadReportBtn.addEventListener('click', () => {
        if (!lastReport) return;
        const analyses = stripVisualizations(lastReport.analyses);
        const report = {
            generated_at: new Date().toISOString(),
            ...lastReport,
            analyses
        };
        const base = (lastReport.image_info?.filename || 'imagem').replace(/\.[^.]+$/, '').replace(/[^\w.-]+/g, '-');
        // Data local (toISOString daria a data em UTC, que pode ser o dia seguinte)
        const now = new Date();
        const date = `${now.getFullYear()}-${String(now.getMonth() + 1).padStart(2, '0')}-${String(now.getDate()).padStart(2, '0')}`;
        const blob = new Blob([JSON.stringify(report, null, 2)], { type: 'application/json' });
        const url = URL.createObjectURL(blob);
        const a = document.createElement('a');
        a.href = url;
        a.download = `spectra-${base}-${date}.json`;
        document.body.appendChild(a);
        a.click();
        a.remove();
        setTimeout(() => URL.revokeObjectURL(url), 1000);
    });

    // Recarregou na tela de resultado: mostra o último resultado desta aba
    if (location.hash === RESULT_HASH && !restoreFromStorage()) {
        history.replaceState(null, '', location.pathname + location.search);
    }
});
