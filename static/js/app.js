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
        info: '<circle cx="12" cy="12" r="10"/><line x1="12" y1="16" x2="12" y2="12"/><line x1="12" y1="8" x2="12.01" y2="8"/>',
        alert: '<path d="M10.29 3.86 1.82 18a2 2 0 0 0 1.71 3h16.94a2 2 0 0 0 1.71-3L13.71 3.86a2 2 0 0 0-3.42 0z"/><line x1="12" y1="9" x2="12" y2="13"/><line x1="12" y1="17" x2="12.01" y2="17"/>',
        check: '<path d="M22 11.08V12a10 10 0 1 1-5.93-9.14"/><polyline points="22 4 12 14.01 9 11.01"/>',
        split: '<circle cx="12" cy="12" r="10"/><line x1="12" y1="8" x2="12" y2="12"/><line x1="12" y1="16" x2="12.01" y2="16"/>',
        minus: '<circle cx="12" cy="12" r="10"/><line x1="8" y1="12" x2="16" y2="12"/>'
    };

    // --- DOM References ---
    const dropZone = document.getElementById('dropZone');
    const fileInput = document.getElementById('fileInput');
    const selectFileBtn = document.getElementById('selectFileBtn');
    const uploadError = document.getElementById('uploadError');
    const analyzeBtn = document.getElementById('analyzeBtn');
    const cancelBtn = document.getElementById('cancelBtn');
    const cancelAnalysisBtn = document.getElementById('cancelAnalysisBtn');
    const retryBtn = document.getElementById('retryBtn');
    const resetBtn = document.getElementById('resetBtn');
    const themeToggleBtn = document.getElementById('themeToggleBtn');
    const loadingTitle = document.getElementById('loadingTitle');
    const loadingElapsed = document.getElementById('loadingElapsed');
    const loadingHint = document.getElementById('loadingHint');
    const errorTitle = document.getElementById('errorTitle');
    const scoreGauge = document.getElementById('scoreGauge');
    const scoreScale = document.getElementById('scoreScale');

    const uploadSection = document.getElementById('uploadSection');
    const loadingSection = document.getElementById('loadingSection');
    const resultsSection = document.getElementById('resultsSection');
    const errorSection = document.getElementById('errorSection');

    const uploadContent = document.getElementById('uploadContent');
    const uploadPreview = document.getElementById('uploadPreview');
    const uploadPreviewImg = document.getElementById('uploadPreviewImg');
    const previewFileName = document.getElementById('previewFileName');
    const previewFileSize = document.getElementById('previewFileSize');

    const imagePreview = document.getElementById('imagePreview');
    const imageInfo = document.getElementById('imageInfo');
    const verdictBanner = document.getElementById('verdictBanner');
    const verdictSummary = document.getElementById('verdictSummary');
    const confidenceBadge = document.getElementById('confidenceBadge');
    const confidenceText = document.getElementById('confidenceText');
    const keyFindingsList = document.getElementById('keyFindingsList');
    const keyFindingsSection = document.getElementById('keyFindingsSection');
    const analysisGrid = document.getElementById('analysisGrid');
    const processingTime = document.getElementById('processingTime');
    const errorMessage = document.getElementById('errorMessage');

    let selectedFile = null;
    let lastScore = null;

    // --- Theme Management ---
    function getPreferredTheme() {
        try {
            const savedTheme = localStorage.getItem('spectra-theme');
            if (savedTheme) return savedTheme;
        } catch (e) {}
        return window.matchMedia('(prefers-color-scheme: dark)').matches ? 'dark' : 'light';
    }

    function setTheme(theme) {
        document.documentElement.setAttribute('data-theme', theme);
        try {
            localStorage.setItem('spectra-theme', theme);
        } catch (e) {}

        // Redraw gauge if results are currently visible
        if (lastScore !== null && resultsSection && !resultsSection.classList.contains('hidden')) {
            drawScoreGauge(lastScore, false);
        }
    }

    function toggleTheme() {
        const currentTheme = document.documentElement.getAttribute('data-theme') || getPreferredTheme();
        const newTheme = currentTheme === 'dark' ? 'light' : 'dark';
        setTheme(newTheme);
    }

    if (themeToggleBtn) {
        themeToggleBtn.addEventListener('click', toggleTheme);
    }

    try {
        window.matchMedia('(prefers-color-scheme: dark)').addEventListener('change', (e) => {
            if (!localStorage.getItem('spectra-theme')) {
                setTheme(e.matches ? 'dark' : 'light');
            }
        });
    } catch (e) {}

    // --- Utility Functions ---
    function formatFileSize(bytes) {
        if (bytes < 1024) return bytes + ' B';
        if (bytes < 1024 * 1024) return (bytes / 1024).toFixed(1) + ' KB';
        return (bytes / (1024 * 1024)).toFixed(2) + ' MB';
    }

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

    // --- File Selection & Preview ---
    function showPreview(file) {
        selectedFile = file;

        const reader = new FileReader();
        reader.onload = (e) => {
            uploadPreviewImg.src = e.target.result;
            imagePreview.src = e.target.result;
        };
        reader.readAsDataURL(file);

        previewFileName.textContent = file.name;
        previewFileSize.textContent = formatFileSize(file.size);

        // Switch from upload content to preview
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
        uploadPreviewImg.removeAttribute('src');
    }

    // Erro de validação aparece dentro do card de upload, sem trocar de tela.
    function showUploadError(message) {
        uploadError.textContent = message;
    }

    function clearUploadError() {
        uploadError.textContent = '';
    }

    function handleFile(file) {
        if (!file || !file.type.match('image.*')) {
            showUploadError('Esse arquivo não é uma imagem. Envie um PNG, JPEG, WebP, BMP ou TIFF.');
            return;
        }

        if (file.size > MAX_UPLOAD_BYTES) {
            showUploadError(`A imagem tem ${formatFileSize(file.size)} e passa do limite de ${MAX_UPLOAD_BYTES / (1024 * 1024)} MB. Envie um arquivo menor.`);
            return;
        }

        clearUploadError();
        showPreview(file);
    }

    // --- Event Listeners ---
    // Clique em qualquer ponto do card abre o seletor (atalho para mouse);
    // o botão "Selecionar imagem" é o caminho acessível por teclado.
    dropZone.addEventListener('click', (e) => {
        if (e.target.closest('.primary-btn') || e.target.closest('.secondary-btn')) return;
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
        // Only handle if upload section is visible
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

    // Analyze button
    analyzeBtn.addEventListener('click', (e) => {
        e.stopPropagation();
        if (selectedFile) {
            analyzeImage(selectedFile);
        }
    });

    // Cancel preview
    cancelBtn.addEventListener('click', (e) => {
        e.stopPropagation();
        resetUpload();
        selectFileBtn.focus();
    });

    // Retry from error
    retryBtn.addEventListener('click', () => {
        resetUpload();
        showSection(uploadSection, selectFileBtn);
    });

    // Reset from results
    resetBtn.addEventListener('click', () => {
        resetUpload();
        showSection(uploadSection, selectFileBtn);
    });

    // Cancel a running analysis: volta para a prévia com o mesmo arquivo.
    cancelAnalysisBtn.addEventListener('click', () => {
        if (!activeAnalysis) return;
        activeAnalysis.cancelled = true;
        activeAnalysis.controller.abort();
        activeAnalysis = null;
        stopLoadingFeedback();
        showSection(uploadSection, analyzeBtn);
    });

    // --- Error Display ---
    function showError(message) {
        errorMessage.textContent = message;
        showSection(errorSection, errorTitle);
    }

    // O servidor já responde em português; isto cobre respostas sem mensagem.
    function describeHttpError(status, serverMessage) {
        if (serverMessage) return serverMessage;
        if (status === 413) {
            return `A imagem passa do limite de ${MAX_UPLOAD_BYTES / (1024 * 1024)} MB. Envie um arquivo menor.`;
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
                showError(describeHttpError(response.status, data?.error));
                return;
            }

            resultData = data;

        } catch (error) {
            // Cancelado pelo usuário: a tela já voltou para a prévia.
            if (analysis.cancelled) return;
            console.error('Analysis failed:', error);
            if (error.name === 'AbortError') {
                showError(`A análise passou de ${ANALYZE_TIMEOUT_MS / 1000} s e foi interrompida. Tente uma imagem menor ou tente de novo em instantes.`);
                return;
            }
            // fetch() só rejeita por falha de rede; a mensagem do navegador vem em inglês.
            showError('Não foi possível falar com o servidor de análise. Confira se o Spectra está rodando e tente de novo.');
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
    function renderResults(data) {
        lastScore = data.score;
        showSection(resultsSection);

        renderImageInfo(data.image_info, data.processing_time);
        drawScoreGauge(data.score, !prefersReducedMotion());
        renderVerdict(data.score, data.verdict, data.confidence, data.summary);
        renderWarnings(data.warnings);
        renderKeyFindings(data.summary?.key_findings);
        renderAnalysisCards(data.analyses);

        if (data.processing_time) {
            processingTime.textContent = `Processado em ${data.processing_time}s`;
        }

        setTimeout(() => {
            resultsSection.scrollIntoView({ behavior: prefersReducedMotion() ? 'auto' : 'smooth', block: 'start' });
            verdictBanner.focus({ preventScroll: true });
        }, 150);
    }

    function renderImageInfo(info, time) {
        if (!info || !imageInfo) return;

        const sizeStr = Array.isArray(info.size) ? info.size.join(' × ') : info.size;
        const fileSizeStr = formatFileSize(info.file_size);

        imageInfo.innerHTML = `
            <div class="info-item"><span class="info-label">Arquivo</span><span class="info-value">${escapeHtml(info.filename)}</span></div>
            <div class="info-item"><span class="info-label">Formato</span><span class="info-value">${escapeHtml(info.format)}</span></div>
            <div class="info-item"><span class="info-label">Modo</span><span class="info-value">${escapeHtml(info.mode || '—')}</span></div>
            <div class="info-item"><span class="info-label">Dimensões</span><span class="info-value">${escapeHtml(sizeStr)} px</span></div>
            <div class="info-item"><span class="info-label">Tamanho</span><span class="info-value">${escapeHtml(fileSizeStr)}</span></div>
        `;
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

        // Confidence badge
        confidenceBadge.className = `confidence-badge ${confidence || 'medium'}`;
        const confLabels = { high: 'Alta', medium: 'Média', low: 'Baixa' };
        confidenceText.textContent = `Confiança: ${confLabels[confidence] || 'Média'}`;

        // Summary text
        if (summary?.text) {
            verdictSummary.textContent = summary.text;
            verdictSummary.style.display = '';
        } else {
            verdictSummary.style.display = 'none';
        }

        // Hero border accent
        const verdictHero = document.getElementById('verdictHero');
        verdictHero.style.borderColor = `color-mix(in srgb, ${bandVar(score)} 30%, transparent)`;
    }

    // Avisos do servidor (ex.: detector neural indisponível, análise insuficiente).
    function renderWarnings(warnings) {
        const box = document.getElementById('verdictWarnings');
        if (!box) return;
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
        keyFindingsList.innerHTML = '';

        findings.forEach(finding => {
            const chip = document.createElement('div');
            chip.className = 'finding-chip';
            chip.innerHTML = `<span class="finding-icon">${svgIcon(ICONS.info, 16)}</span><span>${escapeHtml(finding)}</span>`;
            keyFindingsList.appendChild(chip);
        });
    }

    let gaugeAnimationId = null;

    function drawScoreGauge(finalScore, animated = true) {
        const canvas = scoreGauge;
        if (!canvas) return;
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

            // Background track
            ctx.beginPath();
            ctx.arc(centerX, centerY, radius, startAngle, 2.25 * Math.PI);
            ctx.lineWidth = lineWidth;
            ctx.strokeStyle = trackColor;
            ctx.lineCap = 'round';
            ctx.stroke();

            // Progress arc
            const endAngle = startAngle + (score / 100) * (1.5 * Math.PI);
            ctx.beginPath();
            ctx.arc(centerX, centerY, radius, startAngle, endAngle);
            ctx.lineWidth = lineWidth;
            ctx.strokeStyle = resolveBandColor(score);
            ctx.lineCap = 'round';
            ctx.stroke();

            // Score text
            ctx.fillStyle = textColor;
            ctx.font = `bold 46px Outfit, Inter, sans-serif`;
            ctx.textAlign = 'center';
            ctx.textBaseline = 'middle';
            ctx.fillText(`${score}`, centerX, centerY - 6);

            // Label (cor de texto da faixa, legível nos dois temas)
            ctx.font = `600 10px Inter, sans-serif`;
            ctx.fillStyle = resolveBandColor(score, 'text');
            ctx.fillText('PROBABILIDADE IA', centerX, centerY + 26);
        }

        if (!animated) {
            drawFrame(finalScore);
            return;
        }

        const animationDuration = 2200;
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
        if (typeof value === 'number') return Number.isInteger(value) ? value : value.toFixed(3);
        if (Array.isArray(value)) return value.map(v => typeof v === 'number' ? v.toFixed(2) : escapeHtml(v)).join(', ');
        if (typeof value === 'object' && value !== null) {
            return Object.entries(value).map(([k, v]) => `${escapeHtml(k)}: ${formatValue(v)}`).join(' | ');
        }
        return escapeHtml(value);
    }

    function renderDetailsTable(obj) {
        if (!obj || Object.keys(obj).length === 0) return '';
        let html = '<table class="metadata-table"><tbody>';
        for (const [k, v] of Object.entries(obj)) {
            const val = typeof v === 'string' && v.length > 100 ? escapeHtml(v.substring(0, 100)) + '…' : formatValue(v);
            html += `<tr><td><strong>${escapeHtml(k)}</strong></td><td>${val}</td></tr>`;
        }
        html += '</tbody></table>';
        return html;
    }

    function renderDetailsList(obj) {
        if (!obj || Object.keys(obj).length === 0) return '';
        let html = '<ul class="details-list">';
        for (const [k, v] of Object.entries(obj)) {
            const formattedKey = k.replace(/_/g, ' ').replace(/\b\w/g, l => l.toUpperCase());
            html += `<li><strong>${escapeHtml(formattedKey)}:</strong> ${formatValue(v)}</li>`;
        }
        html += '</ul>';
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
                <div class="neural-concordance-badge ${badgeClass}">
                    <span class="badge-icon">${svgIcon(badgeIcon, 14)}</span>
                    <span class="badge-text">${escapeHtml(concordanceText)}</span>
                </div>
                <div class="neural-engines-grid">
        `;

        // Quantos motores o servidor mandar, na ordem engine_1, engine_2, ...
        const eKeys = Object.keys(engines).sort();
        eKeys.forEach((k, i) => {
            const eng = engines[k];
            if (!eng) return;
            const engScore = safeNumber(eng.score, 50);
            const certClass = eng.certainty === 'Alta' ? 'cert-high' : (eng.certainty === 'Média' ? 'cert-med' : 'cert-low');
            const shortRole = `Motor ${i + 1} • ${eng.role || 'Neural'}`;

            html += `
                <div class="neural-engine-card">
                    <div class="engine-header">
                        <span class="engine-role-tag">${escapeHtml(shortRole)}</span>
                        <span class="engine-certainty-badge ${certClass}">${escapeHtml(eng.certainty)}</span>
                    </div>
                    <div class="engine-model-id" title="${escapeHtml(eng.model_id)}">${escapeHtml(eng.model_short || eng.model_id)}</div>
                    <div class="engine-score-row">
                        <span class="engine-score-val" style="color: ${bandVar(engScore, 'text')}">${engScore}%</span>
                        <span class="engine-arch-tag">${escapeHtml(eng.architecture || 'Neural')}</span>
                    </div>
                    <div class="engine-minibar">
                        <div class="engine-minibar-fill" style="width: ${engScore}%; background-color: ${bandVar(engScore)};"></div>
                    </div>
                    <div class="engine-probs-row">
                        <span>IA: <strong>${(safeNumber(eng.ai_prob) * 100).toFixed(1)}%</strong></span>
                        <span>Real: <strong>${(safeNumber(eng.real_prob) * 100).toFixed(1)}%</strong></span>
                    </div>
                </div>
            `;
        });

        html += `
                </div>
            </div>
        `;
        return html;
    }

    function renderAnalysisCards(analyses) {
        analysisGrid.innerHTML = '';

        // O detector neural vem primeiro e ocupa mais espaço: é ele que define o score.
        const cardDefs = [
            { key: 'neural', icon: ICONS.neural, primary: true, title: 'Detector Neural (Hugging Face)', desc: 'GPTTrace v7 + Smaug, treinados em geradores de 2025–26 — define o score' },
            { key: 'metadata', icon: ICONS.metadata, title: 'Análise de Metadados', desc: 'EXIF, C2PA, assinaturas de IA' },
            { key: 'clip', icon: ICONS.clip, title: 'Representação Latente (CLIP)', desc: 'Espaço latente multimodal ViT' },
            { key: 'wavelet', icon: ICONS.wavelet, title: 'Análise Wavelet (DWT)', desc: 'Decomposição multi-escala e textura' },
            { key: 'spectral', icon: ICONS.spectral, title: 'Análise Espectral (FFT)', desc: 'Domínio de frequência e picos' },
            { key: 'noise', icon: ICONS.noise, title: 'Análise de Ruído', desc: 'Padrões de ruído Poisson-Gaussiano' },
            { key: 'statistical', icon: ICONS.statistical, title: 'Análise Estatística', desc: 'Benford, entropia de canal e GLCM' },
            { key: 'artifacts', icon: ICONS.artifacts, title: 'Análise de Artefatos', desc: 'Gradientes de profundidade e nitidez' }
        ];

        cardDefs.forEach((def, index) => {
            const data = analyses[def.key];
            if (!data) return;

            const card = document.createElement('div');
            card.className = def.primary ? 'analysis-card analysis-card--primary' : 'analysis-card';
            card.style.animationDelay = `${index * 0.08}s`;

            const cardScore = safeNumber(data.score, 50);
            const primaryTag = def.primary && !data.failed ? '<span class="card-tag">Define o score</span>' : '';

            let contentHTML = '';

            // Estado do analisador: falhou (excluído do score) ou apenas informativo (peso 0)
            if (data.failed) {
                const errMsg = data.details && data.details.error ? `: ${escapeHtml(data.details.error)}` : '';
                contentHTML += `<p class="card-status card-status-failed">Analisador falhou e foi excluído do score${errMsg}</p>`;
            } else if (data.informational) {
                contentHTML += '<p class="card-status card-status-info">Informativo — não entra no score: nos testes não separou foto real de IA</p>';
            }

            // Findings
            if (data.findings && data.findings.length > 0) {
                contentHTML += '<ul class="card-findings">';
                data.findings.forEach(f => {
                    contentHTML += `<li>${escapeHtml(f)}</li>`;
                });
                contentHTML += '</ul>';
            }

            // Details
            if (data.details) {
                if (def.key === 'neural' && data.details.engines) {
                    contentHTML += renderNeuralDualEngines(data.details);
                } else if (def.key === 'metadata' && data.details.metadata) {
                    const metaEntries = Object.entries(data.details.metadata);
                    if (metaEntries.length > 0) {
                        // Show max 8 entries
                        const limited = Object.fromEntries(metaEntries.slice(0, 8));
                        contentHTML += renderDetailsTable(limited);
                        if (metaEntries.length > 8) {
                            contentHTML += `<p style="color: var(--text-muted); font-size: 11px; margin-top: 6px;">+${metaEntries.length - 8} campos adicionais</p>`;
                        }
                    }
                } else if (data.details.metrics) {
                    contentHTML += renderDetailsList(data.details.metrics);
                }
            }

            // Visualization (rendered in a footer slot pinned to the bottom of the card)
            let visualHTML = '';
            if (data.visualization) {
                visualHTML = `<div class="card-visual"><img src="data:image/png;base64,${escapeHtml(data.visualization)}" class="card-visualization" alt="${def.title}" title="Clique para ampliar"></div>`;
            } else if (def.key === 'statistical' && data.histogram_data) {
                visualHTML = `<div class="card-visual" style="height: 132px;"><canvas id="chart-${def.key}" class="card-visualization"></canvas></div>`;
            }

            card.innerHTML = `
                <div class="card-header">
                    <span class="card-icon">${svgIcon(def.icon, 18)}</span>
                    <h4 class="card-title">${def.title}</h4>
                    ${primaryTag}
                </div>
                <div class="score-bar-container">
                    <div class="score-bar-fill" style="background-color: ${bandVar(cardScore)};" data-target="${cardScore}%"></div>
                </div>
                <div class="card-content">
                    <div class="card-body">
                        <span class="card-score-text" style="color: ${bandVar(cardScore, 'text')}">Score: ${cardScore}%</span>
                        ${contentHTML}
                    </div>
                    ${visualHTML}
                </div>
            `;

            analysisGrid.appendChild(card);

            // Animate score bar
            setTimeout(() => {
                const bar = card.querySelector('.score-bar-fill');
                if (bar) bar.style.width = bar.getAttribute('data-target');
            }, 300 + (index * 80));

            // Render histogram chart
            if (def.key === 'statistical' && data.histogram_data) {
                setTimeout(() => renderHistogram(`chart-${def.key}`, data.histogram_data), 600);
            }
        });

        // Lightbox for visualization images
        setupLightbox();
    }

    function renderHistogram(canvasId, data) {
        const canvas = document.getElementById(canvasId);
        if (!canvas || typeof Chart === 'undefined') return;

        new Chart(canvas, {
            type: 'bar',
            data: {
                labels: Array.from({ length: 32 }, (_, i) => i * 8),
                datasets: [
                    { label: 'R', data: data.r || [], backgroundColor: 'rgba(239, 68, 68, 0.7)', barPercentage: 1.0, categoryPercentage: 1.0 },
                    { label: 'G', data: data.g || [], backgroundColor: 'rgba(16, 185, 129, 0.7)', barPercentage: 1.0, categoryPercentage: 1.0 },
                    { label: 'B', data: data.b || [], backgroundColor: 'rgba(89, 165, 216, 0.7)', barPercentage: 1.0, categoryPercentage: 1.0 }
                ]
            },
            options: {
                responsive: true,
                maintainAspectRatio: false,
                scales: {
                    x: { display: false, stacked: true },
                    y: { display: false, stacked: true }
                },
                plugins: {
                    legend: { display: false },
                    tooltip: { enabled: false }
                },
                interaction: { mode: 'index', intersect: false }
            }
        });
    }

    // --- Lightbox ---
    function setupLightbox() {
        document.querySelectorAll('.card-visualization').forEach(img => {
            if (img.tagName !== 'IMG') return;
            img.addEventListener('click', () => {
                const overlay = document.createElement('div');
                overlay.className = 'lightbox-overlay';
                overlay.innerHTML = `<img src="${img.src}" alt="Visualização ampliada">`;
                overlay.addEventListener('click', () => overlay.remove());
                document.addEventListener('keydown', function handler(e) {
                    if (e.key === 'Escape') {
                        overlay.remove();
                        document.removeEventListener('keydown', handler);
                    }
                });
                document.body.appendChild(overlay);
            });
        });
    }
});
