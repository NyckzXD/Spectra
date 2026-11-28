import io
import base64
import numpy as np
from scipy import stats, ndimage
from PIL import Image

from ._signals import Signals


def analyze_noise(image_path: str) -> dict:
    """
    Analyzes physical sensor noise patterns vs synthetic diffusion residuals.
    Features evaluated:
    - Poisson-Gaussian photon noise model (variance vs intensity)
    - Bayer CFA demosaicing cross-channel noise correlation
    - Spatial noise distribution, kurtosis, and block consistency
    Returns: {'score': int, 'details': {'metrics': {...}}, 'visualization': 'base64string'}
    """
    try:
        with Image.open(image_path) as src:
            img = src.convert('RGB')

        # Downscale for performance if image is huge (preserve forensic characteristics).
        # Reduz antes de converter para float (evita array full-res descartável).
        w, h = img.size
        if max(h, w) > 2048:
            scale = 2048 / max(h, w)
            img = img.resize((int(w * scale), int(h * scale)), Image.Resampling.BILINEAR)
        arr = np.array(img, dtype=np.float32)
        h, w, _ = arr.shape

        # --- Noise isolation via high-pass filtering (Wavelet/Laplacian approximation) ---
        smoothed = ndimage.gaussian_filter(arr, sigma=(1.5, 1.5, 0))
        noise = arr - smoothed

        # Luminance & Grayscale noise
        gray_arr = 0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]
        gray_noise = 0.299 * noise[:, :, 0] + 0.587 * noise[:, :, 1] + 0.114 * noise[:, :, 2]

        metrics = {}
        channel_stds = []

        for c, color in enumerate(['r', 'g', 'b']):
            ch_noise = noise[:, :, c]
            std = float(np.std(ch_noise))
            kurt = float(stats.kurtosis(ch_noise.ravel()))
            skew = float(stats.skew(ch_noise.ravel()))
            channel_stds.append(std)

            metrics[f'{color}_noise_std'] = round(std, 4)
            metrics[f'{color}_kurtosis'] = round(kurt, 4)
            metrics[f'{color}_skewness'] = round(skew, 4)

        avg_std = float(np.mean(channel_stds))
        metrics['avg_noise_std'] = round(avg_std, 4)

        # --- 1. Poisson-Gaussian Sensor Noise Test (Variance vs Local Luminance) ---
        # In real cameras, photon shot noise increases with brightness: Var(noise) = a * Intensity + b
        # AI images do not obey this physical law (uniform noise or inverse/flat relation)
        # Blocos 16x16 em ordem de linha, vetorizado (antes era um laço Python
        # sobre ~20 mil blocos, ~0.9 s numa foto de 18 MP).
        block_size = 16
        nby, nbx = h // block_size, w // block_size

        def _blocks(a):
            a = a[:nby * block_size, :nbx * block_size]
            return (a.reshape(nby, block_size, nbx, block_size)
                     .transpose(0, 2, 1, 3)
                     .reshape(nby * nbx, block_size * block_size))

        block_means = _blocks(gray_arr).mean(axis=1)
        # Filter out pure uniform/clipping blocks (overexposed or pure black)
        keep = (block_means > 15) & (block_means < 240)
        intensities_arr = block_means[keep]
        if intensities_arr.size:
            # Robust noise variance (using Median Absolute Deviation to resist edges)
            noise_blocks = _blocks(gray_noise)[keep]
            med = np.median(noise_blocks, axis=1, keepdims=True)
            mad = np.median(np.abs(noise_blocks - med), axis=1)
            variances_arr = (np.float32(1.4826) * mad) ** 2
        else:
            variances_arr = np.zeros(0, dtype=np.float32)

        poisson_corr = 0.0
        if len(intensities_arr) > 30:
            # Remove extreme outliers for correlation calculation
            p95 = np.percentile(variances_arr, 95)
            valid_mask = variances_arr < p95
            if np.sum(valid_mask) > 20:
                corr, _ = stats.spearmanr(intensities_arr[valid_mask], variances_arr[valid_mask])
                if not np.isnan(corr):
                    poisson_corr = float(corr)

        metrics['poisson_correlation'] = round(poisson_corr, 4)

        # --- 2. Inter-Channel Noise Correlation (Bayer CFA CFA Demosaicing) ---
        noise_r = noise[:, :, 0].ravel()
        noise_g = noise[:, :, 1].ravel()
        noise_b = noise[:, :, 2].ravel()

        # Amostragem DETERMINÍSTICA: usa um RNG com seed fixa (não np.random global) para que
        # a mesma imagem sempre produza o mesmo score em execuções repetidas. Antes, o uso de
        # np.random.choice sem seed fazia o score de correlação entre canais variar a cada análise
        # da mesma imagem, o que é inaceitável para uma ferramenta forense.
        sample_size = min(40000, len(noise_r))
        rng = np.random.default_rng(seed=42)
        idx = rng.choice(len(noise_r), sample_size, replace=False)

        rg_corr = float(np.corrcoef(noise_r[idx], noise_g[idx])[0, 1])
        rb_corr = float(np.corrcoef(noise_r[idx], noise_b[idx])[0, 1])
        gb_corr = float(np.corrcoef(noise_g[idx], noise_b[idx])[0, 1])
        avg_channel_corr = float((rg_corr + rb_corr + gb_corr) / 3.0)

        metrics['channel_correlation_rg'] = round(rg_corr, 4)
        metrics['channel_correlation_rb'] = round(rb_corr, 4)
        metrics['channel_correlation_gb'] = round(gb_corr, 4)
        metrics['avg_channel_correlation'] = round(avg_channel_corr, 4)

        # --- 3. Spatial Autocorrelation & High-Frequency Uniformity ---
        lag_h1 = gray_noise[:, :-1].ravel()[:sample_size]
        lag_h2 = gray_noise[:, 1:].ravel()[:sample_size]
        autocorr_h = float(np.corrcoef(lag_h1, lag_h2)[0, 1]) if len(lag_h1) > 10 else 0.0

        lag_v1 = gray_noise[:-1, :].ravel()[:sample_size]
        lag_v2 = gray_noise[1:, :].ravel()[:sample_size]
        autocorr_v = float(np.corrcoef(lag_v1, lag_v2)[0, 1]) if len(lag_v1) > 10 else 0.0

        avg_autocorr = float((autocorr_h + autocorr_v) / 2.0)
        metrics['avg_autocorrelation'] = round(avg_autocorr, 4)

        # --- 4. Symmetrical Calibrated Scoring Model ---
        sig = Signals(50.0)

        # Poisson-Gaussian model: Real cameras show positive correlation between light and noise
        if poisson_corr > 0.30:
            sig.add(-22, "Ruído cresce com o brilho (modelo Poisson-Gaussiano forte, típico de sensor)")
        elif poisson_corr > 0.15:
            sig.add(-12, "Ruído cresce moderadamente com o brilho (compatível com sensor)")
        elif poisson_corr < -0.10:
            sig.add(18, "Ruído diminui com o brilho — comportamento fisicamente implausível")
        elif poisson_corr < 0.03:
            sig.add(8, "Ruído não varia com o brilho (sem assinatura Poisson-Gaussiana)")

        # Channel Correlation: Real Bayer sensors correlate R, G, B noise between 0.35 and 0.85
        if 0.35 <= avg_channel_corr <= 0.85:
            sig.add(-12, "Correlação de ruído entre canais RGB compatível com demosaicing Bayer")
        elif avg_channel_corr < 0.15:
            sig.add(15, "Ruído dos canais RGB quase independente entre si")
        elif avg_channel_corr > 0.96:
            sig.add(12, "Ruído praticamente idêntico nos três canais (monocromático)")

        # Noise Magnitude: Unnaturally zero noise vs realistic sensor grain
        if avg_std < 0.8:
            sig.add(16, "Ruído quase ausente — imagem excessivamente limpa")
        elif avg_std < 1.4:
            sig.add(8, "Ruído de baixa intensidade")
        elif 2.5 <= avg_std <= 8.0:
            sig.add(-8, "Intensidade de ruído típica de granulação de sensor")

        # Spatial Autocorrelation: Diffusion artifacts often introduce spatial blur correlation
        if avg_autocorr > 0.45:
            sig.add(12, "Ruído espacialmente correlacionado (residual suavizado)")
        elif avg_autocorr < 0.12:
            sig.add(-6, "Ruído espacialmente aleatório, como ruído de disparo do sensor")

        final_score = sig.score

        # --- Visualization: High-contrast noise map ---
        noise_norm = (gray_noise - gray_noise.min()) / (gray_noise.max() - gray_noise.min() + 1e-6)
        noise_norm = np.clip((noise_norm - 0.5) * 4.0 + 0.5, 0, 1)

        vis_img = Image.fromarray((noise_norm * 255).astype(np.uint8))
        buffered = io.BytesIO()
        vis_img.save(buffered, format="PNG", optimize=True)
        img_str = base64.b64encode(buffered.getvalue()).decode()

        return {
            'score': final_score,
            'findings': sig.findings(),
            'details': {'metrics': metrics, 'signals': sig.as_details()},
            'visualization': img_str
        }

    except Exception as e:
        return {
            'score': 50,
            # 'failed' sinaliza ao app.py que este resultado NÃO é válido e deve
            # ser excluído do score composto, da concordância e do resumo.
            'failed': True,
            'details': {'metrics': {}, 'error': str(e)},
            'visualization': ''
        }