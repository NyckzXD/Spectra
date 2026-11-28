import numpy as np
from PIL import Image

from ._signals import Signals


def analyze_statistical(image_path: str) -> dict:
    """
    Statistical analysis of image pixel distributions, color physics, and texture.
    Features evaluated:
    - Scale-invariant Benford's Law adherence on gradient magnitudes
    - Chromatic saturation distribution & non-physical color dynamics
    - Gray-Level Co-occurrence Matrix (GLCM) texture homogeneity and contrast
    - Shannon entropy across color channels
    Returns: {'score': int, 'details': {...}, 'histogram_data': {'r':[], 'g':[], 'b':[]}}
    """
    try:
        with Image.open(image_path) as src:
            arr_rgb = np.array(src.convert('RGB'))
        h, w, _ = arr_rgb.shape

        metrics = {}
        down_hists = {'r': [], 'g': [], 'b': []}

        total_entropy = 0

        # --- 1. Per-Channel Statistics & Histograms ---
        # Tudo sai de um único bincount por canal (uint8 → 256 contagens). Dá o
        # mesmo resultado de np.histogram, np.mean e np.std, que percorriam a
        # imagem inteira 4 vezes por canal (~1 s numa foto de 18 MP).
        levels = np.arange(256, dtype=np.float64)
        for c, color in enumerate(['r', 'g', 'b']):
            channel = arr_rgb[:, :, c]
            hist = np.bincount(channel.ravel(), minlength=256)

            # Histograms for UI visualization (32 bins de 8 níveis)
            down_hists[color] = hist.reshape(32, 8).sum(axis=1).tolist()

            # Shannon Entropy
            n = hist.sum()
            probs = hist / n
            nz = probs[probs > 0]
            entropy = float(-np.sum(nz * np.log2(nz)))

            total_entropy += entropy

            mean = float(np.dot(probs, levels))
            std = float(np.sqrt(np.dot(probs, (levels - mean) ** 2)))
            metrics[f'{color}_entropy'] = round(entropy, 4)
            metrics[f'{color}_mean'] = round(mean, 2)
            metrics[f'{color}_std'] = round(std, 2)

        avg_entropy = float(total_entropy / 3.0)
        metrics['avg_entropy'] = round(avg_entropy, 4)

        # --- 2. Scale-Invariant Benford's Law on Image Gradients ---
        # Convert to grayscale
        # float32 em vez de float64: a análise roda na resolução original, e em
        # float64 os arrays intermediários passavam de 2 GB numa foto de 50 MP.
        gray = (np.float32(0.299) * arr_rgb[:, :, 0] + np.float32(0.587) * arr_rgb[:, :, 1]
                + np.float32(0.114) * arr_rgb[:, :, 2])
        dy, dx = np.gradient(gray)
        grad_mag = np.hypot(dx, dy, out=dx)  # reaproveita o buffer de dx
        del dx, dy

        # First digit analysis with scale invariance (Total Absolute Deviation)
        flat_grad = grad_mag.ravel()
        non_zero_grad = flat_grad[flat_grad >= 1.0]
        del grad_mag, flat_grad

        if len(non_zero_grad) > 500:
            # Contagem do primeiro dígito em blocos e em float64: mesmo resultado
            # do cálculo vetorizado de uma vez, sem os ~6 arrays float64/int64 do
            # tamanho da imagem (eram ~2 GB de pico numa foto de 48 MP).
            actual_counts = np.zeros(9, dtype=np.int64)
            chunk = 1 << 22
            for start in range(0, len(non_zero_grad), chunk):
                vals = non_zero_grad[start:start + chunk].astype(np.float64)
                log10_vals = np.floor(np.log10(vals))
                first_digits = np.floor(vals / (10.0 ** log10_vals)).astype(np.int64)
                first_digits = np.clip(first_digits, 1, 9)
                actual_counts += np.bincount(first_digits, minlength=10)[1:10]
            total_valid = np.sum(actual_counts)

            actual_probs = actual_counts / total_valid
            expected_probs = np.log10(1.0 + 1.0 / np.arange(1, 10))

            # Scale-invariant Total Absolute Deviation (TAD)
            benford_dev = float(np.sum(np.abs(actual_probs - expected_probs)))
            # Correlation with Benford curve
            benford_corr = float(np.corrcoef(actual_probs, expected_probs)[0, 1])
        else:
            actual_probs = np.zeros(9)
            expected_probs = np.log10(1.0 + 1.0 / np.arange(1, 10))
            benford_dev = 0.04
            benford_corr = 0.95

        metrics['benford_deviation'] = round(benford_dev, 4)
        metrics['benford_correlation'] = round(benford_corr, 4)

        # --- 3. Color Saturation & Chromatic Physics (HSV analysis) ---
        # Modern diffusion generators (Midjourney v6, SDXL, Flux) produce distinctive
        # non-physical hyper-saturation in highlights and midtones
        # Mesmo valor de delta / (max_c + 1e-6) (quando max_c == 0, delta também
        # é 0), mas com operações in-place em vez de 5 arrays float32 temporários.
        max_c = np.max(arr_rgb, axis=2)
        saturation = (max_c - np.min(arr_rgb, axis=2)).astype(np.float32)
        del arr_rgb, channel  # channel é uma view de arr_rgb
        denom = max_c.astype(np.float32)
        del max_c
        denom += np.float32(1e-6)
        saturation /= denom
        del denom

        sat_mean = float(np.mean(saturation))
        sat_p90 = float(np.percentile(saturation, 90))
        sat_std = float(np.std(saturation))

        metrics['sat_mean'] = round(sat_mean, 4)
        metrics['sat_p90'] = round(sat_p90, 4)
        metrics['sat_std'] = round(sat_std, 4)

        # --- 4. GLCM Texture & Homogeneity Analysis ---
        # Quantize to 32 levels for rapid robust GLCM computation
        gray_uint8 = np.clip((gray / (gray.max() + 1e-6) * 31), 0, 31).astype(np.uint8)
        num_levels = 32

        # bincount dá o mesmo resultado de np.add.at, muito mais rápido em imagens grandes.
        left = gray_uint8[:, :-1].ravel().astype(np.uint16)
        right = gray_uint8[:, 1:].ravel()
        glcm_h = np.bincount(left * num_levels + right,
                             minlength=num_levels * num_levels).reshape(num_levels, num_levels)
        del left, right

        glcm_sum = glcm_h.sum()
        if glcm_sum > 0:
            glcm_norm = glcm_h / glcm_sum
            i_idx, j_idx = np.meshgrid(np.arange(num_levels), np.arange(num_levels), indexing='ij')

            glcm_contrast = float(np.sum(glcm_norm * (i_idx - j_idx) ** 2))
            glcm_homogeneity = float(np.sum(glcm_norm / (1.0 + np.abs(i_idx - j_idx))))
            glcm_energy = float(np.sum(glcm_norm ** 2))
        else:
            glcm_contrast = 15.0
            glcm_homogeneity = 0.5
            glcm_energy = 0.005

        metrics['glcm_contrast'] = round(glcm_contrast, 4)
        metrics['glcm_homogeneity'] = round(glcm_homogeneity, 4)
        metrics['glcm_energy'] = round(glcm_energy, 6)

        # --- 5. Symmetrical Calibrated Scoring Model ---
        sig = Signals(50.0)

        # Benford's Law adherence: Natural gradients adhere closely (benford_dev < 0.04, corr > 0.98)
        if benford_dev < 0.030 and benford_corr > 0.985:
            sig.add(-16, "Gradientes aderem fortemente à Lei de Benford")
        elif benford_dev < 0.050 and benford_corr > 0.96:
            sig.add(-8, "Gradientes aderem à Lei de Benford")
        elif benford_dev > 0.12 or benford_corr < 0.90:
            sig.add(16, "Gradientes se desviam fortemente da Lei de Benford")
        elif benford_dev > 0.08:
            sig.add(8, "Gradientes se desviam da Lei de Benford")

        # Saturation Dynamics: AI models often exhibit extreme cinematic saturation profiles
        if sat_p90 > 0.85 and sat_mean > 0.55:
            sig.add(14, "Saturação de cor extrema na maior parte da imagem")
        elif sat_p90 < 0.65 and sat_mean < 0.35:
            sig.add(-10, "Saturação de cor moderada, típica de captura óptica")

        # GLCM Homogeneity vs Contrast: Overly smooth/plastic AI textures
        if glcm_homogeneity > 0.75 and glcm_energy > 0.015:
            sig.add(14, "Textura muito homogênea e lisa (GLCM)")
        elif glcm_contrast > 25.0:
            sig.add(-8, "Textura fina com alto contraste local (GLCM)")

        # Entropy balance
        if avg_entropy > 7.5:
            sig.add(-6, "Entropia de canal alta (ampla variedade tonal)")
        elif avg_entropy < 6.0:
            sig.add(10, "Entropia de canal baixa (faixa tonal reduzida)")

        final_score = sig.score

        return {
            'score': final_score,
            'findings': sig.findings(),
            'details': {
                'metrics': metrics,
                'signals': sig.as_details(),
                'benford_actual': actual_probs.tolist(),
                'benford_expected': expected_probs.tolist()
            },
            'histogram_data': down_hists
        }

    except Exception as e:
        return {
            'score': 50,
            # 'failed' sinaliza ao app.py que este resultado NÃO é válido e deve
            # ser excluído do score composto, da concordância e do resumo.
            'failed': True,
            'details': {'metrics': {}, 'benford_actual': [], 'benford_expected': [], 'error': str(e)},
            'histogram_data': {'r': [], 'g': [], 'b': []}
        }
