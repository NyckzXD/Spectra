#!/usr/bin/env python3
"""
build_clip_prototypes.py — Treina os protótipos CLIP a partir do dataset rotulado.

O que faz:
  1. Lê as imagens de dataset/Real/ e dataset/AI/ (ou das pastas indicadas)
  2. Separa uma parte de cada classe para validação (--holdout, padrão 25%)
  3. Extrai o embedding CLIP ViT-B/32 de cada imagem
  4. Calcula o centroide (média dos embeddings) de cada classe, só com o treino
  5. Mede a acurácia nas imagens separadas, que o protótipo nunca viu
  6. Salva em models/clip_prototypes.npz, junto com o SHA-1 das imagens de
     treino (train_hashes), para o calibrate.py não avaliar o CLIP nelas

Como usar:
  pip install open-clip-torch      (primeira vez)
  python build_clip_prototypes.py  (rode após adicionar imagens ao dataset)
  python build_clip_prototypes.py --real-dir outra/real --ai-dir outra/ai --holdout 0.3

A divisão treino/validação é determinística (pelo hash de cada arquivo): a
mesma imagem cai sempre do mesmo lado, mesmo depois de adicionar imagens novas.

Quanto mais imagens e mais variadas as fontes (Midjourney, SDXL, Flux,
DALL-E, fotos de câmeras diferentes), mais robusto fica o protótipo.
"""
import argparse
import hashlib
import os
import sys

import numpy as np
from PIL import Image

# Paths
_HERE = os.path.dirname(os.path.abspath(__file__))
REAL_DIR = os.path.join(_HERE, 'dataset', 'Real')
AI_DIR = os.path.join(_HERE, 'dataset', 'AI')
MODELS_DIR = os.path.join(_HERE, 'models')
PROTOTYPES_PATH = os.path.join(MODELS_DIR, 'clip_prototypes.npz')

IMAGE_EXTENSIONS = {'.jpg', '.jpeg', '.png', '.webp', '.bmp', '.tiff', '.tif'}


def list_images(directory: str):
    if not os.path.isdir(directory):
        raise FileNotFoundError(f"Diretório não encontrado: {directory}")
    paths = []
    for name in sorted(os.listdir(directory)):
        if os.path.splitext(name)[1].lower() in IMAGE_EXTENSIONS:
            paths.append(os.path.join(directory, name))
    return paths


def file_sha1(path: str) -> str:
    h = hashlib.sha1()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def split_holdout(paths, fraction):
    """Divide em (treino, validação) pelo hash do conteúdo — estável entre execuções."""
    train, holdout = [], []
    for path in paths:
        sha1 = file_sha1(path)
        bucket = int(sha1[:8], 16) / 0xFFFFFFFF
        (holdout if bucket < fraction else train).append((path, sha1))
    # Garante pelo menos uma imagem de validação quando há imagens suficientes.
    if fraction > 0 and not holdout and len(train) >= 4:
        holdout.append(train.pop())
    return train, holdout


def extract_embeddings(items, model, transform):
    """Extract CLIP image embeddings. items: lista de (path, sha1)."""
    import torch

    embeddings, hashes = [], []
    skipped = 0
    for i, (path, sha1) in enumerate(items, 1):
        print(f"  [{i}/{len(items)}] {os.path.basename(path)}", end='', flush=True)
        try:
            with Image.open(path) as src:
                img = src.convert('RGB')
            tensor = transform(img).unsqueeze(0)
            with torch.no_grad():
                feat = model.encode_image(tensor).float()
                feat = feat / feat.norm(dim=-1, keepdim=True)
            embeddings.append(feat[0].cpu().numpy().astype(np.float64))
            hashes.append(sha1)
            print(' ✓')
        except Exception as e:
            print(f' ✗ (skipped: {e})')
            skipped += 1

    if skipped:
        print(f"  Aviso: {skipped} imagem(ns) ignorada(s).")
    return (np.array(embeddings) if embeddings else np.zeros((0, 512))), hashes


def nearest_centroid_accuracy(real_embeddings, ai_embeddings, real_centroid, ai_centroid):
    """Acurácia do classificador 'centroide mais próximo' num conjunto de embeddings."""
    real_c = real_centroid / (np.linalg.norm(real_centroid) + 1e-8)
    ai_c = ai_centroid / (np.linalg.norm(ai_centroid) + 1e-8)

    correct, total = 0, 0

    for emb in real_embeddings:
        if np.dot(emb, real_c) >= np.dot(emb, ai_c):
            correct += 1
        total += 1

    for emb in ai_embeddings:
        if np.dot(emb, ai_c) > np.dot(emb, real_c):
            correct += 1
        total += 1

    return correct, total


def main():
    parser = argparse.ArgumentParser(description='Gera os protótipos CLIP do Spectra')
    parser.add_argument('--real-dir', default=REAL_DIR, help='Pasta com fotos reais')
    parser.add_argument('--ai-dir', default=AI_DIR, help='Pasta com imagens de IA')
    parser.add_argument('--holdout', type=float, default=0.25,
                        help='Fração de cada classe reservada para validação (0 desativa). Padrão: 0.25')
    args = parser.parse_args()
    if not 0.0 <= args.holdout < 0.9:
        parser.error('--holdout deve estar entre 0 e 0.9')

    # --- Check open_clip ---
    try:
        import open_clip
    except ImportError:
        print("ERRO: open-clip-torch não está instalado.")
        print("Instale com: pip install open-clip-torch")
        sys.exit(1)

    # --- List dataset ---
    try:
        real_paths = list_images(args.real_dir)
        ai_paths = list_images(args.ai_dir)
    except FileNotFoundError as e:
        print(f"ERRO: {e}")
        sys.exit(1)

    print(f"Dataset: {len(real_paths)} imagens reais, {len(ai_paths)} imagens de IA")

    if len(real_paths) < 3 or len(ai_paths) < 3:
        print("AVISO: dataset muito pequeno (<3 por classe).")
        print("Os protótipos serão instáveis. Recomendado: 30+ por classe.")

    real_train, real_hold = split_holdout(real_paths, args.holdout)
    ai_train, ai_hold = split_holdout(ai_paths, args.holdout)
    if len(real_train) < 2 or len(ai_train) < 2:
        print("AVISO: poucas imagens para separar validação; usando todas no treino.")
        real_train, real_hold = real_train + real_hold, []
        ai_train, ai_hold = ai_train + ai_hold, []
    print(f"Treino: {len(real_train)} reais + {len(ai_train)} IA | "
          f"Validação: {len(real_hold)} reais + {len(ai_hold)} IA")

    # --- Load model ---
    print("\nCarregando CLIP ViT-B/32 (openai)...")
    print("(Primeira execução baixa ~350MB e cacheia em ~/.cache/clip)")
    model, _, transform = open_clip.create_model_and_transforms(
        'ViT-B-32', pretrained='openai'
    )
    model.eval()
    print("Modelo carregado.\n")

    # --- Extract embeddings ---
    print("Extraindo embeddings das imagens reais (treino)...")
    real_embeddings, real_hashes = extract_embeddings(real_train, model, transform)

    print("\nExtraindo embeddings das imagens de IA (treino)...")
    ai_embeddings, ai_hashes = extract_embeddings(ai_train, model, transform)

    if len(real_embeddings) == 0 or len(ai_embeddings) == 0:
        print("\nERRO: não foi possível extrair embeddings de pelo menos uma classe.")
        sys.exit(1)

    hold_real_emb = hold_ai_emb = np.zeros((0, 512))
    if real_hold or ai_hold:
        print("\nExtraindo embeddings das imagens de validação...")
        hold_real_emb, _ = extract_embeddings(real_hold, model, transform)
        hold_ai_emb, _ = extract_embeddings(ai_hold, model, transform)

    # --- Compute centroids ---
    real_centroid = real_embeddings.mean(axis=0)
    ai_centroid = ai_embeddings.mean(axis=0)

    # --- Save ---
    os.makedirs(MODELS_DIR, exist_ok=True)
    np.savez(
        PROTOTYPES_PATH,
        real_centroid=real_centroid.astype(np.float32),
        ai_centroid=ai_centroid.astype(np.float32),
        n_real=np.int64(len(real_embeddings)),
        n_ai=np.int64(len(ai_embeddings)),
        # Quais imagens entraram no treino: o calibrate.py exclui o CLIP nelas.
        train_hashes=np.array(real_hashes + ai_hashes, dtype='U40'),
    )

    # --- Report ---
    correct, total = nearest_centroid_accuracy(real_embeddings, ai_embeddings, real_centroid, ai_centroid)
    print(f"\n{'='*50}")
    print(f"Protótipos salvos em: {PROTOTYPES_PATH}")
    print(f"  Centroide real: {len(real_embeddings)} imagens")
    print(f"  Centroide IA:   {len(ai_embeddings)} imagens")
    print(f"\nAcurácia no treino:    {correct}/{total} = {correct / total:.1%} (otimista)")
    if len(hold_real_emb) + len(hold_ai_emb) > 0:
        c, t = nearest_centroid_accuracy(hold_real_emb, hold_ai_emb, real_centroid, ai_centroid)
        print(f"Acurácia na validação: {c}/{t} = {c / t:.1%} (imagens que o protótipo não viu)")
        if t < 10:
            print("  (validação com menos de 10 imagens — o número oscila muito)")
    else:
        print("Sem validação (--holdout 0): a acurácia acima superestima a real.")
    print(f"{'='*50}")
    print("\nPróximos passos:")
    print("  1. Reinicie o app.py para carregar os novos protótipos")
    print("  2. Rode o calibrate.py: ele exclui o CLIP nas imagens de treino")
    print("  3. Adicione mais imagens ao dataset e rode de novo")


if __name__ == '__main__':
    main()
