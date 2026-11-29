"""Prepara o kit de validacao manual: volume e cortes de referencia para a
anotacao no 3D Slicer.

Para cada exame de validacao:
- escolhe 4 cortes axiais em que o volume acumulado da mascara refinada
  (de cima para baixo) atinge 20%, 40%, 60% e 80% do total;
- copia o volume de TC em NIfTI usado na segmentacao para
  validacao_lidc/<exame>/<exame>.nii.gz (mesma conversao e mesma afim), conferindo
  que a grade e igual a da mascara refinada e que os valores batem com o .npz;
- grava uma figura de referencia so com a TC dos 4 cortes (sem mascaras),
  para o anotador confirmar que esta no corte certo.

A mascara do TotalSegmentator e a refinada NAO vao para validacao_lidc/, para a
anotacao ser feita sem ver a resposta do modelo.

Indices: no array (axial, AP, esq-dir) o corte axial e o indice z; no NIfTI
(esq-dir, AP, axial) e o terceiro indice, k = z. A posicao S (mm) que o
Slicer mostra vem da afim: S = -0,8 * k. O Slicer conta o eixo axial ao
contrario: K do Slicer = (numero de cortes - 1) - k;
cortes.csv e a figura trazem o S e o K do Slicer.

Exames de validacao: src/comum.py (EXAMES_VALIDACAO; pasta validacao_lidc/).

Saidas (PASTA_VALIDACAO = validacao_lidc/; dados locais, fora do repositorio):
    <PASTA_VALIDACAO>/cortes.csv
    <PASTA_VALIDACAO>/<exame>/<exame>.nii.gz e cortes_<exame>.png
    <RESULTADOS>/validacao/preparacao.log

Uso: python src/preparar_validacao.py
"""
import csv
import shutil

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np

from comum import (EXAMES_VALIDACAO, PASTA_VALIDACAO, RESULTADOS, caminho_nifti,
                   carregar_ct, pasta_exame)

EXAMES_VAL = EXAMES_VALIDACAO
FRACOES = (0.2, 0.4, 0.6, 0.8)
PASTA_VAL = PASTA_VALIDACAO
MIN_VOXELS = 200   # aviso se um corte escolhido tiver menos voxels da refinada
SAIDA_LOG = RESULTADOS / "validacao" / "preparacao.log"


def cortes_por_volume(por_corte):
    """Cortes em que o volume acumulado da refinada (de cima para baixo, k
    crescente) atinge cada fracao do total.

    O acumulado e interpolado linearmente entre os cortes com voxels (posicao
    fracionaria de k) e arredondado para o corte mais proximo.
    """
    ks = np.nonzero(por_corte)[0]
    acumulado = np.cumsum(por_corte[ks])
    total = acumulado[-1]
    return [int(np.floor(np.interp(f * total, acumulado, ks) + 0.5)) for f in FRACOES]


def registrar(log, texto):
    print(texto, flush=True)
    log.write(texto + "\n")


def main():
    PASTA_VAL.mkdir(exist_ok=True)
    SAIDA_LOG.parent.mkdir(parents=True, exist_ok=True)
    linhas = []
    with open(SAIDA_LOG, "w", encoding="utf-8") as log:
        for nome in EXAMES_VAL:
            ref = nib.load(pasta_exame(nome) / "refinamento" / "refinada.nii.gz")
            refinada = np.asarray(ref.dataobj) > 0          # (esq-dir, AP, axial)
            por_corte = refinada.sum(axis=(0, 1))
            ks = np.nonzero(por_corte)[0]
            k0, k1 = int(ks[0]), int(ks[-1])
            cortes = cortes_por_volume(por_corte)

            # volume de TC: o mesmo NIfTI que entrou no TotalSegmentator
            origem = caminho_nifti(nome)
            destino = PASTA_VAL / nome / f"{nome}.nii.gz"
            destino.parent.mkdir(exist_ok=True)
            shutil.copy2(origem, destino)
            img = nib.load(destino)
            vol = np.asarray(img.dataobj)
            assert img.shape == ref.shape, f"{nome}: shape difere da refinada"
            assert np.allclose(img.affine, ref.affine), f"{nome}: afim difere da refinada"
            assert np.array_equal(vol, carregar_ct(nome).transpose(2, 1, 0)), \
                f"{nome}: valores do NIfTI diferem do .npz"

            registrar(log, f"{nome}: shape NIfTI {img.shape}, extensao axial da "
                           f"refinada k = {k0} a {k1}, {int(por_corte.sum())} voxels; grade e valores conferidos")
            n_cortes = img.shape[2]
            for f, k in zip(FRACOES, cortes):
                s_mm = float((img.affine @ [0, 0, k, 1])[2])
                n = int(refinada[:, :, k].sum())
                k_slicer = n_cortes - 1 - k
                if n < MIN_VOXELS:
                    registrar(log, f"  AVISO: {nome} {f:.0%} tem so {n} voxels da refinada (< {MIN_VOXELS})")
                registrar(log, f"  {f:.0%}: corte k = {k} (array z = {k}; K do Slicer = {k_slicer}), "
                               f"S = {s_mm:.1f} mm, voxels da refinada no corte = {n}, acumulado ate o corte = {int(por_corte[:k + 1].sum() / por_corte.sum() * 1000) / 10}%")
                linhas.append({"exame": nome, "fracao": f, "corte_array_z": k,
                               "corte_nifti_k": k, "s_mm": round(s_mm, 1),
                               "k_slicer": k_slicer, "n_cortes": n_cortes,
                               "k_inicio_refinada": k0, "k_fim_refinada": k1})

            # figura de referencia (so TC, orientacao radiologica como no Slicer)
            fig, eixos = plt.subplots(1, 4, figsize=(16, 4.6))
            for e, f, k in zip(eixos, FRACOES, cortes):
                e.imshow(vol[:, :, k].T, cmap="gray", vmin=-160, vmax=240,
                         interpolation="nearest")
                e.set_title(f"{nome}  {f:.0%}\nS = {-0.8 * k:.1f} mm   (K do Slicer = "
                            f"{vol.shape[2] - 1 - k})", fontsize=10)
                e.text(0.02, 0.5, "D", color="yellow", transform=e.transAxes, va="center")
                e.text(0.96, 0.5, "E", color="yellow", transform=e.transAxes, va="center")
                e.set_axis_off()
            fig.tight_layout()
            fig.savefig(destino.parent / f"cortes_{nome}.png", dpi=110)
            plt.close(fig)

    with open(PASTA_VAL / "cortes.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(linhas[0]))
        w.writeheader()
        w.writerows(linhas)


if __name__ == "__main__":
    main()
