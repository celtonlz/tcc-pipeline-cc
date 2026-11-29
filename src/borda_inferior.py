"""Acrescenta ao resultados_lidc/medidas.csv as colunas de truncamento pela borda
inferior do volume, sem recalcular o refinamento.

Colunas (so na linha do total de cada exame; vazias nas linhas por lado):
    toca_borda_inferior       sim/nao: a refinada tem voxels no ultimo corte
    voxels_ultimo_corte       voxels da refinada no ultimo corte do volume
    extensao_craniocaudal_mm  do primeiro ao ultimo corte com refinada,
                              inclusive: (k1 - k0 + 1) x 0,8 mm

Le a mascara refinada gravada pelo src/refinamento.py
(resultados_lidc/<exame>/refinamento/refinada.nii.gz). As demais colunas do CSV
sao copiadas como texto, sem alteracao (o script confere isso). O
src/refinamento.py calcula as mesmas colunas com a mesma funcao, caso o
refinamento seja rodado de novo.

Uso: python src/borda_inferior.py
"""
import csv

import nibabel as nib
import numpy as np

from comum import RESULTADOS, VOL_VOXEL_MM3, pasta_exame
from refinamento import COLUNAS_BORDA, borda_inferior

CAMINHO = RESULTADOS / "medidas.csv"


def main():
    with open(CAMINHO, encoding="utf-8") as f:
        leitor = csv.DictReader(f)
        originais = [c for c in leitor.fieldnames if c not in COLUNAS_BORDA]
        linhas = list(leitor)
    antes = [{c: l[c] for c in originais} for l in linhas]

    for linha in linhas:
        if linha["lado"] != "total":
            linha.update({c: "" for c in COLUNAS_BORDA})
            continue
        nome = linha["exame"]
        img = nib.load(pasta_exame(nome) / "refinamento" / "refinada.nii.gz")
        refinada = np.asarray(img.dataobj).transpose(2, 1, 0) > 0   # (axial, AP, esq-dir)
        por_corte = refinada.sum(axis=(1, 2))
        # confere que e a mesma mascara que gerou o volume do CSV
        ml = round(float(por_corte.sum()) * VOL_VOXEL_MM3 / 1000, 2)
        assert abs(ml - float(linha["vol_refinada_ml"])) < 0.006, \
            f"{nome}: refinada gravada ({ml} mL) difere do CSV ({linha['vol_refinada_ml']})"
        linha.update(borda_inferior(por_corte, 0, refinada.shape[0]))
        print(nome, {c: linha[c] for c in COLUNAS_BORDA}, flush=True)

    assert antes == [{c: l[c] for c in originais} for l in linhas], "coluna original alterada"
    with open(CAMINHO, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=originais + COLUNAS_BORDA)
        w.writeheader()
        w.writerows(linhas)


if __name__ == "__main__":
    main()
