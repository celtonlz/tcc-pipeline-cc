"""Indicadores de qualidade por exame (ruido perto das cartilagens).

Em tecido mole homogeneo ao redor da cartilagem (faixa de ate 10 voxels em
torno da mascara, fora de cartilagem, esterno e costelas, com media local
5x5x5 entre 20 e 80 HU, tipico de musculo), calcula o desvio-padrao do
residuo HU - media local 3x3x3. E uma estimativa comparativa entre exames
(o ruido de TC e correlacionado, entao o valor absoluto subestima o real).

Tambem informa a fracao desses voxels de musculo acima de 180 e de 130 HU,
que seria contada como "calcificacao" se estivessem na regiao de busca, e a
mediana do HU dentro da mascara de cartilagem (HU de base).

Saida: resultados_lidc/qualidade_exames.csv

Uso: python src/ruido.py
"""
import csv

import numpy as np
from scipy import ndimage

from comum import EXAMES, COSTELAS, RESULTADOS, carregar_ct, carregar_mascara
from refinamento import caixa

SAIDA = RESULTADOS / "qualidade_exames.csv"


def amostra_musculo(nome):
    """Recorte da TC (float), fatias do recorte, mascara de musculo e de
    cartilagem no recorte (a mesma regiao usada na estimativa de ruido)."""
    vol = carregar_ct(nome)
    cart = carregar_mascara(nome, "costal_cartilages")
    osso = carregar_mascara(nome, "sternum")
    for c in COSTELAS:
        osso |= carregar_mascara(nome, c)
    sl = caixa(cart, 14, vol.shape)
    v = vol[sl].astype(np.float32)
    ca, os_ = cart[sl], osso[sl]
    faixa = (ndimage.distance_transform_edt(~ca) <= 10) & ~ca & ~os_
    media5 = ndimage.uniform_filter(v, 5)
    musculo = faixa & (media5 > 20) & (media5 < 80)
    return v, sl, musculo, ca


def main():
    linhas = []
    for nome in EXAMES:
        v, sl, musculo, ca = amostra_musculo(nome)
        resid = (v - ndimage.uniform_filter(v, 3))[musculo]
        sd = float(resid.std() / np.sqrt(1 - 1 / 27))
        hu = v[musculo]
        linhas.append({"exame": nome, "voxels_musculo": int(musculo.sum()),
                       "hu_media_musculo": round(float(hu.mean()), 1),
                       "ruido_sd_hu": round(sd, 1),
                       "fracao_musculo_maior_180": round(float((hu > 180).mean()), 4),
                       "fracao_musculo_maior_130": round(float((hu > 130).mean()), 4),
                       "hu_mediana_cartilagem": float(np.median(v[ca]))})
        print(linhas[-1], flush=True)
    with open(SAIDA, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(linhas[0]))
        w.writeheader()
        w.writerows(linhas)


if __name__ == "__main__":
    main()
