"""Deteccao de contraste venoso na imagem (LIDC-IDRI).

O campo DICOM ContrastBolusAgent veio vazio inclusive em exames com contraste
evidente, entao a conferencia e feita na imagem: mediana
do HU do tecido (-50 a 600 HU) numa caixa central do mediastino (AP de 30% a
55%, esq-dir de 40% a 65%), em cortes de 45% a 65% da altura do volume, a cada
5 cortes. A caixa pega o coracao e os grandes vasos. Sangue sem contraste fica
perto de 40 HU; com contraste, acima de 150 HU. Limite usado: > 100 HU =
contraste.

Saida: resultados_lidc/conversao/contraste.csv

Uso: python src/converter_lidc.py ... e depois
     python src/conferir_contraste.py [lidc0490 ...]   (padrao: todos em dados_lidc/)
"""
import csv
import sys

import numpy as np

from comum import RAIZ

DADOS = RAIZ / "dados_lidc"
SAIDA = RAIZ / "resultados_lidc" / "conversao" / "contraste.csv"
LIMITE_HU = 100


def mediana_mediastino(v):
    zs = range(int(v.shape[0] * 0.45), int(v.shape[0] * 0.65), 5)
    n1, n2 = v.shape[1], v.shape[2]
    caixa = np.concatenate([v[z, int(n1 * .30):int(n1 * .55), int(n2 * .40):int(n2 * .65)].ravel()
                            for z in zs])
    tecido = caixa[(caixa > -50) & (caixa < 600)]
    return float(np.median(tecido)), float(np.percentile(tecido, 75))


def main():
    nomes = sys.argv[1:] or sorted(p.stem for p in DADOS.glob("*.npz"))
    linhas = []
    for nome in nomes:
        med, p75 = mediana_mediastino(np.load(DADOS / f"{nome}.npz")["ct"])
        linhas.append({"exame": nome, "hu_mediana_mediastino": round(med),
                       "hu_p75_mediastino": round(p75),
                       "contraste": "sim" if med > LIMITE_HU else "nao"})
        print(linhas[-1], flush=True)
    antigas = []
    if SAIDA.exists():
        with open(SAIDA, encoding="utf-8") as f:
            antigas = [l for l in csv.DictReader(f) if l["exame"] not in nomes]
    with open(SAIDA, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(linhas[0]))
        w.writeheader()
        w.writerows(sorted(antigas + linhas, key=lambda l: l["exame"]))


if __name__ == "__main__":
    main()
