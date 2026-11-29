"""Inspecao visual dos exames candidatos (triagem, nao e medida).

Para cada exame gera projecoes de maxima intensidade (MIP):
  - coronal da metade anterior do corpo (parede anterior: esterno,
    cartilagens e extremidade anterior das costelas);
  - sagital de uma faixa central (esterno de perfil, fios metalicos).
Grava tambem um registro em texto e uma tabela CSV com numeros simples.

Uso (na pasta do projeto):
    python src/inspecionar_candidatos.py              # os 11 exames do estudo
    python src/inspecionar_candidatos.py lidc0532 lidc0951
"""
import csv
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

RAIZ = Path(__file__).resolve().parent.parent
DADOS = RAIZ / "dados_lidc"
SAIDA = RAIZ / "resultados_lidc" / "inspecao_candidatos"
ESP = 0.8  # mm, espacamento isotropico (LIDC-IDRI convertida)
PADRAO = [
    "lidc0424", "lidc0532", "lidc0554", "lidc0601", "lidc0646", "lidc0648",
    "lidc0655", "lidc0776", "lidc0843", "lidc0869", "lidc0951",
]
JANELA = (-100, 600)  # HU, janela de exibicao das projecoes


def limites_do_corpo(vol):
    """Indices anterior e posterior do corpo no eixo anteroposterior.

    Eixos do array: (axial, anteroposterior, esquerda-direita); o indice 0
    do eixo anteroposterior e o lado anterior (conversao validada).
    """
    corpo = (vol > -500).sum(axis=(0, 2))
    idx = np.where(corpo > 0.02 * corpo.max())[0]
    return int(idx[0]), int(idx[-1])


def analisar(nome):
    vol = np.load(DADOS / f"{nome}.npz")["ct"]
    ant, post = limites_do_corpo(vol)
    meio = (ant + post) // 2
    centro = vol.shape[2] // 2
    faixa = int(round(30 / ESP))  # +-30 mm em torno do plano central

    mip_coronal = vol[:, ant:meio, :].max(axis=1)
    mip_sagital = vol[:, :, centro - faixa:centro + faixa].max(axis=2)

    info = {
        "exame": nome,
        "formato": "x".join(str(n) for n in vol.shape),
        "dtype": str(vol.dtype),
        "hu_min": int(vol.min()),
        "hu_max": int(vol.max()),
        "anterior_idx": ant,
        "posterior_idx": post,
        # voxels no teto da escala (1000 HU): osso denso ou metal
        "voxels_1000hu_metade_anterior": int((vol[:, ant:meio, :] >= 1000).sum()),
        "voxels_1000hu_total": int((vol >= 1000).sum()),
    }
    return info, mip_coronal, mip_sagital


def main():
    nomes = sys.argv[1:] or PADRAO
    SAIDA.mkdir(parents=True, exist_ok=True)
    infos, figuras = [], []
    for nome in nomes:
        info, cor, sag = analisar(nome)
        infos.append(info)
        figuras.append((nome, cor, sag))
        print(info)

        # figura individual, maior, para olhar os detalhes
        fig, eixos = plt.subplots(1, 2, figsize=(12, 7),
                                  gridspec_kw={"width_ratios": [cor.shape[1], sag.shape[1]]})
        eixos[0].imshow(cor, cmap="gray", vmin=JANELA[0], vmax=JANELA[1])
        eixos[0].set_title(f"{nome}: MIP Coronal da Metade Anterior")
        eixos[1].imshow(sag, cmap="gray", vmin=JANELA[0], vmax=JANELA[1])
        eixos[1].set_title("MIP Sagital (Faixa Central de 60 mm)")
        for e in eixos:
            e.axis("off")
        fig.tight_layout()
        fig.savefig(SAIDA / f"{nome}_mip.png", dpi=150)
        plt.close(fig)

    # painel comparativo (16 cm de largura)
    n = len(figuras)
    fig, eixos = plt.subplots(1, n, figsize=(16 / 2.54, 5.5 / 2.54 * 1.2), squeeze=False)
    for e, (nome, cor, _) in zip(eixos[0], figuras):
        e.imshow(cor, cmap="gray", vmin=JANELA[0], vmax=JANELA[1])
        e.set_title(nome, fontsize=9)
        e.axis("off")
    fig.tight_layout()
    fig.savefig(SAIDA / "painel_mip_coronal.png", dpi=300)
    fig.savefig(SAIDA / "painel_mip_coronal.pdf")
    plt.close(fig)

    with open(SAIDA / "inspecao.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(infos[0]))
        w.writeheader()
        w.writerows(infos)
    with open(SAIDA / "inspecao.log", "w", encoding="utf-8") as f:
        f.write(f"Janela de exibicao: {JANELA} HU; espacamento {ESP} mm\n")
        for info in infos:
            f.write(", ".join(f"{k}={v}" for k, v in info.items()) + "\n")
    print(f"Arquivos gravados em {SAIDA}")


if __name__ == "__main__":
    main()
