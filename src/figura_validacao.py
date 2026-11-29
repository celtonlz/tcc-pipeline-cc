"""Figura da validacao manual (contornos da anotacao e da mascara refinada).
"""
import csv

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
from matplotlib.lines import Line2D

from comum import ESP, RESULTADOS, pasta_exame
from validacao_dice import PASTA_VAL, alinhar

SAIDA = RESULTADOS / "figuras"
CM = 1 / 2.54
LARGURA = 16 * CM
FONTE = 8
MARGEM_MM = 8.0
JANELA = (200 - 400, 200 + 400)    # W 800 / L 200
COR_ANOT = "#22d3ee"               # anotacao manual (ciano)
COR_REF = "#ff8c00"                # mascara refinada (laranja)
AMPLIA = 8


def escolher_cortes():
    """{exame: (fracao, k, dice)} com o Dice mais proximo da mediana do exame."""
    por_exame = {}
    with open(RESULTADOS / "validacao" / "dice.csv", encoding="utf-8") as f:
        for l in csv.DictReader(f):
            if l["nivel"] == "corte" and l["dice"] != "":
                a, b, i = (int(l[c]) for c in ("voxels_anotacao", "voxels_refinada",
                                               "voxels_intersecao"))
                por_exame.setdefault(l["exame"], []).append(
                    (float(l["fracao"]), int(l["corte_nifti_k"]), 2 * i / (a + b)))
    escolha = {}
    for exame, cortes in por_exame.items():
        med = np.median([d for _, _, d in cortes])
        # menor distancia a mediana; empate -> menor Dice
        escolha[exame] = min(cortes, key=lambda c: (round(abs(c[2] - med), 9), c[2]))
    return escolha


def dados_corte(exame, k):
    """TC, anotacao e refinada do corte k, como (AP, esq-dir) do NIfTI."""
    ct = nib.load(PASTA_VAL / exame / f"{exame}.nii.gz")
    ref = nib.load(pasta_exame(exame) / "refinamento" / "refinada.nii.gz")
    anot = alinhar(nib.load(PASTA_VAL / exame / "anotacao.nii.gz"), ref,
                   lambda *a, **kw: None, exame)
    assert anot is not None and ct.shape == ref.shape
    assert np.allclose(ct.affine, ref.affine)
    # NIfTI (esq-dir, AP, axial): i = 0 e o lado direito do paciente e j = 0 o
    # anterior; transposto fica (AP, esq-dir), radiologico, anterior em cima
    return (np.asarray(ct.dataobj[:, :, k]).T, (anot[:, :, k] > 0).T,
            (np.asarray(ref.dataobj[:, :, k]) > 0).T)


def contorno(eixo, mascara, y0, x0, cor):
    m = np.kron(mascara.astype(np.uint8), np.ones((AMPLIA, AMPLIA), np.uint8))
    ys = y0 - 0.5 + (np.arange(m.shape[0]) + 0.5) / AMPLIA
    xs = x0 - 0.5 + (np.arange(m.shape[1]) + 0.5) / AMPLIA
    eixo.contour(xs, ys, m, levels=[0.5], colors=cor, linewidths=0.8)


def main():
    SAIDA.mkdir(parents=True, exist_ok=True)
    escolha = escolher_cortes()
    margem = int(round(MARGEM_MM / ESP))
    paineis = []
    for exame, (fracao, k, dice) in escolha.items():
        ct, anot, ref = dados_corte(exame, k)
        ys, xs = np.nonzero(anot | ref)
        caixa = [ys.min() - margem, ys.max() + 1 + margem,
                 xs.min() - margem, xs.max() + 1 + margem]
        paineis.append((exame, fracao, k, dice, ct, anot, ref, caixa))
        print(f"{exame}: corte de {fracao:.0%} (k = {k}), Dice {dice:.3f}")

    # mesma largura (mm) em todos: a maior caixa, centrada em cada uma
    larg = max(c[3] - c[2] for *_, c in paineis)
    for p in paineis:
        c, n = p[7], p[4].shape[1]
        centro = (c[2] + c[3]) // 2
        c[2] = int(np.clip(centro - larg // 2, 0, n - larg))
        c[3] = c[2] + larg

    m, rotulo, leg = 0.02, 0.17, 0.22          # polegadas
    escala = (LARGURA - 2 * m) / larg          # polegadas por voxel
    alturas = [(p[7][1] - p[7][0]) * escala for p in paineis]
    alt_fig = sum(alturas) + len(paineis) * rotulo + leg + m

    plt.rcParams.update({"font.size": FONTE, "pdf.fonttype": 42})
    fig = plt.figure(figsize=(LARGURA, alt_fig))
    y = alt_fig - m
    for i, ((exame, fracao, k, dice, ct, anot, ref, c), h) in enumerate(zip(paineis, alturas)):
        y -= rotulo
        dice_txt = f"{dice:.3f}".replace(".", ",")
        fig.text(m / LARGURA, (y + 0.04) / alt_fig,
                 f"({'abc'[i]}) {exame}, Corte de {fracao:.0%} (Dice = {dice_txt})",
                 ha="left", va="bottom")
        y -= h
        e = fig.add_axes([m / LARGURA, y / alt_fig, (LARGURA - 2 * m) / LARGURA, h / alt_fig])
        y0, y1, x0, x1 = c
        e.imshow(ct[y0:y1, x0:x1], cmap="gray", vmin=JANELA[0], vmax=JANELA[1],
                 interpolation="nearest", extent=(x0 - 0.5, x1 - 0.5, y1 - 0.5, y0 - 0.5))
        contorno(e, anot[y0:y1, x0:x1], y0, x0, COR_ANOT)
        contorno(e, ref[y0:y1, x0:x1], y0, x0, COR_REF)
        e.set_xlim(x0 - 0.5, x1 - 0.5)
        e.set_ylim(y1 - 0.5, y0 - 0.5)
        e.set_axis_off()
        if i == 0:
            for xt, ha, letra in ((0.01, "left", "D"), (0.99, "right", "E")):
                e.text(xt, 0.5, letra, transform=e.transAxes, ha=ha, va="center",
                       color="white")
            # barra de 10 mm no canto inferior direito
            xb = x1 - 0.5 - 6 / ESP - 10 / ESP
            yb = y1 - 0.5 - 2 / ESP
            e.plot([xb, xb + 10 / ESP], [yb, yb], color="white", lw=1.2,
                   solid_capstyle="butt")
            e.text(xb + 5 / ESP, yb - 0.8 / ESP, "10 mm", color="white",
                   ha="center", va="bottom")

    itens = [Line2D([], [], color=COR_ANOT, lw=1.2, label="Anotação manual"),
             Line2D([], [], color=COR_REF, lw=1.2, label="Máscara refinada")]
    fig.legend(handles=itens, loc="lower center", bbox_to_anchor=(0.5, 0.0), ncol=2,
               frameon=False, fontsize=FONTE, handlelength=2.0, columnspacing=2.5)
    for ext in ("pdf", "png"):
        fig.savefig(SAIDA / f"validacao_contornos.{ext}", dpi=300)
    plt.close(fig)
    print(f"Figura gravada: {SAIDA / 'validacao_contornos'}.pdf/.png "
          f"({LARGURA / CM:.1f} x {alt_fig / CM:.1f} cm)")


if __name__ == "__main__":
    main()
