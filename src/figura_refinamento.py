"""Figura demonstrativa do refinamento.
"""
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from scipy import ndimage

from comum import COSTELAS, RESULTADOS, carregar_ct, carregar_mascara, pasta_exame
from inspecionar_candidatos import limites_do_corpo
from refinamento import DILATACAO, LIMIAR, MARGEM, caixa

SAIDA = RESULTADOS / "figuras"
CM = 1 / 2.54
LARGURA = 16 * CM       # polegadas
FONTE = 8               # pt, no tamanho final
MARGEM_COR = 30         # voxels em torno da cartilagem na coronal
MARGEM_AX = 12          # voxels em torno da regiao de busca nos cortes

COR = {
    "base": "#39d353",       # mascara do TotalSegmentator (menos osso)
    "regiao": "#22c3d6",     # regiao de busca
    "costelas": "#e0457b",
    "esterno": "#2f7fe7",
    "dentro": "#ffd400",     # calcificacao dentro da mascara
    "fora": "#ff2a2a",       # calcificacao na faixa (fora da mascara)
    "nivel": "#b0b0b0",      # nivel dos cortes axiais
}


def rgba(mascara, cor, alfa=0.9):
    """Camada RGBA com a cor nos voxels da mascara e transparente no resto."""
    camada = np.zeros(mascara.shape + (4,))
    camada[mascara] = matplotlib.colors.to_rgba(cor, alfa)
    return camada


def dados(nome):
    vol = carregar_ct(nome)
    cart = carregar_mascara(nome, "costal_cartilages")
    est = carregar_mascara(nome, "sternum")
    cost = np.zeros_like(cart)
    for c in COSTELAS:
        cost |= carregar_mascara(nome, c)
    img = nib.load(pasta_exame(nome) / "refinamento" / "calcificacao.nii.gz")
    calc = np.asarray(img.dataobj).transpose(2, 1, 0) > 0

    sl = caixa(cart, MARGEM, vol.shape)
    osso = est[sl] | cost[sl]
    base = np.zeros_like(cart)
    regiao = np.zeros_like(cart)
    base[sl] = cart[sl] & ~osso
    regiao[sl] = (ndimage.distance_transform_edt(~cart[sl]) <= DILATACAO) & ~osso
    # confere a coerencia com o refinamento gravado
    n_recalc = int((regiao & (vol > LIMIAR)).sum())
    if n_recalc != int(calc.sum()):
        print(f"AVISO: calcificacao recalculada ({n_recalc}) difere da gravada "
              f"({int(calc.sum())})")
    return vol, base, regiao, cost, est, calc


def main():
    nome = sys.argv[1] if len(sys.argv) > 1 else "lidc0532"
    SAIDA.mkdir(parents=True, exist_ok=True)
    vol, base, regiao, cost, est, calc = dados(nome)

    # --- coronal (recortada em torno da cartilagem) ---
    ant, post = limites_do_corpo(vol)
    meio = (ant + post) // 2
    z0, z1 = [int(i) for i in np.nonzero(base.any(axis=(1, 2)))[0][[0, -1]]]
    x0, x1 = [int(i) for i in np.nonzero(base.any(axis=(0, 1)))[0][[0, -1]]]
    z0, x0 = max(z0 - MARGEM_COR, 0), max(x0 - MARGEM_COR, 0)
    z1, x1 = min(z1 + MARGEM_COR, vol.shape[0]), min(x1 + MARGEM_COR, vol.shape[2])
    mip = vol[z0:z1, ant:meio, x0:x1].max(axis=1)
    dentro_cor = (calc & base)[z0:z1, :, x0:x1].any(axis=1)
    fora_cor = (calc & ~base)[z0:z1, :, x0:x1].any(axis=1)

    # --- cortes axiais (mesmo recorte nos tres, mesma escala) ---
    zs = np.nonzero(base.any(axis=(1, 2)))[0]
    cortes = [int(np.percentile(zs, p)) for p in (25, 50, 75)]
    uniao = regiao[cortes].any(axis=0)
    ys, xs = np.nonzero(uniao)
    ya, yb = max(ys.min() - MARGEM_AX, 0), min(ys.max() + MARGEM_AX, vol.shape[1])
    xa, xb = max(xs.min() - MARGEM_AX, 0), min(xs.max() + MARGEM_AX, vol.shape[2])

    # --- layout em polegadas: alturas da esquerda e da direita iguais ---
    r_cor = mip.shape[0] / mip.shape[1]
    r_ax = (yb - ya) / (xb - xa)
    m, gap, leg = 0.02, 0.05, 0.58
    util = LARGURA - 2 * m - gap
    wr = (util - 2 * gap / r_cor) / (3 * r_ax / r_cor + 1)
    wl = util - wr
    alt = wl * r_cor
    ha = wr * r_ax
    alt_fig = alt + leg + 2 * m

    plt.rcParams.update({"font.size": FONTE, "pdf.fonttype": 42})
    fig = plt.figure(figsize=(LARGURA, alt_fig))

    def eixo(x, y, w, h):
        e = fig.add_axes([x / LARGURA, y / alt_fig, w / LARGURA, h / alt_fig])
        e.set_axis_off()
        return e

    e = eixo(m, leg + m, wl, alt)
    e.imshow(mip, cmap="gray", vmin=-100, vmax=600, interpolation="nearest")
    e.imshow(rgba(dentro_cor, COR["dentro"]), interpolation="nearest")
    e.imshow(rgba(fora_cor, COR["fora"]), interpolation="nearest")
    for z in cortes:
        e.axhline(z - z0, color=COR["nivel"], linestyle="--", linewidth=0.6, alpha=0.8)

    for i, z in enumerate(cortes):
        y = leg + m + alt - (i + 1) * ha - i * gap
        e = eixo(m + wl + gap, y, wr, ha)
        rec = (z, slice(ya, yb), slice(xa, xb))
        e.imshow(vol[rec], cmap="gray", vmin=-200, vmax=800, interpolation="nearest")
        e.imshow(rgba((calc & base)[rec], COR["dentro"]), interpolation="nearest")
        e.imshow(rgba((calc & ~base)[rec], COR["fora"]), interpolation="nearest")
        for chave, mascara, estilo, lw in (
                ("regiao", regiao, "--", 0.6), ("base", base, "-", 0.7),
                ("costelas", cost, "-", 0.7), ("esterno", est, "-", 0.7)):
            fatia = mascara[rec]
            if fatia.any():
                e.contour(fatia, levels=[0.5], colors=COR[chave],
                          linestyles=estilo, linewidths=lw)

    # a legenda preenche por coluna: contornos e nivel | ossos | calcificacao
    itens = [
        Line2D([], [], color=COR["base"], lw=1.2, label="Máscara do TotalSegmentator"),
        Line2D([], [], color=COR["regiao"], lw=1.2, ls="--",
               label=f"Região de busca ({DILATACAO * 0.8:.0f} mm)"),
        Line2D([], [], color=COR["nivel"], lw=1, ls="--", label="Nível dos cortes axiais"),
        Line2D([], [], color=COR["costelas"], lw=1.2, label="Costelas"),
        Line2D([], [], color=COR["esterno"], lw=1.2, label="Esterno"),
        Patch(color=COR["dentro"], label="Calcificação dentro da máscara"),
        Patch(color=COR["fora"], label="Calcificação fora da máscara"),
    ]
    fig.legend(handles=itens, loc="lower center", bbox_to_anchor=(0.5, 0.0),
               ncol=3, frameon=False, fontsize=FONTE, handlelength=1.8,
               columnspacing=1.2, handletextpad=0.5, borderaxespad=0.2)

    for ext in ("pdf", "png"):
        fig.savefig(SAIDA / f"{nome}_refinamento.{ext}", dpi=300)
    plt.close(fig)
    print(f"Figura gravada: {SAIDA / (nome + '_refinamento')}.pdf/.png "
          f"({LARGURA / CM:.1f} x {alt_fig / CM:.1f} cm); cortes axiais {cortes}")


if __name__ == "__main__":
    main()
