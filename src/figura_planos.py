"""Figura demonstrativa dos planos de corte (axial, coronal e sagital).
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
from scipy import ndimage

from comum import COSTELAS, ESP, RESULTADOS, carregar_ct, carregar_mascara, ler_mascara, pasta_exame

EXAME = "lidc0951"
CM = 1 / 2.54
LARGURA = 16 * CM          # polegadas
FONTE = 8                  # pt, no tamanho final
JANELA, NIVEL = 400, 40    # mediastino
VMIN, VMAX = NIVEL - JANELA / 2, NIVEL + JANELA / 2
COR_MARCA = "#ffe45c"      # amarelo claro (setas e linha tracejada)
MARGEM_CORPO = 12          # voxels de ar em volta do corpo em (b) e (c)
MARGEM_AXIAL = 22          # voxels de ar em volta do corpo em (a), para as letras
MARGEM_AXIAL_INF = 14      # menor embaixo, para cortar a mesa do tomografo
# posicao do texto de cada seta em (a), em fracao da largura e da altura do painel
POS_ROTULO = {"Cartilagem costal": (0.24, 0.30), "Esterno": (0.70, 0.27),
              "Costela": (0.70, 0.58)}
MARGEM_Z = 40              # voxels acima e abaixo da cartilagem em (b) e (c)
FAIXA_SAG = (20, 60)       # mm do plano medio do esterno para o corte sagital
BARRA_MM = 50

CONTORNO = [pe.withStroke(linewidth=1.6, foreground="black")]


def ler_dados():
    vol = carregar_ct(EXAME)
    ref = ler_mascara(pasta_exame(EXAME) / "refinamento" / "refinada.nii.gz")
    est = carregar_mascara(EXAME, "sternum")
    cost = np.zeros_like(ref)
    for c in COSTELAS:
        cost |= carregar_mascara(EXAME, c)
    return vol, ref, est, cost


def escolher_cortes(ref, est):
    xm = int(round(np.nonzero(est)[2].mean()))  # plano medio do esterno (esq-dir)
    melhor_k, melhor = None, -1
    for k in np.nonzero(est.any(axis=(1, 2)))[0]:
        s = ref[k]
        v = min(s[:, :xm].sum(), s[:, xm:].sum())
        if v > melhor:
            melhor_k, melhor = int(k), v
    j = int(np.argmax(ref.sum(axis=(0, 2))))
    a, b = (int(round(m / ESP)) for m in FAIXA_SAG)
    cand = [i for i in range(ref.shape[2]) if a <= abs(i - xm) <= b]
    i = max(cand, key=lambda c: ref[:, :, c].sum())
    return melhor_k, j, i, xm


def caixa_corpo(img2d, margem, margem_inf=None):
    """Caixa (linhas, colunas) do maior componente acima de -500 HU (o corpo, sem a mesa).

    margem_inf: margem abaixo do corpo (padrao: igual a margem)."""
    margem_inf = margem if margem_inf is None else margem_inf
    corpo = img2d > -500
    rot, n = ndimage.label(corpo)
    if n > 1:
        tam = ndimage.sum(corpo, rot, range(1, n + 1))
        corpo = rot == (int(np.argmax(tam)) + 1)
    ys, xs = np.nonzero(corpo)
    y0, y1 = max(ys.min() - margem, 0), min(ys.max() + margem_inf + 1, img2d.shape[0])
    x0, x1 = max(xs.min() - margem, 0), min(xs.max() + margem + 1, img2d.shape[1])
    return int(y0), int(y1), int(x0), int(x1)


def ponto_dentro(mascara):
    """Ponto da mascara mais perto do centroide (linha, coluna)."""
    pts = np.argwhere(mascara)
    c = pts.mean(axis=0)
    return pts[np.argmin(((pts - c) ** 2).sum(axis=1))]


def alvos_axiais(k, ref, est, cost, xm):
    """Pontos (linha, coluna) do corte axial para as setas."""
    alvo = {"Esterno": ponto_dentro(est[k])}
    # cartilagem: maior componente do lado direito do paciente (esquerda da imagem)
    rot, n = ndimage.label(ref[k][:, :xm])
    tam = ndimage.sum(rot > 0, rot, range(1, n + 1))
    alvo["Cartilagem costal"] = ponto_dentro(rot == int(np.argmax(tam)) + 1)
    # costela: componente mais lateral do lado esquerdo do paciente (direita da imagem)
    lado = cost[k].copy()
    lado[:, :xm] = False
    rot, n = ndimage.label(lado)
    comps = [rot == r for r in range(1, n + 1) if (rot == r).sum() >= 20]
    alvo["Costela"] = ponto_dentro(max(comps, key=lambda m: np.argwhere(m)[:, 1].mean()))
    return alvo


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--saida", type=Path, default=RESULTADOS / "figuras")
    ap.add_argument("--k", type=int, help="corte axial (indice no eixo axial)")
    ap.add_argument("--cor", type=int, help="corte coronal (indice no eixo anteroposterior)")
    ap.add_argument("--sag", type=int, help="corte sagital (indice no eixo esquerda-direita)")
    args = ap.parse_args()

    vol, ref, est, cost = ler_dados()
    k, j, i, xm = escolher_cortes(ref, est)
    k = args.k if args.k is not None else k
    j = args.cor if args.cor is not None else j
    i = args.sag if args.sag is not None else i

    # (a): recorte do corpo no proprio corte axial, com ar em volta para as letras
    y0, y1, x0, x1 = caixa_corpo(vol[k], MARGEM_AXIAL, MARGEM_AXIAL_INF)
    # (b) e (c): faixa craniocaudal da cartilagem com margem; largura e
    # profundidade do corpo em todos os cortes dessa faixa
    zs = np.nonzero(ref.any(axis=(1, 2)))[0]
    z0, z1 = max(int(zs.min()) - MARGEM_Z, 0), min(int(zs.max()) + MARGEM_Z + 1, vol.shape[0])
    proj = vol[z0:z1].max(axis=0)
    cy0, cy1, cx0, cx1 = caixa_corpo(proj, MARGEM_CORPO)

    axial = vol[k, y0:y1, x0:x1]
    coronal = vol[z0:z1, j, cx0:cx1]
    sagital = vol[z0:z1, cy0:cy1, i]

    # --- layout: mesma escala nos tres paineis, alinhados pelo topo ---
    m, gap, tit = 0.03, 0.08, 0.20           # polegadas
    larg_vox = axial.shape[1] + coronal.shape[1] + sagital.shape[1]
    esc = (LARGURA - 2 * m - 2 * gap) / larg_vox     # polegadas por voxel
    alt_max = max(axial.shape[0], coronal.shape[0], sagital.shape[0]) * esc
    alt_fig = alt_max + tit + 2 * m

    plt.rcParams.update({"font.size": FONTE, "pdf.fonttype": 42,
                         "font.family": "sans-serif",
                         "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"]})
    fig = plt.figure(figsize=(LARGURA, alt_fig), facecolor="white")

    eixos = []
    x = m
    for img, titulo in ((axial, "(a) Axial"), (coronal, "(b) Coronal"), (sagital, "(c) Sagital")):
        w, h = img.shape[1] * esc, img.shape[0] * esc
        e = fig.add_axes([x / LARGURA, (m + alt_max - h) / alt_fig, w / LARGURA, h / alt_fig])
        e.imshow(img, cmap="gray", vmin=VMIN, vmax=VMAX, interpolation="nearest", aspect="equal")
        e.set_axis_off()
        e.set_title(titulo, fontsize=FONTE, pad=3)
        eixos.append(e)
        x += w + gap
    ea, ec, es = eixos

    # (a) setas e rotulos (texto sobre os pulmoes, que ficam escuros na janela)
    alvos = alvos_axiais(k, ref, est, cost, xm)
    h_a, w_a = axial.shape
    for rotulo, (lin, col) in alvos.items():
        fx, fy = POS_ROTULO[rotulo]
        t = ea.annotate(rotulo.replace(" ", "\n") if rotulo.startswith("Cart") else rotulo,
                        xy=(col - x0, lin - y0), xytext=(fx * w_a, fy * h_a),
                        color=COR_MARCA, fontsize=FONTE - 1, ha="center", va="center",
                        arrowprops=dict(arrowstyle="-|>", color=COR_MARCA, lw=0.8,
                                        shrinkA=2, shrinkB=1, mutation_scale=7))
        t.set_path_effects(CONTORNO)
        t.arrow_patch.set_path_effects(CONTORNO)
    for letra, (px, py) in {"D": (0.03, 0.5), "E": (0.97, 0.5),
                            "A": (0.5, 0.97), "P": (0.5, 0.03)}.items():
        ea.text(px, py, letra, transform=ea.transAxes, color="white", fontsize=FONTE,
                ha="center", va="center", fontweight="bold", path_effects=CONTORNO)

    # barra de escala de 50 mm em (b), canto inferior esquerdo (ar)
    n = BARRA_MM / ESP
    bx0, by = 10, coronal.shape[0] - 12
    ec.plot([bx0, bx0 + n], [by, by], color="white", lw=1.5, solid_capstyle="butt",
            path_effects=CONTORNO)
    ec.text(bx0 + n / 2, by - 5, f"{BARRA_MM} mm", color="white", fontsize=FONTE - 1,
            ha="center", va="bottom", path_effects=CONTORNO)

    # (b) e (c) linha tracejada na altura do corte axial
    for e, img in ((ec, coronal), (es, sagital)):
        e.plot([0, img.shape[1] - 1], [k - z0, k - z0], color=COR_MARCA, lw=0.8,
               ls=(0, (4, 3)))
        e.set_xlim(-0.5, img.shape[1] - 0.5)
        e.set_ylim(img.shape[0] - 0.5, -0.5)

    args.saida.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(args.saida / f"planos_tc.{ext}", dpi=300, facecolor="white")
    plt.close(fig)
    lado = "direito" if i < xm else "esquerdo"
    print(f"Figura gravada: {args.saida / 'planos_tc'}.pdf/.png "
          f"({LARGURA / CM:.1f} x {alt_fig / CM:.1f} cm)")
    print(f"Axial k = {k} ({k * ESP:.1f} mm do topo do volume); coronal j = {j} "
          f"({j * ESP:.1f} mm da borda anterior); sagital i = {i} ({abs(i - xm) * ESP:.1f} mm "
          f"a {lado} do paciente a partir do plano medio do esterno, i = {xm})")


if __name__ == "__main__":
    main()
