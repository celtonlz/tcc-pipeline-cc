"""Figura demonstrativa da reconstrucao 3D.
"""
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import vtk
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from vtk.util import numpy_support

from comum import RESULTADOS, pasta_exame

SAIDA = RESULTADOS / "figuras"
CM = 1 / 2.54
LARGURA = 16 * CM
FONTE = 8
PX_POR_MM = 4.0           # resolucao da renderizacao (~0,25 mm por pixel)
COR_CART = (0.55, 0.68, 0.80)
OPAC_CART = 0.30
COR_CALC = (0.92, 0.37, 0.08)
VISTAS = {"anterior": 0.0, "obliqua": 45.0}   # azimute para a esquerda do paciente


def ler_obj(caminho):
    leitor = vtk.vtkOBJReader()
    leitor.SetFileName(str(caminho))
    leitor.Update()
    normais = vtk.vtkPolyDataNormals()   # so para sombreamento
    normais.SetInputConnection(leitor.GetOutputPort())
    normais.SplittingOff()
    normais.Update()
    return normais.GetOutput()


def ator(poly, cor, opacidade):
    mapa = vtk.vtkPolyDataMapper()
    mapa.SetInputData(poly)
    mapa.ScalarVisibilityOff()
    a = vtk.vtkActor()
    a.SetMapper(mapa)
    p = a.GetProperty()
    p.SetColor(*cor)
    p.SetOpacity(opacidade)
    p.SetInterpolationToPhong()
    p.SetAmbient(0.25)
    p.SetDiffuse(0.75)
    p.SetSpecular(0.1)
    return a


def eixos_da_vista(azimute):
    """Direcao da camera (do centro para a camera), direita e cima da imagem, em RAS."""
    t = np.radians(azimute)
    frente = np.array([-np.sin(t), np.cos(t), 0.0])   # anterior, girando para a esquerda (-x)
    cima = np.array([0.0, 0.0, 1.0])
    direita = np.cross(-frente, cima)                  # direita da imagem
    return frente, direita, cima


def renderizar(polys, vertices, azimute):
    """Imagem RGB da vista; usa a extensao projetada dos vertices da cartilagem."""
    frente, direita, cima = eixos_da_vista(azimute)
    u, v = vertices @ direita, vertices @ cima
    margem = 4.0  # mm
    larg = u.max() - u.min() + 2 * margem
    alt = v.max() - v.min() + 2 * margem
    centro_img = (u.max() + u.min()) / 2 * direita + (v.max() + v.min()) / 2 * cima
    prof = vertices @ frente
    centro = centro_img + prof.mean() * frente

    ren = vtk.vtkRenderer()
    ren.SetBackground(1, 1, 1)
    ren.SetUseDepthPeeling(1)
    ren.SetMaximumNumberOfPeels(50)
    ren.SetOcclusionRatio(0.0)
    for poly, cor, op in polys:
        ren.AddActor(ator(poly, cor, op))
    cam = ren.GetActiveCamera()
    cam.ParallelProjectionOn()
    cam.SetFocalPoint(*centro)
    cam.SetPosition(*(centro + 1000 * frente))
    cam.SetViewUp(*cima)
    cam.SetParallelScale(alt / 2)
    ren.ResetCameraClippingRange()
    luzes = vtk.vtkLightKit()
    luzes.AddLightsToRenderer(ren)

    janela = vtk.vtkRenderWindow()
    janela.SetOffScreenRendering(1)
    janela.SetAlphaBitPlanes(1)
    janela.SetMultiSamples(0)
    janela.AddRenderer(ren)
    janela.SetSize(int(round(larg * PX_POR_MM)), int(round(alt * PX_POR_MM)))
    janela.Render()
    filtro = vtk.vtkWindowToImageFilter()
    filtro.SetInput(janela)
    filtro.SetInputBufferTypeToRGB()
    filtro.ReadFrontBufferOff()
    filtro.Update()
    img = filtro.GetOutput()
    w, h, _ = img.GetDimensions()
    arr = numpy_support.vtk_to_numpy(img.GetPointData().GetScalars()).reshape(h, w, 3)
    janela.Finalize()
    return arr[::-1], larg, alt     # VTK tem origem embaixo


def main():
    nome = sys.argv[1] if len(sys.argv) > 1 else "lidc0532"
    SAIDA.mkdir(parents=True, exist_ok=True)
    pasta = pasta_exame(nome) / "3d"
    cart = ler_obj(pasta / "cartilagem.obj")
    calc = ler_obj(pasta / "calcificacao.obj")
    vertices = numpy_support.vtk_to_numpy(cart.GetPoints().GetData()).astype(float)
    polys = [(calc, COR_CALC, 1.0), (cart, COR_CART, OPAC_CART)]

    imagens = [renderizar(polys, vertices, az) for az in VISTAS.values()]

    # layout: mesma altura (mesma escala em mm) nos dois paineis
    m, gap, leg, topo = 0.02, 0.25, 0.30, 0.17
    soma_larg = sum(l for _, l, _ in imagens)
    alt_mm = imagens[0][2]
    escala = (LARGURA - 2 * m - gap) / soma_larg        # polegadas por mm
    alt = alt_mm * escala
    alt_fig = alt + leg + topo + 2 * m

    plt.rcParams.update({"font.size": FONTE, "pdf.fonttype": 42})
    fig = plt.figure(figsize=(LARGURA, alt_fig))
    x = m
    for i, (img, larg, _) in enumerate(imagens):
        w = larg * escala
        e = fig.add_axes([x / LARGURA, (leg + m) / alt_fig, w / LARGURA, alt / alt_fig])
        e.imshow(img, interpolation="lanczos", extent=(0, larg, 0, alt_mm))
        e.set_axis_off()
        # faixa acima do painel, fora do desenho: D, (a)/(b) e E
        y_txt = (leg + m + alt + topo / 2) / alt_fig
        fig.text(x / LARGURA, y_txt, "D", ha="left", va="center")
        fig.text((x + w / 2) / LARGURA, y_txt, f"({'ab'[i]})", ha="center", va="center")
        fig.text((x + w) / LARGURA, y_txt, "E", ha="right", va="center")
        x += w + gap

    # barra de escala de 50 mm na faixa da legenda, sob o painel (a)
    # (projecao paralela com a mesma escala nos dois paineis: vale no plano da imagem)
    x0, y0, comp = m + 0.05, leg * 0.35, 50 * escala
    fig.add_artist(Line2D([x0 / LARGURA, (x0 + comp) / LARGURA], [y0 / alt_fig] * 2,
                          color="black", lw=1.2, solid_capstyle="butt"))
    fig.text((x0 + comp / 2) / LARGURA, (y0 + 0.03) / alt_fig, "50 mm",
             ha="center", va="bottom")

    cor_cart_vista = tuple(OPAC_CART * c + (1 - OPAC_CART) for c in COR_CART)
    itens = [Patch(facecolor=cor_cart_vista, edgecolor=COR_CART, lw=0.6,
                   label="Cartilagem (máscara refinada)"),
             Patch(color=COR_CALC, label="Calcificação (> 180 HU)")]
    fig.legend(handles=itens, loc="lower center", bbox_to_anchor=(0.5, 0.0), ncol=2,
               frameon=False, fontsize=FONTE, handlelength=1.8, columnspacing=2.0)

    for ext in ("pdf", "png"):
        fig.savefig(SAIDA / f"{nome}_3d.{ext}", dpi=300)
    plt.close(fig)
    print(f"Figura gravada: {SAIDA / (nome + '_3d')}.pdf/.png "
          f"({LARGURA / CM:.1f} x {alt_fig / CM:.1f} cm)")


if __name__ == "__main__":
    main()
