"""Reconstrucao 3D (marching cubes).

Para cada exame, extrai a superficie de duas mascaras gravadas pelo src/refinamento.py
(nao sao alteradas):
- cartilagem:   resultados_lidc/<exame>/refinamento/refinada.nii.gz
- calcificacao: resultados_lidc/<exame>/refinamento/calcificacao.nii.gz
                (voxels > 180 HU na regiao de busca)

Metodo principal, sem suavizacao: skimage.measure.marching_cubes na mascara
binaria (nivel 0,5), spacing = (0,8, 0,8, 0,8), malha em mm. A mascara e
recortada em torno dos voxels com 1 voxel de zeros em volta, para a
superficie fechar tambem onde a mascara toca a borda do volume.

Sistemas de coordenadas:
- .obj: RAS em mm, o mesmo mundo da afim do NIfTI (x = -0,8*esq-dir,
  y = -0,8*AP, z = -0,8*axial), para sobrepor ao volume.
- .glb: convencao do glTF (Y para cima): X = esquerda do paciente,
  Y = superior, Z = anterior (a camera padrao ve a face anterior), em mm,
  centrado na caixa da cartilagem. Cartilagem clara e semitransparente;
  calcificacao opaca em laranja. Pensado para o gr.Model3D da interface.
As duas transformacoes sao rotacoes proprias (det = +1): o sentido das faces
se mantem.

Verificacao: volume fechado da malha (trimesh) x volume por contagem de
voxels do medidas.csv, numero de vertices e faces, se a malha e fechada
(watertight), numero de componentes e tempo de geracao.

Saidas:
    resultados_lidc/<exame>/3d/cartilagem.obj, calcificacao.obj, <exame>_3d.glb
    resultados_lidc/reconstrucao_3d.csv
    resultados_lidc/reconstrucao_3d.log

Uso: python src/reconstrucao_3d.py [exame ...]
"""
import csv
import sys
import time

import numpy as np
import trimesh
from skimage.measure import marching_cubes

from comum import ESP, EXAMES, RESULTADOS, VOL_VOXEL_MM3, ler_mascara, pasta_exame

SAIDA_CSV = RESULTADOS / "reconstrucao_3d.csv"
SAIDA_LOG = RESULTADOS / "reconstrucao_3d.log"
COR_CARTILAGEM = (225, 232, 240, 90)    # RGBA, clara e semitransparente
COR_CALCIFICACAO = (235, 95, 20, 255)   # laranja, opaca


def malha(mascara):
    """Marching cubes da mascara binaria; devolve (Trimesh em RAS mm, tempo s)."""
    t0 = time.perf_counter()
    idx = np.nonzero(mascara)
    ini = np.array([i.min() for i in idx])
    fim = np.array([i.max() for i in idx]) + 1
    sub = mascara[ini[0]:fim[0], ini[1]:fim[1], ini[2]:fim[2]]
    sub = np.pad(sub, 1).astype(np.float32)   # 1 voxel de zeros em volta
    verts, faces, _, _ = marching_cubes(sub, level=0.5, spacing=(ESP,) * 3,
                                        allow_degenerate=False)
    verts += (ini - 1) * ESP                 # volta para indice do array (mm)
    # (axial, AP, esq-dir) em mm -> RAS da afim: x = -lr, y = -ap, z = -axial
    ras = np.column_stack([-verts[:, 2], -verts[:, 1], -verts[:, 0]])
    m = trimesh.Trimesh(ras, faces, process=False)
    if m.volume < 0:                          # normais para fora
        m.invert()
    return m, time.perf_counter() - t0


def gravar_obj(m, caminho, descricao):
    with open(caminho, "w", encoding="utf-8") as f:
        f.write(f"# {descricao}\n# marching cubes sem suavizacao; RAS em mm "
                f"(mesmo mundo da afim do NIfTI)\n"
                f"# {len(m.vertices)} vertices, {len(m.faces)} faces\n")
        np.savetxt(f, m.vertices, fmt="v %.2f %.2f %.2f")
        np.savetxt(f, m.faces + 1, fmt="f %d %d %d")


def para_gltf(m, centro, cor, nome, transparente):
    """Copia da malha no referencial do glTF (X = esq., Y = sup., Z = ant.)."""
    v = m.vertices - centro
    g = trimesh.Trimesh(np.column_stack([-v[:, 0], v[:, 2], v[:, 1]]), m.faces.copy(),
                        process=False)
    g.visual = trimesh.visual.TextureVisuals(material=trimesh.visual.material.PBRMaterial(
        name=nome, baseColorFactor=cor, metallicFactor=0.0, roughnessFactor=0.7,
        alphaMode="BLEND" if transparente else "OPAQUE", doubleSided=transparente))
    _ = g.vertex_normals   # grava normais (sombreamento), sem mudar a geometria
    return g


def info(m):
    """Vertices, faces, watertight (trimesh: toda aresta em exatamente 2 faces),
    arestas de borda (1 face: buraco) e arestas nao-manifold (> 2 faces: pontos
    de pincamento do marching cubes; a superficie continua fechada e o volume
    continua valido se nao houver arestas de borda)."""
    arestas = np.sort(m.edges, axis=1)
    _, cont = np.unique(arestas, axis=0, return_counts=True)
    return {"vertices": len(m.vertices), "faces": len(m.faces),
            "fechada": "sim" if m.is_watertight else "nao",
            "arestas_borda": int((cont == 1).sum()),
            "arestas_nao_manifold": int((cont > 2).sum()),
            "componentes": int(m.body_count)}


def ler_medidas():
    with open(RESULTADOS / "medidas.csv", encoding="utf-8") as f:
        return {l["exame"]: l for l in csv.DictReader(f) if l["lado"] == "total"}


def reconstruir(nome, pasta_ref, pasta, med):
    """Malhas (.obj) e cena (.glb) de um exame.

    Le refinada.nii.gz e calcificacao.nii.gz de pasta_ref, grava em pasta e
    devolve a linha da verificacao (reconstrucao_3d.csv). med: linha do total
    do medidas.csv do exame (confere se as mascaras sao as das medidas).
    Usada no lote (main) e na interface (src/interface.py).
    """
    pasta.mkdir(parents=True, exist_ok=True)
    ref = ler_mascara(pasta_ref / "refinada.nii.gz")
    calc = ler_mascara(pasta_ref / "calcificacao.nii.gz")
    ml_ref = round(ref.sum() * VOL_VOXEL_MM3 / 1000, 2)
    ml_calc = round(calc.sum() * VOL_VOXEL_MM3 / 1000, 2)
    assert abs(ml_ref - float(med["vol_refinada_ml"])) < 0.006, nome
    assert abs(ml_calc - float(med["vol_calc_ml"])) < 0.006, nome

    m_ref, t_ref = malha(ref)
    m_calc, t_calc = malha(calc)
    gravar_obj(m_ref, pasta / "cartilagem.obj",
               f"{nome}: cartilagem (mascara refinada da etapa 4)")
    gravar_obj(m_calc, pasta / "calcificacao.obj",
               f"{nome}: calcificacao (> 180 HU na regiao de busca)")
    centro = m_ref.bounds.mean(axis=0)
    cena = trimesh.Scene()
    cena.add_geometry(para_gltf(m_ref, centro, COR_CARTILAGEM, "cartilagem", True),
                      node_name="cartilagem", geom_name="cartilagem")
    cena.add_geometry(para_gltf(m_calc, centro, COR_CALCIFICACAO, "calcificacao", False),
                      node_name="calcificacao", geom_name="calcificacao")
    cena.export(pasta / f"{nome}_3d.glb")

    v_ref, v_calc = m_ref.volume / 1000, m_calc.volume / 1000
    i_ref, i_calc = info(m_ref), info(m_calc)
    linha = {"exame": nome,
             "vol_refinada_ml": float(med["vol_refinada_ml"]),
             "vol_malha_cartilagem_ml": round(v_ref, 2),
             "dif_cartilagem_pct": round(100 * (v_ref - ml_ref) / ml_ref, 2),
             **{f"{k}_cartilagem": v for k, v in i_ref.items()},
             "tempo_cartilagem_s": round(t_ref, 2),
             "vol_calc_ml": float(med["vol_calc_ml"]),
             "vol_malha_calc_ml": round(v_calc, 2),
             "dif_calc_pct": round(100 * (v_calc - ml_calc) / ml_calc, 2),
             **{f"{k}_calc": v for k, v in i_calc.items()},
             "tempo_calc_s": round(t_calc, 2)}
    texto = (f"{nome}: cartilagem {linha['vol_malha_cartilagem_ml']} mL na malha x "
             f"{ml_ref} mL por voxels ({linha['dif_cartilagem_pct']:+.2f}%), "
             f"{i_ref['vertices']} vertices, {i_ref['faces']} faces, fechada "
             f"{i_ref['fechada']} (borda {i_ref['arestas_borda']}, nao-manifold "
             f"{i_ref['arestas_nao_manifold']}), {i_ref['componentes']} componentes, "
             f"{t_ref:.1f} s | calcificacao {linha['vol_malha_calc_ml']} x {ml_calc} mL "
             f"({linha['dif_calc_pct']:+.2f}%), fechada {i_calc['fechada']} (borda "
             f"{i_calc['arestas_borda']}, nao-manifold {i_calc['arestas_nao_manifold']}), "
             f"{i_calc['componentes']} componentes, {t_calc:.1f} s")
    return linha, texto


def main():
    nomes = sys.argv[1:] or EXAMES
    medidas = ler_medidas()
    linhas = []
    with open(SAIDA_LOG, "w", encoding="utf-8") as log:
        for nome in nomes:
            pasta_ex = pasta_exame(nome)
            linha, texto = reconstruir(nome, pasta_ex / "refinamento", pasta_ex / "3d",
                                       medidas[nome])
            linhas.append(linha)
            print(texto, flush=True)
            log.write(texto + "\n")

    caminho = SAIDA_CSV if not sys.argv[1:] else SAIDA_CSV.with_name("reconstrucao_3d_parcial.csv")
    with open(caminho, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(linhas[0]))
        w.writeheader()
        w.writerows(linhas)


if __name__ == "__main__":
    main()
