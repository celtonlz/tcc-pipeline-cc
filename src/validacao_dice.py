"""Dice entre a anotacao manual (3D Slicer) e a mascara refinada.

Le validacao_lidc/cortes.csv (cortes escolhidos por src/preparar_validacao.py) e,
para cada exame com validacao_lidc/<exame>/anotacao.nii.gz:
- confere se a anotacao esta na mesma grade da mascara refinada (shape e
  afim). Se a afim so diferir por ordem/sentido dos eixos, reorienta (o Slicer
  grava com o eixo axial invertido: K = n - 1 - k; caso esperado, sem alerta);
  se a grade for outra, o exame e pulado;
- considera so os cortes listados (indice k, 3o eixo do NIfTI);
- calcula o Dice por corte: 2|A n B| / (|A| + |B|), com A = anotacao e
  B = mascara refinada (resultados_lidc/<exame>/refinamento/refinada.nii.gz);
- avisa se um corte listado esta vazio na anotacao (fica fora da agregacao)
  e se ha anotacao em cortes nao listados (provavel corte trocado).

Por corte, grava tambem as areas (mm2) da anotacao e da refinada e a
diferenca relativa de area, dif_area_pct = 100 (area_refinada -
area_anotacao) / area_anotacao: positiva = refinada maior que a anotacao
(tende a sobressegmentar), negativa = menor (subsegmentar).

Tambem por corte:
- fracao_refinada_na_anotacao = |A n B| / |B| (quanto da refinada esta
  dentro da anotacao) e fracao_anotacao_coberta = |A n B| / |A| (quanto da
  anotacao a refinada cobre);
- NSD 2D (Normalized Surface Distance) com tolerancia de 2 voxels (1,6 mm):
  borda = contorno 2D de cada mascara no corte (pixels da mascara com algum
  vizinho de 4-conectividade fora dela); NSD = (pontos da borda de A a
  <= tolerancia da borda de B + pontos da borda de B a <= tolerancia da
  borda de A) / (total de pontos das duas bordas). Distancia euclidiana entre
  centros de pixels, em mm. Tolerancia de ~2 voxels, na falta de um
  estudo de variabilidade entre anotadores.

Agrega por exame e no total: media e desvio-padrao amostral dos Dice e das
NSD por corte; areas e voxels somados nos cortes validos, e dif_area_pct e as
duas fracoes calculadas dessas somas. Cortes vazios na anotacao ficam fora da
agregacao.

Saidas:
    resultados_lidc/validacao/dice.csv   (nivel = corte, exame ou total)
    resultados_lidc/validacao/dice.log

Uso: python src/validacao_dice.py
"""
import csv
import math

import nibabel as nib
import numpy as np
from scipy import ndimage

from comum import ESP, PASTA_VALIDACAO, RESULTADOS, pasta_exame

PASTA_VAL = PASTA_VALIDACAO   # validacao_lidc/
SAIDA = RESULTADOS / "validacao"
TOL_AFIM = 1e-3   # mm; o Slicer grava a afim em float32
CAMPOS = ["nivel", "exame", "fracao", "corte_nifti_k", "voxels_anotacao",
          "voxels_refinada", "voxels_intersecao", "area_anotacao_mm2",
          "area_refinada_mm2", "dif_area_pct", "dice", "n_cortes", "dice_media",
          "dice_dp", "fracao_refinada_na_anotacao", "fracao_anotacao_coberta",
          "nsd", "nsd_media", "nsd_dp"]
TOL_NSD_MM = 2 * ESP   # 1,6 mm (2 voxels)
VIZ4 = ndimage.generate_binary_structure(2, 1)


def borda(m):
    """Contorno 2D: pixels da mascara com algum vizinho (4-conectividade) fora dela."""
    return m & ~ndimage.binary_erosion(m, structure=VIZ4, border_value=0)


def nsd(a, b, tol=TOL_NSD_MM):
    """NSD 2D entre as mascaras a e b de um corte (nan se as duas vazias)."""
    ba, bb = borda(a), borda(b)
    na, nb = int(ba.sum()), int(bb.sum())
    if na + nb == 0:
        return math.nan
    if na == 0 or nb == 0:
        return 0.0
    dist_a_para_b = ndimage.distance_transform_edt(~bb, sampling=ESP)[ba]
    dist_b_para_a = ndimage.distance_transform_edt(~ba, sampling=ESP)[bb]
    dentro = (dist_a_para_b <= tol + 1e-6).sum() + (dist_b_para_a <= tol + 1e-6).sum()
    return float(dentro) / (na + nb)


def razao(num, den):
    return round(num / den, 4) if den else ""


class Registro:
    """Escreve no terminal e no log ao mesmo tempo."""

    def __init__(self, caminho):
        self.arq = open(caminho, "w", encoding="utf-8")
        self.alertas = 0

    def __call__(self, texto, alerta=False):
        if alerta:
            texto = "ALERTA: " + texto
            self.alertas += 1
        print(texto, flush=True)
        self.arq.write(texto + "\n")

    def fechar(self):
        self.arq.close()


def ler_cortes():
    """Devolve {exame: [(fracao, k), ...]} a partir de validacao_lidc/cortes.csv."""
    cortes = {}
    with open(PASTA_VAL / "cortes.csv", encoding="utf-8") as f:
        for linha in csv.DictReader(f):
            cortes.setdefault(linha["exame"], []).append(
                (float(linha["fracao"]), int(linha["corte_nifti_k"])))
    return cortes


def alinhar(anot, ref, reg, nome):
    """Devolve os dados da anotacao na grade da refinada, ou None se nao der."""
    if anot.shape == ref.shape and np.allclose(anot.affine, ref.affine, atol=TOL_AFIM):
        reg(f"{nome}: grade da anotacao confere (shape {anot.shape}, mesma afim)")
        return np.asarray(anot.dataobj)
    # mesma grade com eixos em outra ordem ou sentido (ex.: gravada em outra orientacao)
    transf = nib.orientations.ornt_transform(nib.io_orientation(anot.affine),
                                             nib.io_orientation(ref.affine))
    reor = anot.as_reoriented(transf)
    if reor.shape == ref.shape and np.allclose(reor.affine, ref.affine, atol=TOL_AFIM):
        # caso esperado com o Slicer: ele grava a grade com o eixo axial
        # invertido (K = n - 1 - k); a posicao fisica e a mesma
        invertidos = [i for i, (_, s) in enumerate(transf) if s < 0]
        reg(f"{nome}: anotacao gravada com eixo(s) {invertidos} invertido(s) "
            f"(esperado no Slicer: eixo 2 = axial); reorientada para a grade da "
            f"refinada, mesma posicao fisica")
        if any(int(eixo) != i for i, (eixo, _) in enumerate(transf)) or invertidos != [2]:
            reg(f"{nome}: reorientacao diferente da esperada para o Slicer "
                f"({transf.tolist()}); confira a exportacao", alerta=True)
        return np.asarray(reor.dataobj)
    reg(f"{nome}: anotacao NAO esta na grade do volume (shape {anot.shape} vs "
        f"{ref.shape}; afim\n{anot.affine}\nvs\n{ref.affine}). Exame pulado. "
        f"Exporte de novo com 'Reference volume' = o volume do exame.", alerta=True)
    return None


def dice_exame(nome, lista, caminho_anot, reg):
    """Linhas por corte de um exame (lista vazia se nao houver como calcular)."""
    if not caminho_anot.exists():
        reg(f"{nome}: {caminho_anot} nao encontrado; exame pulado", alerta=True)
        return []
    anot_img = nib.load(caminho_anot)
    ref_img = nib.load(pasta_exame(nome) / "refinamento" / "refinada.nii.gz")
    dados = alinhar(anot_img, ref_img, reg, nome)
    if dados is None:
        return []
    rotulos = np.unique(dados)
    if len(rotulos[rotulos != 0]) > 1:
        reg(f"{nome}: a anotacao tem mais de um rotulo {rotulos.tolist()}; "
            f"todos os valores > 0 contam como cartilagem", alerta=True)
    anot = dados > 0
    ref = np.asarray(ref_img.dataobj) > 0

    listados = {k for _, k in lista}
    anotados = set(np.nonzero(anot.any(axis=(0, 1)))[0].tolist())
    extras = sorted(anotados - listados)
    if extras:
        reg(f"{nome}: ha anotacao em cortes NAO listados {extras} "
            f"(cortes listados: {sorted(listados)}); provavel corte trocado. "
            f"Esses cortes sao ignorados.", alerta=True)

    area_voxel = ESP * ESP
    linhas = []
    for fracao, k in lista:
        a, b = anot[:, :, k], ref[:, :, k]
        na, nb, ni = int(a.sum()), int(b.sum()), int((a & b).sum())
        if na == 0:
            reg(f"{nome}: corte listado k = {k} ({fracao:.0%}) esta VAZIO na "
                f"anotacao; fica fora da agregacao", alerta=True)
            dice = math.nan
        elif nb == 0:
            reg(f"{nome}: corte k = {k} vazio na mascara refinada (Dice = 0)", alerta=True)
            dice = 0.0
        else:
            dice = 2 * ni / (na + nb)
        dif = 100 * (nb - na) / na if na else math.nan
        d_sup = nsd(a, b) if na else math.nan
        reg(f"  k = {k} ({fracao:.0%}): anotacao {na}, refinada {nb}, "
            f"intersecao {ni} voxels; area refinada {dif:+.1f}% em relacao a "
            f"anotacao; refinada na anotacao {razao(ni, nb)}, anotacao coberta "
            f"{razao(ni, na)}; Dice = {dice:.3f}; NSD ({TOL_NSD_MM:.1f} mm) = {d_sup:.3f}")
        linhas.append({"nivel": "corte", "exame": nome, "fracao": fracao,
                       "corte_nifti_k": k, "voxels_anotacao": na,
                       "voxels_refinada": nb, "voxels_intersecao": ni,
                       "area_anotacao_mm2": round(na * area_voxel, 1),
                       "area_refinada_mm2": round(nb * area_voxel, 1),
                       "dif_area_pct": round(dif, 1) if na else "",
                       "dice": round(dice, 4) if not math.isnan(dice) else "",
                       "fracao_refinada_na_anotacao": razao(ni, nb),
                       "fracao_anotacao_coberta": razao(ni, na),
                       "nsd": round(d_sup, 4) if not math.isnan(d_sup) else ""})
    return linhas


def agregar(nivel, exame, linhas):
    validas = [l for l in linhas if l["dice"] != ""]
    valores = [l["dice"] for l in validas]
    v_nsd = [l["nsd"] for l in validas]
    n = len(valores)
    na = sum(l["voxels_anotacao"] for l in validas)
    nb = sum(l["voxels_refinada"] for l in validas)
    ni = sum(l["voxels_intersecao"] for l in validas)
    area_voxel = ESP * ESP
    return {"nivel": nivel, "exame": exame, "n_cortes": n,
            "voxels_anotacao": na, "voxels_refinada": nb, "voxels_intersecao": ni,
            "area_anotacao_mm2": round(na * area_voxel, 1),
            "area_refinada_mm2": round(nb * area_voxel, 1),
            "dif_area_pct": round(100 * (nb - na) / na, 1) if na else "",
            "dice_media": round(float(np.mean(valores)), 4) if n else "",
            "dice_dp": round(float(np.std(valores, ddof=1)), 4) if n > 1 else "",
            "fracao_refinada_na_anotacao": razao(ni, nb),
            "fracao_anotacao_coberta": razao(ni, na),
            "nsd_media": round(float(np.mean(v_nsd)), 4) if n else "",
            "nsd_dp": round(float(np.std(v_nsd, ddof=1)), 4) if n > 1 else ""}


def main():
    SAIDA.mkdir(parents=True, exist_ok=True)
    reg = Registro(SAIDA / "dice.log")
    reg(f"Dice, areas, fracoes e NSD 2D por corte (tolerancia da NSD: "
        f"{TOL_NSD_MM:.1f} mm = 2 voxels de {ESP} mm)")
    todas, resumo = [], []
    for nome, lista in ler_cortes().items():
        linhas = dice_exame(nome, lista, PASTA_VAL / nome / "anotacao.nii.gz", reg)
        if linhas:
            todas += linhas
            resumo.append(agregar("exame", nome, linhas))
            r = resumo[-1]
            reg(f"{nome}: Dice medio {r['dice_media']} (DP {r['dice_dp']}, "
                f"{r['n_cortes']} cortes); area refinada {r['dif_area_pct']:+.1f}% "
                f"em relacao a anotacao (soma dos cortes)")
            reg(f"{nome}: NSD media {r['nsd_media']} (DP {r['nsd_dp']}); refinada na "
                f"anotacao {r['fracao_refinada_na_anotacao']}, anotacao coberta "
                f"{r['fracao_anotacao_coberta']} (soma dos cortes)")
    if not todas:
        reg("Nenhuma anotacao valida; dice.csv nao gravado", alerta=True)
        reg.fechar()
        return
    resumo.append(agregar("total", "todos", todas))
    r = resumo[-1]
    reg(f"TOTAL: Dice medio {r['dice_media']} (DP {r['dice_dp']}, {r['n_cortes']} cortes); "
        f"area refinada {r['dif_area_pct']:+.1f}% em relacao a anotacao (soma dos cortes)")
    reg(f"TOTAL: NSD media {r['nsd_media']} (DP {r['nsd_dp']}); refinada na anotacao "
        f"{r['fracao_refinada_na_anotacao']}, anotacao coberta "
        f"{r['fracao_anotacao_coberta']} (soma dos cortes)")
    maiores = sum(1 for l in todas if l["dif_area_pct"] != "" and l["dif_area_pct"] > 0)
    validos = sum(1 for l in todas if l["dif_area_pct"] != "")
    reg(f"Cortes com area da refinada maior que a da anotacao: {maiores} de {validos}")
    reg(f"Alertas: {reg.alertas}")
    reg.fechar()
    with open(SAIDA / "dice.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=CAMPOS)
        w.writeheader()
        w.writerows(todas + resumo)


if __name__ == "__main__":
    main()
