"""Validacao com formas sinteticas de volume conhecido.

Cria volumes na mesma grade do pipeline (0,8 mm isotropico) com formas de
geometria conhecida, do tamanho aproximado de uma cartilagem, cada uma com uma
parte acima de 180 HU (calcificacao). Passa cada volume pelas mesmas funcoes
do pipeline e compara com os valores analiticos (erro em %):
- refinamento.regioes_busca / refinar / medir: volume total (refinada),
  volume calcificado e fracao calcificada (o medidas.csv usa essas funcoes);
- reconstrucao_3d.malha: marching cubes sem suavizacao (volume da malha).

Intensidades: fundo 40 HU (musculo), cartilagem 100 HU, calcificacao 400 HU.
A "mascara do TotalSegmentator" (ca) e a forma sem erro de segmentacao; nao
ha costela nem esterno (osso vazio). Duas imagens por forma:
- ideal: cada voxel recebe o valor do seu centro (sem volume parcial);
  ca = centros dentro da forma;
- volume_parcial: cada voxel recebe a media de 4 x 4 x 4 subamostras (efeito
  de volume parcial na borda, como numa TC real); ca = voxels com >= 50% da
  forma. Nesse caso o limiar de 180 HU decide quais voxels de borda contam
  como calcificacao.
O centro das formas fica deslocado de uma fracao de voxel e os eixos dos
cilindros e elipsoides sao obliquos, para nao alinhar com a grade.

Casos:
- esfera com nucleo calcificado (calcificacao central);
- esfera com casca calcificada (calcificacao periferica);
- a mesma esfera com casca, mas com ca sem a casca (o TotalSegmentator nao
  pegou a parte calcificada): testa se o refinamento a recupera;
- cilindro obliquo com nucleo coaxial calcificado;
- elipsoide obliquo com nucleo calcificado;
- esferas pequenas inteiramente calcificadas (fragmentos de calcificacao).

Os erros usam a contagem de voxels (sem o arredondamento em 0,01 mL do
medidas.csv); as colunas *_ml repetem a saida arredondada do pipeline.

Saidas:
    resultados_lidc/validacao/formas_sinteticas.csv
    resultados_lidc/validacao/formas_sinteticas.log

Uso: python src/formas_sinteticas.py
"""
import csv
import math

import numpy as np
from scipy.spatial.transform import Rotation

from comum import ESP, RESULTADOS, VOL_VOXEL_MM3
from reconstrucao_3d import malha
from refinamento import DILATACAO, LIMIAR, medir, refinar, regioes_busca

SAIDA = RESULTADOS / "validacao"
HU_FUNDO, HU_CART, HU_CALC = 40, 100, 400
SUB = 4                                    # subamostras por eixo (volume parcial)
DESLOC = np.array([0.31, 0.17, 0.43]) * ESP   # mm, centro fora do centro do voxel
ROT = Rotation.from_euler("zyx", [35, 25, 15], degrees=True).as_matrix()


# --- formas: funcoes "dentro" sobre coordenadas p (..., 3) em mm, centradas ---

def esfera(r):
    return lambda p: (p ** 2).sum(-1) <= r ** 2


def casca(r_int, r_ext):
    return lambda p: ((p ** 2).sum(-1) <= r_ext ** 2) & ((p ** 2).sum(-1) > r_int ** 2)


def cilindro(r, comp):
    """Eixo local = 3a coordenada, girado por ROT (obliquo a grade)."""
    def dentro(p):
        q = p @ ROT          # coordenadas no referencial do cilindro
        return (q[..., 0] ** 2 + q[..., 1] ** 2 <= r ** 2) & (np.abs(q[..., 2]) <= comp / 2)
    return dentro


def elipsoide(a, b, c):
    def dentro(p):
        q = p @ ROT
        return (q[..., 0] / a) ** 2 + (q[..., 1] / b) ** 2 + (q[..., 2] / c) ** 2 <= 1
    return dentro


def v_esfera(r):
    return 4 / 3 * math.pi * r ** 3


CASOS = [
    # nome, descricao, forma, calcificacao (subconjunto da forma), raio que
    # envolve a forma (mm), V forma, V calcificacao, ca sem a calcificacao?
    ("esfera_nucleo", "esfera r = 10 mm; nucleo central calcificado r = 6 mm",
     esfera(10), esfera(6), 10, v_esfera(10), v_esfera(6), False),
    ("esfera_casca", "esfera r = 10 mm; casca calcificada de 8 a 10 mm",
     esfera(10), casca(8, 10), 10, v_esfera(10), v_esfera(10) - v_esfera(8), False),
    ("esfera_casca_fora_de_ca", "igual a esfera_casca, mas ca = so o miolo "
     "(r = 8 mm): a casca calcificada fica fora da mascara inicial",
     esfera(10), casca(8, 10), 10, v_esfera(10), v_esfera(10) - v_esfera(8), True),
    ("cilindro_obliquo", "cilindro r = 5 mm, comprimento 60 mm, eixo obliquo; "
     "nucleo coaxial calcificado r = 2,5 mm",
     cilindro(5, 60), cilindro(2.5, 60), math.hypot(30, 5),
     math.pi * 5 ** 2 * 60, math.pi * 2.5 ** 2 * 60, False),
    ("elipsoide_obliquo", "elipsoide de semieixos 30, 8 e 5 mm, obliquo; "
     "nucleo calcificado de semieixos 15, 4 e 2,5 mm",
     elipsoide(30, 8, 5), elipsoide(15, 4, 2.5), 30,
     4 / 3 * math.pi * 30 * 8 * 5, 4 / 3 * math.pi * 15 * 4 * 2.5, False),
    ("fragmento_r4", "esfera r = 4 mm inteiramente calcificada",
     esfera(4), esfera(4), 4, v_esfera(4), v_esfera(4), False),
    ("fragmento_r2", "esfera r = 2 mm inteiramente calcificada",
     esfera(2), esfera(2), 2, v_esfera(2), v_esfera(2), False),
]


def grade(raio):
    """Coordenadas (mm) dos centros dos voxels, com folga para a dilatacao."""
    meio = math.ceil((raio + (DILATACAO + 4) * ESP) / ESP)
    eixo = (np.arange(2 * meio + 1) - meio) * ESP
    p = np.stack(np.meshgrid(eixo, eixo, eixo, indexing="ij"), -1)
    return p - DESLOC


def fracoes(dentro, p):
    """Fracao de cada voxel dentro da forma (SUB^3 subamostras)."""
    desl = (np.arange(SUB) + 0.5) / SUB - 0.5
    soma = np.zeros(p.shape[:3], np.float32)
    for dz in desl:
        for dy in desl:
            for dx in desl:
                soma += dentro(p + np.array([dz, dy, dx]) * ESP)
    return soma / SUB ** 3


def imagem(forma, calc, ca_sem_calc, p, tipo):
    """Volume em HU (int16, como o .npz) e mascara inicial ca."""
    if tipo == "ideal":
        f_forma = forma(p).astype(np.float32)
        f_calc = calc(p).astype(np.float32)
    else:
        f_forma, f_calc = fracoes(forma, p), fracoes(calc, p)
    hu = HU_FUNDO + (HU_CART - HU_FUNDO) * (f_forma - f_calc) + (HU_CALC - HU_FUNDO) * f_calc
    f_ca = f_forma - f_calc if ca_sem_calc else f_forma
    return np.rint(hu).astype(np.int16), f_ca >= 0.5


def pct(medido, analitico):
    return round(100 * (medido - analitico) / analitico, 2)


def main():
    SAIDA.mkdir(parents=True, exist_ok=True)
    linhas = []
    with open(SAIDA / "formas_sinteticas.log", "w", encoding="utf-8") as log:
        def registrar(t):
            print(t, flush=True)
            log.write(t + "\n")

        registrar(f"Formas sinteticas: grade {ESP} mm; fundo {HU_FUNDO}, cartilagem "
                  f"{HU_CART}, calcificacao {HU_CALC} HU; limiar {LIMIAR} HU; dilatacao "
                  f"{DILATACAO} voxels; volume parcial com {SUB}^3 subamostras")
        for nome, desc, forma, calc_f, raio, v_forma, v_calc, ca_sem_calc in CASOS:
            p = grade(raio)
            for tipo in ("ideal", "volume_parcial"):
                v, ca = imagem(forma, calc_f, ca_sem_calc, p, tipo)
                osso = np.zeros_like(ca)
                regiao = regioes_busca(ca, osso, (DILATACAO,))[DILATACAO]
                _, calc, refinada = refinar(v, ca, osso, regiao)
                m = medir(refinada, calc)
                m_ref, _ = malha(refinada)
                m_calc, _ = malha(calc)
                vox_ref = m["voxels_refinada"] * VOL_VOXEL_MM3
                vox_calc = m["voxels_calc"] * VOL_VOXEL_MM3
                f_anal = v_calc / v_forma
                linha = {
                    "forma": nome, "imagem": tipo, "descricao": desc,
                    "grade_voxels": "x".join(map(str, v.shape)),
                    "vol_analitico_mm3": round(v_forma, 1),
                    "vol_voxels_mm3": round(vox_ref, 1),
                    "erro_vol_voxels_pct": pct(vox_ref, v_forma),
                    "vol_malha_mm3": round(m_ref.volume, 1),
                    "erro_vol_malha_pct": pct(m_ref.volume, v_forma),
                    "vol_calc_analitico_mm3": round(v_calc, 1),
                    "vol_calc_voxels_mm3": round(vox_calc, 1),
                    "erro_calc_voxels_pct": pct(vox_calc, v_calc),
                    "vol_calc_malha_mm3": round(m_calc.volume, 1),
                    "erro_calc_malha_pct": pct(m_calc.volume, v_calc),
                    "fracao_analitica": round(f_anal, 4),
                    "fracao_calc": m["fracao_calc"],
                    "dif_fracao_pp": round(100 * (m["fracao_calc"] - f_anal), 2),
                    "erro_fracao_pct": pct(m["fracao_calc"], f_anal),
                    "vol_refinada_ml": m["vol_refinada_ml"],
                    "vol_calc_ml": m["vol_calc_ml"],
                    "malha_fechada": "sim" if m_ref.is_watertight else "nao",
                    "malha_calc_fechada": "sim" if m_calc.is_watertight else "nao",
                }
                linhas.append(linha)
                registrar(f"{nome} ({tipo}): total {linha['vol_voxels_mm3']} x "
                          f"{linha['vol_analitico_mm3']} mm3 ({linha['erro_vol_voxels_pct']:+.2f}%), "
                          f"malha {linha['erro_vol_malha_pct']:+.2f}% | calcificado "
                          f"{linha['vol_calc_voxels_mm3']} x {linha['vol_calc_analitico_mm3']} mm3 "
                          f"({linha['erro_calc_voxels_pct']:+.2f}%), malha "
                          f"{linha['erro_calc_malha_pct']:+.2f}% | fracao {linha['fracao_calc']} x "
                          f"{linha['fracao_analitica']} ({linha['dif_fracao_pp']:+.2f} p.p.)")

    with open(SAIDA / "formas_sinteticas.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(linhas[0]))
        w.writeheader()
        w.writerows(linhas)


if __name__ == "__main__":
    main()
