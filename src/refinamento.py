"""Refinamento, calcificacao e medidas.

Definicoes:
  base       = mascara de cartilagem do TotalSegmentator - esterno - costelas
  regiao     = mascara de cartilagem dilatada (DILATACAO voxels, bola
               euclidiana) - esterno - costelas  -> onde se procura calcificacao
  calcificacao = voxels da regiao com HU > LIMIAR (180 HU, Shabani et al., 2021)
  refinada   = base U calcificacao   (mascara final da cartilagem)
  fracao     = volume calcificado / volume da refinada
Analises secundarias (colunas separadas, nao substituem a principal):
  *130*  limiar de 130 HU;
  *med*  limiar de 180 HU aplicado a imagem filtrada por mediana 3x3x3
         (refinada_med = base U calcificacao_med).
Lados: plano medio do esterno (ajuste linear da coordenada esquerda-direita do
esterno em funcao do corte axial); o lado esquerdo e o das costelas "left".

Uso (na pasta do projeto):
    python src/refinamento.py              # todos os selecionados
    python src/refinamento.py lidc0532
"""
import csv
import sys
from datetime import datetime

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree

from comum import (EXAMES, COSTELAS, RESULTADOS, ESP, VOL_VOXEL_MM3,
                   carregar_ct, carregar_mascara, ler_mascara, pasta_exame,
                   salvar_mascara)
from inspecionar_candidatos import limites_do_corpo

SAIDA = RESULTADOS / "refinamento"
DILATACAO = 5          # voxels (4 mm);
LIMIAR = 180           # HU
LIMIAR_SENS = 130      # HU, analise de sensibilidade
DILATACOES_SENS = (0, 3, 5, 7, 10)
MARGEM = max(DILATACOES_SENS) + 2
DIST_ESTERNO_MM = 30   # raio para contar osso denso das costelas perto do esterno
JANELA_PELE = 10       # voxels de corpo seguidos para definir a pele anterior


def ml(n):
    return round(float(n) * VOL_VOXEL_MM3 / 1000, 2)


def registrar(texto):
    linha = f"[{datetime.now():%Y-%m-%d %H:%M:%S}] {texto}"
    print(linha, flush=True)
    with open(SAIDA / "refinamento.log", "a", encoding="utf-8") as f:
        f.write(linha + "\n")


def caixa(mascara, margem, forma):
    """Fatias da caixa envolvente da mascara, com margem."""
    sl = ndimage.find_objects(mascara.astype(np.uint8))[0]
    return tuple(slice(max(s.start - margem, 0), min(s.stop + margem, n))
                 for s, n in zip(sl, forma))


def pele_anterior(sub):
    """Indice AP da pele anterior para cada (axial, lr) do recorte.

    Pele = primeiro voxel a partir do qual ha JANELA_PELE voxels seguidos com
    HU > -300. Uma placa fina sobre o corpo (separada por ar) nao conta.
    """
    corpo = sub > -300
    s = np.zeros((corpo.shape[0], corpo.shape[1] + 1, corpo.shape[2]), np.int16)
    s[:, 1:, :] = np.cumsum(corpo, axis=1, dtype=np.int16)
    janela = s[:, JANELA_PELE:, :] - s[:, :-JANELA_PELE, :]
    ok = janela == JANELA_PELE
    pele = ok.argmax(axis=1)
    pele[~ok.any(axis=1)] = sub.shape[1]
    return pele  # (axial, lr)


def regioes_busca(ca, osso, dilatacoes):
    """Regiao de busca para cada dilatacao (voxels, bola euclidiana): mascara
    de cartilagem dilatada menos esterno e costelas."""
    dist = ndimage.distance_transform_edt(~ca)  # em voxels
    return {n: (dist <= n) & ~osso for n in dilatacoes}


def refinar(v, ca, osso, regiao, limiar=LIMIAR):
    """Devolve (base, calcificacao, refinada) conforme as definicoes do topo."""
    base = ca & ~osso
    calc = regiao & (v > limiar)
    return base, calc, base | calc


def medir(refinada, calc):
    """Medidas principais: voxels, volumes (mL) e fracao calcificada.
    Usada no medidas.csv e na validacao com formas sinteticas."""
    n_ref, n_calc = int(refinada.sum()), int(calc.sum())
    return {"voxels_refinada": n_ref, "voxels_calc": n_calc,
            "vol_refinada_ml": ml(n_ref), "vol_calc_ml": ml(n_calc),
            "fracao_calc": round(n_calc / n_ref, 4) if n_ref else ""}


COLUNAS_BORDA = ["toca_borda_inferior", "voxels_ultimo_corte", "extensao_craniocaudal_mm"]


def borda_inferior(por_corte, z_inicio, n_cortes):
    """Truncamento da refinada pela borda inferior do volume (so na linha do
    total do medidas.csv).

    por_corte: voxels da refinada em cada corte axial, a partir do corte
    z_inicio; n_cortes: numero de cortes do volume. A extensao craniocaudal
    vai do primeiro ao ultimo corte com refinada, inclusive: (k1 - k0 + 1) x 0,8 mm.
    """
    zs = np.nonzero(por_corte)[0] + z_inicio
    ultimo = n_cortes - 1
    dentro = z_inicio <= ultimo < z_inicio + len(por_corte)
    n_ult = int(por_corte[ultimo - z_inicio]) if dentro else 0
    return {"toca_borda_inferior": "sim" if n_ult > 0 else "nao",
            "voxels_ultimo_corte": n_ult,
            "extensao_craniocaudal_mm": round(float(zs[-1] - zs[0] + 1) * ESP, 1)}


def processar(nome, vol=None, pasta_seg=None, pasta_saida=None, pasta_figura=SAIDA):
    """Refinamento, calcificacao e medidas de um exame.

    Padrao (exames do estudo): le dados_lidc/<nome>.npz e resultados_lidc/<nome>/seg/ e
    grava em resultados_lidc/<nome>/refinamento/. A interface (src/interface.py)
    passa o volume e outras pastas, com os mesmos calculos.
    """
    if vol is None:
        vol = carregar_ct(nome)

    def mascara(estrutura):
        if pasta_seg is None:
            return carregar_mascara(nome, estrutura)
        return ler_mascara(pasta_seg / f"{estrutura}.nii.gz")

    cart = mascara("costal_cartilages")
    est = mascara("sternum")

    # --- costelas, e verificacao costela x esterno ---
    sup_est = est & ~ndimage.binary_erosion(est)
    arvore_est = cKDTree(np.argwhere(sup_est) * ESP)
    cost = np.zeros_like(cart)
    cost_esq = np.zeros_like(cart)
    linhas_cost = []
    for c in COSTELAS:
        m = mascara(c)
        cost |= m
        if "left" in c:
            cost_esq |= m
        pts = np.argwhere(m)
        d = arvore_est.query(pts * ESP)[0] if len(pts) else np.array([np.nan])
        perto = d <= DIST_ESTERNO_MM
        hu = vol[tuple(pts.T)] if len(pts) else np.array([])
        linhas_cost.append({
            "exame": nome, "costela": c,
            "dist_min_esterno_mm": round(float(np.nanmin(d)), 1),
            "voxels_costela": len(pts),
            "ml_costela_ate_30mm_esterno": ml(perto.sum()),
            "ml_costela_ate_30mm_esterno_hu180": ml((perto & (hu > LIMIAR)).sum()),
        })
        del m

    # --- recorte em torno da cartilagem ---
    sl = caixa(cart, MARGEM, vol.shape)
    v, ca, es, co = vol[sl], cart[sl], est[sl], cost[sl]
    osso = es | co
    regioes = regioes_busca(ca, osso, DILATACOES_SENS)
    regiao = regioes[DILATACAO]
    base, calc, refinada = refinar(v, ca, osso, regiao)
    _, calc130, refinada130 = refinar(v, ca, osso, regiao, LIMIAR_SENS)
    # analise secundaria: mesmo limiar apos filtro de mediana 3x3x3
    # (o recorte tem margem de MARGEM voxels, entao a borda nao afeta a regiao)
    v_med = ndimage.median_filter(v, size=3)
    calc_med = regiao & (v_med > LIMIAR)
    refinada_med = base | calc_med
    del v_med

    # --- lados pelo plano medio do esterno ---
    z, _, x = np.nonzero(est)
    b, a = np.polyfit(z, x, 1)
    ze, _, xe = np.nonzero(cost_esq)
    sinal = np.sign(np.mean(xe - (a + b * ze)))
    Z = np.arange(sl[0].start, sl[0].stop)[:, None, None]
    X = np.arange(sl[2].start, sl[2].stop)[None, None, :]
    esq = np.broadcast_to(((X - (a + b * Z)) * sinal) > 0, v.shape)

    medidas = []
    for lado, sel in (("total", np.ones(v.shape, bool)), ("esquerdo", esq),
                      ("direito", ~esq)):
        m = medir(refinada & sel, calc & sel)
        n_ref130, n_calc130 = (refinada130 & sel).sum(), (calc130 & sel).sum()
        medidas.append({
            "exame": nome, "lado": lado,
            "vol_mascara_ml": ml((base & sel).sum()),
            "vol_regiao_ml": ml((regiao & sel).sum()),
            "vol_refinada_ml": m["vol_refinada_ml"],
            "voxels_calc": m["voxels_calc"],
            "vol_calc_ml": m["vol_calc_ml"],
            "calc_dentro_mascara_ml": ml((calc & base & sel).sum()),
            "calc_fora_mascara_ml": ml((calc & ~base & sel).sum()),
            "fracao_calc": m["fracao_calc"],
            "vol_calc130_ml": ml(n_calc130),
            "vol_refinada130_ml": ml(n_ref130),
            "fracao_calc130": round(n_calc130 / n_ref130, 4) if n_ref130 else "",
            # secundaria: 180 HU apos mediana 3x3x3
            "vol_calc_med_ml": ml((calc_med & sel).sum()),
            "calc_med_fora_mascara_ml": ml((calc_med & ~base & sel).sum()),
            "vol_refinada_med_ml": ml((refinada_med & sel).sum()),
            "fracao_calc_med": (round((calc_med & sel).sum() / (refinada_med & sel).sum(), 4)
                                if (refinada_med & sel).any() else ""),
        })
    # truncamento pela borda inferior do volume: so na linha do total
    medidas[0].update(borda_inferior(refinada.sum(axis=(1, 2)), sl[0].start, vol.shape[0]))
    for linha in medidas[1:]:
        linha.update({c: "" for c in COLUNAS_BORDA})

    # --- sensibilidade ao tamanho da dilatacao ---
    sens = []
    for n, r in regioes.items():
        c_n = r & (v > LIMIAR)
        ref_n = base | c_n
        sens.append({"exame": nome, "dilatacao_voxels": n,
                     "dilatacao_mm": round(n * ESP, 1),
                     "vol_regiao_ml": ml(r.sum()),
                     "vol_calc_ml": ml(c_n.sum()),
                     "calc_fora_mascara_ml": ml((c_n & ~base).sum()),
                     "vol_refinada_ml": ml(ref_n.sum()),
                     "fracao_calc": round(c_n.sum() / ref_n.sum(), 4)})

    # --- qualidade da mascara bruta ---
    hu_c = v[ca]
    qualidade = {
        "exame": nome, "vol_cartilagem_bruta_ml": ml(ca.sum()),
        "vol_esterno_ml": ml(est.sum()),
        "razao_cartilagem_esterno": round(ca.sum() / est.sum(), 2),
        "hu_media": round(float(hu_c.mean()), 1),
        "hu_mediana": float(np.median(hu_c)),
        "hu_p5": float(np.percentile(hu_c, 5)),
        "hu_p95": float(np.percentile(hu_c, 95)),
        "fracao_hu_menor_-50": round(float((hu_c < -50).mean()), 4),
        "fracao_hu_maior_180": round(float((hu_c > LIMIAR).mean()), 4),
        "fracao_bruta_sobre_osso": round(float((ca & osso).sum() / ca.sum()), 4),
    }
    # indicador de ruido: parte da calcificacao em componentes muito pequenos
    rot, _ = ndimage.label(calc, structure=np.ones((3, 3, 3)))
    tam = np.bincount(rot.ravel())[1:]
    del rot
    qualidade["n_componentes_calc"] = len(tam)
    qualidade["fracao_calc_em_comp_menor_5vox"] = (
        round(float(tam[tam < 5].sum() / tam.sum()), 4) if tam.sum() else "")
    qualidade["fracao_calc_em_comp_menor_27vox"] = (
        round(float(tam[tam < 27].sum() / tam.sum()), 4) if tam.sum() else "")

    # --- regiao fora do corpo / material denso externo ---
    sub = vol[sl[0], :, sl[2]]
    pele = pele_anterior(sub)                       # (axial, lr) do recorte
    ap = np.arange(sl[1].start, sl[1].stop)[None, :, None]
    fora = regiao & (ap < pele[:, None, :])
    ap_tudo = np.arange(sub.shape[1])[None, :, None]
    externo = (sub >= 500) & (ap_tudo < pele[:, None, :])
    pts_ext = np.argwhere(externo)
    if len(pts_ext):
        pts_reg = np.argwhere(regiao) + [0, sl[1].start, 0]
        dmin = cKDTree(pts_ext * ESP).query(pts_reg * ESP)[0].min()
    else:
        dmin = np.nan
    fora_corpo = {"exame": nome, "voxels_regiao_fora_do_corpo": int(fora.sum()),
                  "voxels_calc_fora_do_corpo": int((fora & calc).sum()),
                  "voxels_densos_externos": len(pts_ext),
                  "dist_min_regiao_denso_externo_mm": round(float(dmin), 1)}

    # --- mascaras completas para as etapas seguintes ---
    pasta = pasta_saida or pasta_exame(nome) / "refinamento"
    for rotulo, m in (("refinada", refinada), ("calcificacao", calc)):
        cheia = np.zeros(vol.shape, bool)
        cheia[sl] = m
        salvar_mascara(cheia, pasta / f"{rotulo}.nii.gz")

    figura(nome, vol, sl, base, regiao, co, calc, est, pele, pasta_figura)
    return medidas, sens, linhas_cost, qualidade, fora_corpo


def figura(nome, vol, sl, base, regiao, co, calc, est, pele, pasta=SAIDA):
    """MIP coronal com a calcificacao e 3 cortes axiais com os contornos."""
    ant, post = limites_do_corpo(vol)
    meio = (ant + post) // 2
    mip = vol[:, ant:meio, :].max(axis=1)
    dentro = np.zeros(vol.shape[::2], bool)
    fora = np.zeros(vol.shape[::2], bool)
    dentro[sl[0], sl[2]] = (calc & base).any(axis=1)
    fora[sl[0], sl[2]] = (calc & ~base).any(axis=1)

    zs = np.nonzero(base.any(axis=(1, 2)))[0]
    cortes = [int(np.percentile(zs, p)) for p in (25, 50, 75)]
    fig, eixos = plt.subplots(1, 4, figsize=(18, 5.2),
                              gridspec_kw={"width_ratios": [1.1, 1, 1, 1]})
    e = eixos[0]
    e.imshow(mip, cmap="gray", vmin=-100, vmax=600)
    e.imshow(np.ma.masked_where(~dentro, dentro), cmap="autumn_r", alpha=0.8,
             vmin=0, vmax=1)
    e.imshow(np.ma.masked_where(~fora, fora), cmap="autumn", alpha=0.9, vmin=0, vmax=1)
    e.set_title(f"{nome}: Calcificação (Amarelo: Dentro; Vermelho: Fora da Máscara)",
                fontsize=8)
    e.axis("off")
    for e, zc in zip(eixos[1:], cortes):
        z = zc + sl[0].start
        y0 = max(ant - 5, 0)
        corte = vol[z, y0:meio, :]
        ext = (-0.5, vol.shape[2] - 0.5, meio - 0.5, y0 - 0.5)
        e.imshow(corte, cmap="gray", vmin=-200, vmax=800, extent=ext)

        def contorno(m2d, cor, lw=0.8):
            cheio = np.zeros(vol.shape[1:], bool)
            cheio[sl[1], sl[2]] = m2d
            if cheio[y0:meio].any():
                e.contour(cheio[y0:meio], levels=[0.5], colors=cor, linewidths=lw,
                          extent=ext, origin="upper")

        contorno(base[zc], "#e8b10b")
        contorno(regiao[zc], "#22c3d6", 0.6)
        contorno(co[zc], "#e0457b")
        contorno(est[z, sl[1], sl[2]], "#2fa4e7")
        cz = np.zeros(vol.shape[1:], bool)
        cz[sl[1], sl[2]] = calc[zc]
        yy, xx = np.nonzero(cz[y0:meio])
        e.plot(xx, yy + y0, ",", color="red", alpha=0.6)
        xs = np.arange(sl[2].start, sl[2].stop)
        e.plot(xs, pele[zc], color="lime", linewidth=0.5, alpha=0.7)
        e.set_xlim(ext[0], ext[1])
        e.set_ylim(ext[2], ext[3])
        e.set_title(f"Corte Axial {z}", fontsize=9)
        e.axis("off")
    for rot, cor in (("Máscara (Base)", "#e8b10b"), ("Região de Busca", "#22c3d6"),
                     ("Costelas", "#e0457b"), ("Esterno", "#2fa4e7"),
                     ("Calcificação", "red"), ("Pele Anterior", "lime")):
        eixos[1].plot([], [], color=cor, label=rot)
    eixos[1].legend(loc="lower left", fontsize=6, framealpha=0.7)
    fig.tight_layout()
    fig.savefig(pasta / f"{nome}_refinamento.png", dpi=120)
    plt.close(fig)


def gravar_csv(caminho, linhas):
    with open(caminho, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(linhas[0]))
        w.writeheader()
        w.writerows(linhas)


def main():
    nomes = sys.argv[1:] or EXAMES
    SAIDA.mkdir(parents=True, exist_ok=True)
    registrar(f"Inicio: {len(nomes)} exames; dilatacao {DILATACAO} voxels "
              f"({DILATACAO * ESP:.1f} mm); limiar {LIMIAR} HU (sensibilidade "
              f"{LIMIAR_SENS} HU)")
    todas = {"med": [], "sens": [], "cost": [], "qual": [], "fora": []}
    for nome in nomes:
        med, sens, cost, qual, fora = processar(nome)
        todas["med"] += med
        todas["sens"] += sens
        todas["cost"] += cost
        todas["qual"].append(qual)
        todas["fora"].append(fora)
        t = med[0]
        registrar(f"{nome}: refinada {t['vol_refinada_ml']} mL, calcificado "
                  f"{t['vol_calc_ml']} mL (fora da mascara {t['calc_fora_mascara_ml']}), "
                  f"fracao {t['fracao_calc']}; regiao fora do corpo "
                  f"{fora['voxels_regiao_fora_do_corpo']} voxels")
    # com todos os exames, grava nos nomes oficiais; com subconjunto, em _parcial
    sufixo = "" if not sys.argv[1:] else "_parcial"
    gravar_csv(RESULTADOS / f"medidas{sufixo}.csv", todas["med"])
    gravar_csv(SAIDA / f"sensibilidade_dilatacao{sufixo}.csv", todas["sens"])
    gravar_csv(SAIDA / f"costela_esterno{sufixo}.csv", todas["cost"])
    gravar_csv(SAIDA / f"qualidade_mascara{sufixo}.csv", todas["qual"])
    gravar_csv(SAIDA / f"fora_do_corpo{sufixo}.csv", todas["fora"])
    registrar("Fim")


if __name__ == "__main__":
    main()
