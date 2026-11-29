"""Procura de material metalico nos exames da LIDC-IDRI (criterio de exclusao).

Os .npz convertidos tem os HU limitados a 1000, entao o metal nao se destaca
neles. Aqui a serie DICOM original e lida de novo, reorientada e reamostrada
para a grade de 0,8 mm (como em src/converter_lidc.py), sem limitar os HU.
Voxels > 2500 HU (acima do osso cortical, tipico de metal) sao contados e
agrupados em componentes. Para cada componente: tamanho, HU maximo, corte
axial e distancia minima ate a mascara refinada da cartilagem (mm). Grava uma
figura com o corte axial do maior componente de cada exame que tenha algum.

Criterio de exclusao: material metalico que altera a anatomia da
parede anterior ou produz artefato sobre as cartilagens. A avaliacao final e
visual; este script so localiza os candidatos.

Saidas: resultados_lidc/inspecao/metal.csv e metal_<exame>.png

Uso: python src/conferir_metal_lidc.py [lidc0532 ...]
"""
import csv
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import SimpleITK as sitk
from scipy import ndimage

from comum import ESP, EXAMES, RESULTADOS, ler_mascara
from converter_lidc import DICOM, ler_serie

SAIDA = RESULTADOS / "inspecao"
LIMIAR_METAL = 2500   # HU
MIN_VOXELS = 3


def volume_sem_limite(exame):
    img, _ = ler_serie(DICOM / exame)
    lpi = sitk.DICOMOrient(img, "LPI")
    tam = [int(round(n * e / ESP)) for n, e in zip(lpi.GetSize(), lpi.GetSpacing())]
    r = sitk.Resample(lpi, tam, sitk.Transform(), sitk.sitkLinear, lpi.GetOrigin(),
                      (ESP,) * 3, lpi.GetDirection(), -1000.0, sitk.sitkFloat32)
    return sitk.GetArrayFromImage(r)


def main():
    nomes = sys.argv[1:] or EXAMES
    SAIDA.mkdir(parents=True, exist_ok=True)
    linhas = []
    for nome in nomes:
        v = volume_sem_limite("LIDC-IDRI-" + nome[4:])
        ref = ler_mascara(RESULTADOS / nome / "refinamento" / "refinada.nii.gz")
        assert v.shape == ref.shape, (nome, v.shape, ref.shape)
        metal = v > LIMIAR_METAL
        rot, n = ndimage.label(metal, structure=np.ones((3, 3, 3)))
        dist = ndimage.distance_transform_edt(~ref, sampling=ESP) if n else None
        comps = []
        for i, sl in enumerate(ndimage.find_objects(rot), start=1):
            m = rot[sl] == i
            if m.sum() < MIN_VOXELS:
                continue
            comps.append({"exame": nome, "voxels": int(m.sum()),
                          "hu_max": round(float(v[sl][m].max())),
                          "corte_axial": int((sl[0].start + sl[0].stop) // 2),
                          "dist_min_cartilagem_mm": round(float(dist[sl][m].min()), 1)})
        comps.sort(key=lambda c: -c["voxels"])
        linhas += comps or [{"exame": nome, "voxels": 0, "hu_max": round(float(v.max())),
                             "corte_axial": "", "dist_min_cartilagem_mm": ""}]
        print(f"{nome}: {len(comps)} componentes > {LIMIAR_METAL} HU "
              f"(>= {MIN_VOXELS} voxels); " +
              "; ".join(f"{c['voxels']} vox, max {c['hu_max']} HU, corte {c['corte_axial']}, "
                        f"{c['dist_min_cartilagem_mm']} mm da cartilagem" for c in comps[:4]),
              flush=True)
        if comps:
            z = comps[0]["corte_axial"]
            fig, e = plt.subplots(figsize=(6, 6))
            e.imshow(np.clip(v[z], -200, 1500), cmap="gray")
            e.contour(ref[z], levels=[0.5], colors="orange", linewidths=0.6)
            yy, xx = np.nonzero(metal[z])
            e.plot(xx, yy, ".", color="red", ms=2)
            e.set_title(f"{nome}: corte {z} (vermelho > {LIMIAR_METAL} HU; laranja = cartilagem)",
                        fontsize=8)
            e.axis("off")
            fig.tight_layout()
            fig.savefig(SAIDA / f"metal_{nome}.png", dpi=110)
            plt.close(fig)
    # junta com as linhas ja gravadas de outros exames (rodadas parciais)
    arq = SAIDA / "metal.csv"
    antigas = []
    if arq.exists():
        with open(arq, encoding="utf-8") as f:
            antigas = [l for l in csv.DictReader(f) if l["exame"] not in nomes]
    with open(arq, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(linhas[0]))
        w.writeheader()
        w.writerows(sorted(antigas + linhas, key=lambda l: l["exame"]))


if __name__ == "__main__":
    main()
