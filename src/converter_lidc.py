"""Conversao da LIDC-IDRI (DICOM) para o formato do pipeline.

Cada serie DICOM (baixada do NCI Imaging Data Commons para
D:/tcc_lidc/dicom/<PatientID>/) vira um .npz no formato do pipeline,
para que o resto do pipeline rode sem mudar o metodo:
- chave "ct", int16, em HU;
- eixos (axial, anteroposterior, esquerda-direita): axial de cima para baixo,
  AP de anterior para posterior, esq-dir do lado direito para o esquerdo do
  paciente (orientacao LPI do ITK; e a mesma da afim validada,
  diag(-0,8, -0,8, -0,8));
- reamostrado para 0,8 mm isotropico (interpolacao linear);
- HU limitados a [-1000, 1000].

O SimpleITK le a serie (aplica RescaleSlope/Intercept: valores em HU),
reorienta para LPI (sitk.DICOMOrient) e reamostra na mesma origem e direcao,
com o novo espacamento. Fora do campo de visao original, o valor e -1000 HU.

Saidas:
    dados_lidc/<nome>.npz                     (nome = lidc + numero do exame na colecao)
    resultados_lidc/conversao/conversao.csv   (dimensoes, espacamentos, HU, cabecalhos)
    resultados_lidc/conversao/conversao.log

Uso: python src/converter_lidc.py [LIDC-IDRI-0490 ...]   (padrao: todas as
pastas em D:/tcc_lidc/dicom)
"""
import csv
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import SimpleITK as sitk

from comum import ESP, RAIZ

DICOM = Path("D:/tcc_lidc/dicom")
SAIDA_DADOS = RAIZ / "dados_lidc"
SAIDA = RAIZ / "resultados_lidc" / "conversao"
HU_MIN, HU_MAX = -1000, 1000
TAGS = {"fabricante": "0008|0070", "modelo": "0008|1090", "kernel": "0018|1210",
        "espessura_mm": "0018|0050", "kvp": "0018|0060", "mas": "0018|1152",
        "contraste": "0018|0010", "descricao_serie": "0008|103e",
        "series_uid": "0020|000e"}


def nome_curto(exame):
    """LIDC-IDRI-0490 -> lidc0490."""
    return "lidc" + exame.split("-")[-1]


def ler_serie(pasta):
    leitor = sitk.ImageSeriesReader()
    ids = leitor.GetGDCMSeriesIDs(str(pasta))
    assert len(ids) == 1, f"{pasta}: {len(ids)} series na pasta (esperado 1)"
    leitor.SetFileNames(leitor.GetGDCMSeriesFileNames(str(pasta), ids[0]))
    leitor.MetaDataDictionaryArrayUpdateOn()
    img = leitor.Execute()
    meta = {k: (leitor.GetMetaData(0, t).strip() if leitor.HasMetaDataKey(0, t) else "")
            for k, t in TAGS.items()}
    return img, meta


def converter(img):
    """Imagem do ITK -> array (axial, AP, esq-dir) a 0,8 mm, HU limitados."""
    lpi = sitk.DICOMOrient(img, "LPI")
    direcao = np.array(lpi.GetDirection()).reshape(3, 3)
    # LPI no referencial LPS do ITK: i -> esquerda, j -> posterior, k -> inferior
    assert np.allclose(direcao, np.diag([1, 1, -1]), atol=1e-3), direcao
    esp_orig = np.array(lpi.GetSpacing())
    tam = [int(round(n * e / ESP)) for n, e in zip(lpi.GetSize(), esp_orig)]
    reamostrada = sitk.Resample(lpi, tam, sitk.Transform(), sitk.sitkLinear,
                                lpi.GetOrigin(), (ESP,) * 3, lpi.GetDirection(),
                                float(HU_MIN), sitk.sitkFloat32)
    arr = sitk.GetArrayFromImage(reamostrada)          # (k, j, i) = (axial, AP, esq-dir)
    bruto = (float(arr.min()), float(arr.max()))
    arr = np.clip(np.rint(arr), HU_MIN, HU_MAX).astype(np.int16)
    return arr, esp_orig, bruto


def main():
    exames = sys.argv[1:] or sorted(p.name for p in DICOM.iterdir() if p.is_dir())
    SAIDA_DADOS.mkdir(parents=True, exist_ok=True)
    SAIDA.mkdir(parents=True, exist_ok=True)
    linhas = []
    with open(SAIDA / "conversao.log", "a", encoding="utf-8") as log:
        def registrar(t):
            t = f"[{datetime.now():%Y-%m-%d %H:%M:%S}] {t}"
            print(t, flush=True)
            log.write(t + "\n")

        for exame in exames:
            img, meta = ler_serie(DICOM / exame)
            arr, esp_orig, bruto = converter(img)
            nome = nome_curto(exame)
            np.savez_compressed(SAIDA_DADOS / f"{nome}.npz", ct=arr)
            linha = {"exame": nome, "paciente": exame,
                     "dim_original_xyz": "x".join(map(str, img.GetSize())),
                     "espacamento_original_xyz_mm": "x".join(f"{e:.3f}" for e in esp_orig),
                     "dim_final_axial_ap_ed": "x".join(map(str, arr.shape)),
                     "hu_min_antes": round(bruto[0]), "hu_max_antes": round(bruto[1]),
                     "hu_min": int(arr.min()), "hu_max": int(arr.max()), **meta}
            linhas.append(linha)
            registrar(f"{exame} -> {nome}: {linha['dim_original_xyz']} voxels de "
                      f"{linha['espacamento_original_xyz_mm']} mm -> {linha['dim_final_axial_ap_ed']} "
                      f"(axial, AP, esq-dir) a {ESP} mm; HU {bruto[0]:.0f}..{bruto[1]:.0f} -> "
                      f"{arr.min()}..{arr.max()}; {meta['fabricante']} {meta['modelo']}, "
                      f"kernel {meta['kernel']}, corte {meta['espessura_mm']} mm, "
                      f"{meta['mas']} mAs, contraste '{meta['contraste']}'")
    arq = SAIDA / "conversao.csv"
    antigas = []
    if arq.exists():
        with open(arq, encoding="utf-8") as f:
            antigas = [l for l in csv.DictReader(f) if l["exame"] not in {x["exame"] for x in linhas}]
    with open(arq, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(linhas[0]))
        w.writeheader()
        w.writerows(antigas + linhas)


if __name__ == "__main__":
    main()
