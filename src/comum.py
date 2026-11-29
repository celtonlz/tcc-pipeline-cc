"""Definicoes compartilhadas pelos scripts do pipeline.

Base de dados: LIDC-IDRI, convertida por src/converter_lidc.py para o formato
do pipeline (array axial x AP x esq-dir, 0,8 mm isotropico, HU em
[-1000, 1000]), em dados_lidc/; resultados em resultados_lidc/ e validacao
manual em validacao_lidc/.
"""
from pathlib import Path

import nibabel as nib
import numpy as np

RAIZ = Path(__file__).resolve().parent.parent
ESP = 0.8  # mm, espacamento isotropico da LIDC-IDRI convertida
VOL_VOXEL_MM3 = ESP ** 3

# LIDC-IDRI: piloto de 12 series (3 por grupo de kernel/dose).
# Nome = "lidc" + numero do exame (LIDC-IDRI-0490 -> lidc0490).
EXAMES_LIDC_PILOTO = [
    "lidc0490", "lidc0648", "lidc0651",   # kernel padrao, dose de rotina
    "lidc0843", "lidc0655", "lidc0646",   # Siemens B30f, baixa dose (NLST)
    "lidc0554", "lidc0770", "lidc0532",   # Siemens B45f
    "lidc0742", "lidc0951", "lidc1006",   # Philips D
]

# LIDC-IDRI: os 11 exames do estudo: 7 do piloto sem contraste e 4 de lotes
# sorteados depois (2 Philips sem contraste: lidc0601, lidc0869; 2 Siemens
# B45f: lidc0424, lidc0776).
# Excluidos por contraste na imagem (src/conferir_contraste.py): lidc0490,
# lidc0651, lidc0742, lidc1006 (piloto); lidc0412, lidc0454, lidc0567,
# lidc0763, lidc0766, lidc0814, lidc0834, lidc0775, lidc0825 (lotes sorteados).
# Excluido por metal (fios de esternotomia): lidc0770. Excluido por
# truncamento (231 mm de cobertura, costelas 12 fora do campo): lidc0996.
EXAMES_LIDC = [
    "lidc0424", "lidc0532", "lidc0554", "lidc0601", "lidc0646", "lidc0648",
    "lidc0655", "lidc0776", "lidc0843", "lidc0869", "lidc0951",
]

DADOS = RAIZ / "dados_lidc"
RESULTADOS = RAIZ / "resultados_lidc"
EXAMES = EXAMES_LIDC
# validacao manual
PASTA_VALIDACAO = RAIZ / "validacao_lidc"
EXAMES_VALIDACAO = ["lidc0532", "lidc0951", "lidc0648"]

COSTELAS = [f"rib_{lado}_{i}" for lado in ("left", "right") for i in range(1, 13)]
ESTRUTURAS = ["costal_cartilages", "sternum"] + COSTELAS

# Matriz afim validada: array (axial, AP, esq-dir) -> NIfTI (esq-dir, AP, axial)
AFIM = np.diag([-ESP, -ESP, -ESP, 1.0])


def carregar_ct(nome):
    """Le o volume (axial, anteroposterior, esquerda-direita) em HU."""
    return np.load(DADOS / f"{nome}.npz")["ct"]


def pasta_exame(nome):
    return RESULTADOS / nome


def caminho_nifti(nome):
    return pasta_exame(nome) / f"{nome}.nii.gz"


def pasta_seg(nome):
    return pasta_exame(nome) / "seg"


def salvar_nifti(vol, caminho):
    """Grava um array no formato do .npz como NIfTI com a afim validada."""
    caminho.parent.mkdir(parents=True, exist_ok=True)
    nib.save(nib.Nifti1Image(vol.transpose(2, 1, 0).astype(np.int16), AFIM), caminho)


def salvar_mascara(mascara, caminho):
    """Grava uma mascara booleana (formato do .npz) como NIfTI uint8."""
    caminho.parent.mkdir(parents=True, exist_ok=True)
    nib.save(nib.Nifti1Image(mascara.transpose(2, 1, 0).astype(np.uint8), AFIM), caminho)


def ler_mascara(caminho):
    """Le uma mascara NIfTI e devolve no formato do array .npz (booleana)."""
    return np.asarray(nib.load(caminho).dataobj).transpose(2, 1, 0) > 0


def carregar_mascara(nome, estrutura):
    """Le uma mascara do TotalSegmentator e devolve no formato do array .npz."""
    return ler_mascara(pasta_seg(nome) / f"{estrutura}.nii.gz")
