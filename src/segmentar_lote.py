"""Segmentacao em lote com o TotalSegmentator (CPU).

Para cada exame: converte o .npz em NIfTI, roda o TotalSegmentator com
--roi_subset (cartilagens costais, esterno e as 24 costelas) e mede o tempo
e o pico de memoria. Exames com todas as mascaras ja gravadas sao pulados
(use --refazer para rodar de novo).

Saidas:
    resultados_lidc/<exame>/<exame>.nii.gz        volume convertido
    resultados_lidc/<exame>/seg/<estrutura>.nii.gz mascaras
    resultados_lidc/segmentacao/segmentacao.csv    uma linha por exame
    resultados_lidc/segmentacao/segmentacao.log    registro em texto

Uso (na pasta do projeto):
    python src/segmentar_lote.py                 # todos os selecionados
    python src/segmentar_lote.py lidc0532 lidc0951
    python src/segmentar_lote.py --refazer lidc0532
"""
import csv
import subprocess
import sys
import threading
import time
from datetime import datetime
from pathlib import Path

import psutil

from comum import (EXAMES, ESTRUTURAS, COSTELAS, RESULTADOS, VOL_VOXEL_MM3,
                   carregar_ct, caminho_nifti, pasta_seg, salvar_nifti,
                   carregar_mascara)

SAIDA = RESULTADOS / "segmentacao"
TOTALSEG = Path(sys.executable).parent / "TotalSegmentator.exe"
LIMITE_S = 30 * 60  # tempo maximo por exame antes de considerar travado
CAMPOS = ["exame", "formato", "hu_min", "hu_max", "codigo_saida", "tempo_s",
          "pico_memoria_gb", "voxels_cartilagem", "volume_cartilagem_ml",
          "voxels_esterno", "costelas_encontradas", "costelas_ausentes", "data"]


def registrar(texto):
    linha = f"[{datetime.now():%Y-%m-%d %H:%M:%S}] {texto}"
    print(linha, flush=True)
    with open(SAIDA / "segmentacao.log", "a", encoding="utf-8") as f:
        f.write(linha + "\n")


def comando_totalseg(nii, pasta):
    """Comando do TotalSegmentator usado no pipeline (tambem pela interface).

    --nr_thr_saving 1: o padrao (6) abre 6 processos de gravacao; no Windows
    cada um recarrega as bibliotecas (~1,2 GB) e a memoria pode acabar.
    """
    return [str(TOTALSEG), "-i", str(nii), "-o", str(pasta),
            "--device", "cpu", "--nr_thr_resamp", "1", "--nr_thr_saving", "1",
            "--roi_subset", *ESTRUTURAS]


def ja_segmentado(nome):
    return all((pasta_seg(nome) / f"{e}.nii.gz").exists() for e in ESTRUTURAS)


def rodar_com_medida(cmd):
    """Executa o comando e devolve (codigo, segundos, pico de RSS em GB)."""
    pico = [0]
    inicio = time.time()
    with open(SAIDA / "totalsegmentator_saida.log", "a", encoding="utf-8") as saida:
        saida.write(f"\n===== {' '.join(cmd)}\n")
        saida.flush()
        proc = subprocess.Popen(cmd, stdout=saida, stderr=subprocess.STDOUT)

        def medir():
            p = psutil.Process(proc.pid)
            while proc.poll() is None:
                try:
                    total = p.memory_info().rss + sum(
                        c.memory_info().rss for c in p.children(recursive=True))
                    pico[0] = max(pico[0], total)
                except (psutil.Error, OSError):
                    pass
                time.sleep(0.5)

        t = threading.Thread(target=medir, daemon=True)
        t.start()
        try:
            proc.wait(timeout=LIMITE_S)
        except subprocess.TimeoutExpired:
            # processo travado: encerra a arvore inteira (subprocessos inclusive)
            subprocess.run(["taskkill", "/PID", str(proc.pid), "/T", "/F"],
                           capture_output=True)
            proc.wait()
            registrar(f"tempo limite de {LIMITE_S / 60:.0f} min excedido; processo encerrado")
        t.join(timeout=2)
    return proc.returncode, time.time() - inicio, pico[0] / 1e9


def resumir_mascaras(nome):
    cart = carregar_mascara(nome, "costal_cartilages")
    est = carregar_mascara(nome, "sternum")
    ausentes = [c for c in COSTELAS if not carregar_mascara(nome, c).any()]
    return {
        "voxels_cartilagem": int(cart.sum()),
        "volume_cartilagem_ml": round(cart.sum() * VOL_VOXEL_MM3 / 1000, 1),
        "voxels_esterno": int(est.sum()),
        "costelas_encontradas": len(COSTELAS) - len(ausentes),
        "costelas_ausentes": " ".join(ausentes),
    }


def processar(nome, refazer):
    if ja_segmentado(nome) and not refazer:
        registrar(f"{nome}: mascaras ja existem, pulando")
        return None

    vol = carregar_ct(nome)
    linha = {"exame": nome, "formato": "x".join(map(str, vol.shape)),
             "hu_min": int(vol.min()), "hu_max": int(vol.max()),
             "data": f"{datetime.now():%Y-%m-%d %H:%M}"}
    nii = caminho_nifti(nome)
    salvar_nifti(vol, nii)
    del vol
    registrar(f"{nome}: formato {linha['formato']}, HU de {linha['hu_min']} "
              f"a {linha['hu_max']}; segmentando")

    cmd = comando_totalseg(nii, pasta_seg(nome))
    codigo, seg, pico = rodar_com_medida(cmd)
    linha.update(codigo_saida=codigo, tempo_s=round(seg, 1),
                 pico_memoria_gb=round(pico, 2))
    if codigo == 0 and ja_segmentado(nome):
        linha.update(resumir_mascaras(nome))
    registrar(f"{nome}: codigo {codigo}, {seg / 60:.1f} min, pico {pico:.1f} GB, "
              f"cartilagem {linha.get('volume_cartilagem_ml', '-')} mL, "
              f"costelas {linha.get('costelas_encontradas', '-')}/24")
    return linha


def main():
    args = sys.argv[1:]
    refazer = "--refazer" in args
    nomes = [a for a in args if not a.startswith("--")] or EXAMES
    SAIDA.mkdir(parents=True, exist_ok=True)
    registrar(f"Inicio do lote: {len(nomes)} exames; estruturas: "
              f"costal_cartilages, sternum e 24 costelas")

    arq_csv = SAIDA / "segmentacao.csv"
    novo = not arq_csv.exists()
    for nome in nomes:
        try:
            linha = processar(nome, refazer)
        except Exception as erro:  # registra e segue para o proximo exame
            registrar(f"{nome}: ERRO {erro!r}")
            continue
        if linha is None:
            continue
        with open(arq_csv, "a", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=CAMPOS)
            if novo:
                w.writeheader()
                novo = False
            w.writerow(linha)
    registrar("Fim do lote")


if __name__ == "__main__":
    main()
