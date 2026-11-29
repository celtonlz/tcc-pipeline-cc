"""Interface web local (Gradio).

Duas formas de entrada:
- escolher um dos 11 exames ja processados (le de resultados_lidc/<exame>/ e
  resultados_lidc/medidas.csv, sem recalcular);
- enviar um exame novo:
  a) serie DICOM compactada (.zip), convertida com as mesmas funcoes do
     src/converter_lidc.py (ler_serie e converter: LPI, 0,8 mm isotropico,
     HU em [-1000, 1000]);
  b) ou .npz ja no formato convertido (chave "ct", int16, eixos axial x AP x
     esq-dir, 0,8 mm, HU).
  Depois roda o pipeline completo com as mesmas funcoes e parametros do
  estudo: segmentar_lote.comando_totalseg (TotalSegmentator 2.18.0, CPU),
  refinamento.processar (dilatacao de 5 voxels, > 180 HU, medidas) e
  reconstrucao_3d.reconstruir (malhas e .glb). Resultados em
  resultados_lidc/interface/<nome>/; o log completo vai para interface.log.

Na tela: medidas (total e por lado), aviso de truncamento pela borda inferior
(mesma regra da coluna toca_borda_inferior), cortes axiais com controle
deslizante (TC em W 1000 / L 300 com a mascara refinada e a calcificacao
sobrepostas) e o modelo 3D (.glb da reconstrucao) no gr.Model3D.

Uso (na pasta do projeto, com o .venv ativo):
    python src/interface.py        e abrir http://127.0.0.1:7860
"""
import os

os.environ["GRADIO_ANALYTICS_ENABLED"] = "False"   # antes de importar o gradio

import csv
import re
import subprocess
import tempfile
import time
import traceback
import zipfile
from datetime import datetime
from functools import lru_cache
from pathlib import Path

import gradio as gr
import nibabel as nib
import numpy as np
import SimpleITK as sitk

from comum import ESP, ESTRUTURAS, EXAMES, RESULTADOS, pasta_exame, salvar_nifti
from conferir_contraste import LIMITE_HU, mediana_mediastino
from converter_lidc import converter, ler_serie
from reconstrucao_3d import reconstruir
from refinamento import gravar_csv, processar
from segmentar_lote import comando_totalseg

PASTA_INTERFACE = RESULTADOS / "interface"
PORTA = 7860
JANELA = (300 - 500, 300 + 500)              # W 1000 / L 300
COR_CART, ALFA_CART = (60, 120, 200), 0.45   # cartilagem nao calcificada (azul)
COR_CALC, ALFA_CALC = (200, 40, 40), 0.85    # calcificacao (vermelho)
AMPLIA = 2
LIMITE_SEG_S = 30 * 60

TEMA = gr.themes.Base(
    primary_hue=gr.themes.colors.gray, secondary_hue=gr.themes.colors.gray,
    neutral_hue=gr.themes.colors.gray,
    font=["system-ui", "Segoe UI", "Arial", "sans-serif"],
    font_mono=["Consolas", "monospace"],
    radius_size=gr.themes.sizes.radius_sm, text_size=gr.themes.sizes.text_sm,
    spacing_size=gr.themes.sizes.spacing_sm,
).set(
    body_background_fill="white", block_background_fill="white",
    block_shadow="none", block_label_shadow="none", shadow_drop="none",
    shadow_drop_lg="none", shadow_inset="none", shadow_spread="0px",
    input_shadow="none", input_shadow_focus="none",
    button_secondary_background_fill="white",
    button_secondary_background_fill_hover="#f3f4f6",
    button_secondary_border_color="#9ca3af",
    button_secondary_border_color_hover="#6b7280",
    button_secondary_text_color="#111827", button_secondary_shadow="none",
    button_border_width="1px",
    button_secondary_shadow_hover="none", button_secondary_shadow_active="none",
    color_accent="#6b7280", color_accent_soft="#e5e7eb",
    border_color_accent="#9ca3af", slider_color="#6b7280", loader_color="#9ca3af",
    checkbox_background_color_selected="#6b7280",
)
CSS = """
*, *::before, *::after { transition: none !important; animation: none !important; }
:root, html, body { color-scheme: light !important; background: #ffffff !important; }
footer { display: none !important; }
#processar { border: 1px solid #9ca3af !important; background: #ffffff !important;
             color: #111827 !important; max-width: 160px; }
#medidas table { border-collapse: collapse; }
#medidas th, #medidas td { padding: 2px 10px; border: 1px solid #d1d5db; font-weight: normal; }
#medidas th { background: #f3f4f6; }
"""
# sempre tema claro: se a URL nao tiver ?__theme=light, recarrega com ele
JS_TEMA_CLARO = """
() => {
  const u = new URL(window.location.href);
  if (u.searchParams.get('__theme') !== 'light') {
    u.searchParams.set('__theme', 'light');
    window.location.replace(u.href);
  }
}
"""
LEGENDA = (f"<span style='color:rgb{COR_CART}'>&#9632;</span> cartilagem (máscara refinada) &nbsp; "
           f"<span style='color:rgb{COR_CALC}'>&#9632;</span> calcificação (&gt; 180 HU) &nbsp; "
           "TC W 1000 / L 300; direita do paciente à esquerda da imagem")


# --- onde estao os arquivos de cada exame -------------------------------------

def pasta_de(chave):
    """chave = 'estudo:<exame>' ou 'interface:<nome>' -> (nome, pasta)."""
    tipo, nome = chave.split(":", 1)
    return nome, (pasta_exame(nome) if tipo == "estudo" else PASTA_INTERFACE / nome)


def ler_medidas(chave):
    nome, pasta = pasta_de(chave)
    arq = RESULTADOS / "medidas.csv" if chave.startswith("estudo:") else pasta / "medidas.csv"
    with open(arq, encoding="utf-8") as f:
        return {l["lado"]: l for l in csv.DictReader(f) if l["exame"] == nome}


def opcoes():
    ops = [(e, f"estudo:{e}") for e in EXAMES]
    if PASTA_INTERFACE.exists():
        for p in sorted(PASTA_INTERFACE.iterdir()):
            if (p / "medidas.csv").exists() and (p / "3d" / f"{p.name}_3d.glb").exists():
                ops.append((f"{p.name} (enviado)", f"interface:{p.name}"))
    return ops


@lru_cache(maxsize=2)
def volumes(chave):
    """TC, refinada e calcificacao no formato do array (axial, AP, esq-dir)."""
    nome, pasta = pasta_de(chave)

    def ler(caminho):
        return np.asarray(nib.load(caminho).dataobj).transpose(2, 1, 0)

    return (ler(pasta / f"{nome}.nii.gz"),
            ler(pasta / "refinamento" / "refinada.nii.gz") > 0,
            ler(pasta / "refinamento" / "calcificacao.nii.gz") > 0)


# --- saidas na tela -------------------------------------------------------------

def num(x, casas=2):
    return f"{float(x):.{casas}f}".replace(".", ",")


def tabela(med):
    linhas = ["| Lado | Volume total (mL) | Volume calcificado (mL) | Fração calcificada (%) |",
              "|---|---|---|---|"]
    for lado, rotulo in (("total", "Total"), ("esquerdo", "Esquerdo"), ("direito", "Direito")):
        m = med[lado]
        fr = num(100 * float(m["fracao_calc"])) if m["fracao_calc"] != "" else "-"
        linhas.append(f"| {rotulo} | {num(m['vol_refinada_ml'])} | {num(m['vol_calc_ml'])} | {fr} |")
    return "\n".join(linhas)


def aviso_borda(med):
    t = med["total"]
    if t.get("toca_borda_inferior") == "sim":
        return (f"Atenção: a máscara toca o último corte do exame ({t['voxels_ultimo_corte']} "
                f"voxels); o volume pode estar truncado (subestimado).")
    return "A máscara não toca o último corte do exame."


def corte_inicial(ref):
    acum = np.cumsum(ref.sum(axis=(1, 2)))
    return int(np.searchsorted(acum, acum[-1] / 2))


def imagem_corte(chave, k, sobrepor=True):
    ct, ref, calc = volumes(chave)
    k = int(np.clip(k, 0, ct.shape[0] - 1))
    g = np.clip((ct[k].astype(np.float32) - JANELA[0]) / (JANELA[1] - JANELA[0]), 0, 1) * 255
    rgb = np.repeat(g[..., None], 3, axis=2)
    if sobrepor:
        for m, cor, a in ((ref[k] & ~calc[k], COR_CART, ALFA_CART), (calc[k], COR_CALC, ALFA_CALC)):
            rgb[m] = (1 - a) * rgb[m] + a * np.array(cor, np.float32)
    rgb = np.repeat(np.repeat(rgb, AMPLIA, axis=0), AMPLIA, axis=1)
    texto = (f"Corte k = {k} de {ct.shape[0] - 1} (0 = superior; S = {num(-ESP * k, 1)} mm): "
             f"refinada {int(ref[k].sum())} voxels, calcificação {int(calc[k].sum())}.")
    return rgb.astype(np.uint8), texto


def resumo(chave, med):
    nome, _ = pasta_de(chave)
    ct, _, _ = volumes(chave)
    origem = "exame do estudo" if chave.startswith("estudo:") else "exame enviado"
    return (f"**{nome}** ({origem}): {ct.shape[0]} × {ct.shape[1]} × {ct.shape[2]} voxels de "
            f"0,8 mm; extensão da máscara {num(med['total']['extensao_craniocaudal_mm'], 1)} mm.")


def mostrar(chave):
    nome, pasta = pasta_de(chave)
    med = ler_medidas(chave)
    ct, ref, _ = volumes(chave)
    k = corte_inicial(ref)
    img, texto = imagem_corte(chave, k)
    return (chave, resumo(chave, med), tabela(med), aviso_borda(med),
            gr.update(minimum=0, maximum=ct.shape[0] - 1, value=k), img, texto,
            str(pasta / "3d" / f"{nome}_3d.glb"))


# --- pipeline para um exame enviado --------------------------------------------

def pasta_da_serie(raiz):
    """Unica pasta com uma serie DICOM dentro do .zip extraido."""
    leitor = sitk.ImageSeriesReader()
    pastas = [p for p in [raiz, *raiz.rglob("*")]
              if p.is_dir() and leitor.GetGDCMSeriesIDs(str(p))]
    if len(pastas) != 1:
        raise ValueError(f"esperada 1 série DICOM no .zip; encontradas {len(pastas)}")
    return pastas[0]


def extrair_zip(arquivo, destino):
    with zipfile.ZipFile(arquivo) as z:
        raiz = destino.resolve()
        for m in z.infolist():                       # protege contra caminhos fora da pasta
            if not (destino / m.filename).resolve().is_relative_to(raiz):
                raise ValueError(f"caminho inválido no .zip: {m.filename}")
        z.extractall(destino)


def processar_envio(arquivo):
    """Gerador: (andamento, chave). Atualiza so a caixa de andamento."""
    registros, arq_log = [], [None]

    def passo(texto):
        registros.append(texto)
        if arq_log[0]:
            with open(arq_log[0], "a", encoding="utf-8") as f:
                f.write(f"[{datetime.now():%Y-%m-%d %H:%M:%S}] {texto}\n")
        return "\n".join(registros[-3:])

    if arquivo is None:
        yield passo("Escolha um arquivo .zip (série DICOM) ou .npz."), None
        return
    caminho = Path(arquivo)
    nome = re.sub(r"[^A-Za-z0-9_-]", "_", caminho.stem)
    pasta = PASTA_INTERFACE / nome
    pasta_seg = pasta / "seg"
    try:
        pasta.mkdir(parents=True, exist_ok=True)
        arq_log[0] = pasta / "interface.log"
        inicio_total = time.time()
        yield passo(f"Lendo {caminho.name}..."), None

        # 1. leitura: serie DICOM (.zip) ou .npz no formato convertido
        if caminho.suffix.lower() == ".zip":
            with tempfile.TemporaryDirectory() as tmp:
                extrair_zip(caminho, Path(tmp))
                img, meta = ler_serie(pasta_da_serie(Path(tmp)))
                vol, esp_orig, _ = converter(img)
            passo(f"DICOM {meta['fabricante'].title()} {meta['modelo']}, kernel {meta['kernel']}")
            yield passo(f"Convertido: {vol.shape[0]} × {vol.shape[1]} × {vol.shape[2]} a 0,8 mm"), None
        elif caminho.suffix.lower() == ".npz":
            with np.load(caminho) as dados:
                if "ct" not in dados:
                    yield passo(f"ERRO: o .npz não tem a chave 'ct' ({list(dados.keys())})."), None
                    return
                vol = dados["ct"]
            if vol.ndim != 3 or not np.issubdtype(vol.dtype, np.integer):
                yield passo(f"ERRO: esperado volume 3D de inteiros; veio {vol.shape}, {vol.dtype}."), None
                return
            yield passo(f".npz {vol.shape[0]} × {vol.shape[1]} × {vol.shape[2]} (0,8 mm assumido)"), None
        else:
            yield passo("ERRO: envie .zip (série DICOM) ou .npz."), None
            return
        med_hu, _ = mediana_mediastino(vol)
        if med_hu > LIMITE_HU:
            yield passo(f"Aviso: possível contraste (sangue {med_hu:.0f} HU)"), None
        nii = pasta / f"{nome}.nii.gz"
        salvar_nifti(vol, nii)

        # 2. segmentacao (subprocesso), com o tempo decorrido
        cmd = comando_totalseg(nii, pasta_seg)
        yield passo("1/3 Segmentação..."), None
        inicio = time.time()
        with open(pasta / "totalsegmentator.log", "w", encoding="utf-8") as saida:
            saida.write(" ".join(cmd) + "\n")
            saida.flush()
            proc = subprocess.Popen(cmd, stdout=saida, stderr=subprocess.STDOUT)
            ultimo = 0
            while proc.poll() is None:
                dec = time.time() - inicio
                if dec - ultimo >= 15:
                    ultimo = dec
                    registros[-1] = f"1/3 Segmentação... {num(dec / 60, 1)} min"
                    yield "\n".join(registros[-3:]), None
                if dec > LIMITE_SEG_S:
                    subprocess.run(["taskkill", "/PID", str(proc.pid), "/T", "/F"],
                                   capture_output=True)
                    proc.wait()
                    yield passo("ERRO: segmentação passou de 30 min e foi encerrada."), None
                    return
                time.sleep(1)
        t_seg = time.time() - inicio
        faltam = [e for e in ESTRUTURAS if not (pasta_seg / f"{e}.nii.gz").exists()]
        if proc.returncode != 0 or faltam:
            yield passo(f"ERRO: TotalSegmentator, código {proc.returncode}; máscaras ausentes "
                        f"{faltam[:3]} (ver totalsegmentator.log)."), None
            return
        yield passo(f"1/3 Segmentação: {num(t_seg / 60, 1)} min"), None

        # 3. refinamento, calcificacao e medidas
        yield passo("2/3 Refinamento e medidas..."), None
        med, sens, cost, qual, fora = processar(
            nome, vol=vol, pasta_seg=pasta_seg, pasta_saida=pasta / "refinamento",
            pasta_figura=pasta)
        del vol
        gravar_csv(pasta / "medidas.csv", med)
        gravar_csv(pasta / "sensibilidade_dilatacao.csv", sens)
        gravar_csv(pasta / "costela_esterno.csv", cost)
        gravar_csv(pasta / "qualidade_mascara.csv", [qual])
        gravar_csv(pasta / "fora_do_corpo.csv", [fora])

        # 4. malhas e modelo 3D
        yield passo("3/3 Malhas e modelo 3D..."), None
        linha, _ = reconstruir(nome, pasta / "refinamento", pasta / "3d", med[0])
        gravar_csv(pasta / "reconstrucao_3d.csv", [linha])
        volumes.cache_clear()
        yield passo(f"Concluído: {num((time.time() - inicio_total) / 60, 1)} min "
                    f"(segmentação {num(t_seg / 60, 1)})"), f"interface:{nome}"
    except Exception as erro:
        if arq_log[0]:
            with open(arq_log[0], "a", encoding="utf-8") as f:
                f.write(traceback.format_exc())
        yield passo(f"ERRO: {erro}"), None


def concluir(chave):
    """Fim do envio: so troca o item da lista (a exibicao vem do evento da lista)."""
    if not chave:
        return gr.skip()
    return gr.update(choices=opcoes(), value=chave)


# --- layout -------------------------------------------------------------------

with gr.Blocks(title="Cartilagens costais em TC", analytics_enabled=False) as demo:
    gr.Markdown("**Cartilagens costais em TC de tórax:** segmentação, calcificação "
                "(> 180 HU), medidas e modelo 3D. Ferramenta de pesquisa, sem "
                "finalidade diagnóstica; os dados ficam neste computador.")
    estado = gr.State(None)
    chave_envio = gr.State(None)
    with gr.Row(equal_height=False):
        with gr.Column(scale=1, min_width=280):
            with gr.Tab("Exame processado"):
                escolha = gr.Dropdown(choices=opcoes(), value=f"estudo:{EXAMES[0]}",
                                      label="Exame", interactive=True)
            with gr.Tab("Enviar exame"):
                arquivo = gr.File(label="Série DICOM (.zip) ou .npz convertido",
                                  file_types=[".zip", ".npz"], type="filepath", height=90)
                botao = gr.Button("Processar", variant="secondary", size="sm",
                                  elem_id="processar")
            andamento = gr.Textbox(label="Andamento", lines=3, max_lines=3,
                                   interactive=False, autoscroll=False, elem_id="andamento")
        with gr.Column(scale=2, elem_id="painel_medidas"):
            info = gr.Markdown()
            medidas = gr.Markdown(elem_id="medidas")
            aviso = gr.Markdown(elem_id="aviso")
            gr.Markdown("Volume total = máscara refinada; lados pelo plano médio do esterno; "
                        "fração = calcificado / total.")
    with gr.Row(equal_height=False):
        with gr.Column(scale=1, elem_id="painel_cortes"):
            corte = gr.Image(label="Corte axial", type="numpy", interactive=False, height=360,
                             buttons=["download"], elem_id="corte")
            controle = gr.Slider(0, 1, value=0, step=1, label="Corte (k)")
            sobrepor = gr.Checkbox(value=True, label="Sobrepor máscaras")
            legenda_corte = gr.Markdown()
            gr.HTML(f"<div style='font-size:0.85em'>{LEGENDA}</div>")
        with gr.Column(scale=1, elem_id="painel_3d"):
            modelo = gr.Model3D(label="Modelo 3D (cartilagem semitransparente; calcificação "
                                      "em laranja, como no arquivo .glb)",
                                clear_color=(1.0, 1.0, 1.0, 1.0), height=360,
                                elem_id="modelo3d")
            gr.Markdown("Arraste para girar; roda do mouse para aproximar (malhas em mm).")

    saidas_exame = [estado, info, medidas, aviso, controle, corte, legenda_corte, modelo]
    escolha.change(mostrar, escolha, saidas_exame, show_progress="minimal")
    demo.load(mostrar, escolha, saidas_exame, show_progress="minimal")
    for evento in (controle.change, sobrepor.change):
        evento(lambda c, k, s: imagem_corte(c, k, s) if c else (None, ""),
               [estado, controle, sobrepor], [corte, legenda_corte], show_progress="hidden")
    botao.click(processar_envio, arquivo, [andamento, chave_envio], show_progress="hidden") \
        .then(concluir, chave_envio, escolha, show_progress="hidden")


if __name__ == "__main__":
    demo.queue().launch(server_name="127.0.0.1", server_port=PORTA, share=False,
                        allowed_paths=[str(RESULTADOS)], inbrowser=False,
                        theme=TEMA, css=CSS, js=JS_TEMA_CLARO)
