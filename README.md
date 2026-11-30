# Cartilagens costais em TC de tórax

Código do TCC: pipeline que recebe uma TC de tórax e devolve a segmentação
das cartilagens costais, o volume total, o volume e a fração calcificados
(> 180 HU), medidas por lado e um modelo 3D, com uma interface web local.
Ferramenta de pesquisa, sem finalidade diagnóstica.

## Dados: LIDC-IDRI

Os exames do estudo vêm da coleção **LIDC-IDRI** (The Cancer Imaging Archive),
sob a licença **CC BY 3.0**, com dados desidentificados pela TCIA. Citação
obrigatória:

- Armato SG 3rd et al. The Lung Image Database Consortium (LIDC) and Image
  Database Resource Initiative (IDRI): a completed reference database of lung
  nodules on CT scans. *Medical Physics*, 2011.
- Dados: The Cancer Imaging Archive, DOI 10.7937/K9/TCIA.2015.LO9QL9SX.

As séries foram baixadas do NCI Imaging Data Commons (`idc-index`) para
`D:/tcc_lidc/dicom/<código>/` e convertidas por `src/converter_lidc.py`. A
conversão reorienta a imagem, reamostra para 0,8 mm isotrópico e limita os HU
a [−1000, 1000]. Os 11 exames do estudo estão listados em `src/comum.py`
(`EXAMES_LIDC`).

O repositório tem o código e a tabela `series_lidc.csv`. Exames, máscaras,
malhas, resultados e as anotações manuais da validação ficam fora (ver
`.gitignore`).

### Séries usadas

`series_lidc.csv` identifica a série exata de cada um dos 11 exames, já que
alguns códigos da coleção LIDC-IDRI têm mais de uma série: nome do exame no
projeto, código da coleção, `SeriesInstanceUID`, fabricante, kernel e
espessura do corte (mm).

Para baixar as mesmas séries (cerca de 2,3 GB), com o `.venv` ativo e na pasta
do projeto:

```
python -c "import csv; from idc_index import IDCClient; c = IDCClient(); [c.download_from_selection(downloadDir='D:/tcc_lidc/dicom/' + l['codigo_lidc'], seriesInstanceUID=[l['series_instance_uid']], dirTemplate='') for l in csv.DictReader(open('series_lidc.csv'))]"
```

Cada série vai para `D:/tcc_lidc/dicom/<código>/`, a pasta que o
`src/converter_lidc.py` lê. Para usar outra pasta, troque `downloadDir` no
comando e a linha `DICOM = Path(...)` do script.

## Instalação (Windows, só CPU)

Python 3.13:

```
python -m venv .venv
.venv\Scripts\activate
pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

Antes de segmentar, desative as estatísticas de uso do TotalSegmentator: em
`%USERPROFILE%\.totalsegmentator\config.json`, defina
`"send_usage_stats": false`.

## Como reproduzir (na pasta do projeto, com o `.venv` ativo)

1. `python src/converter_lidc.py`: DICOM → `dados_lidc/<exame>.npz`.
2. `python src/conferir_contraste.py` e `python src/conferir_metal_lidc.py`:
   conferência de contraste e de metal (critérios de seleção).
3. `python src/segmentar_lote.py`: TotalSegmentator 2.18.0 em CPU
   (cartilagens, esterno e costelas).
4. `python src/refinamento.py`: refinamento, calcificação e medidas
   (`resultados_lidc/medidas.csv`); depois `python src/borda_inferior.py`
   (truncamento pela borda inferior) e `python src/ruido.py` (ruído perto das
   cartilagens).
5. `python src/reconstrucao_3d.py`: malhas por marching cubes.
6. Validação: `python src/preparar_validacao.py` (kit para anotar no 3D
   Slicer), `python src/validacao_dice.py` (Dice e NSD com as anotações) e
   `python src/formas_sinteticas.py` (formas de volume conhecido; não usa os
   exames).
7. Figuras: `python src/figura_refinamento.py`, `python src/figura_3d.py`
   (as duas usam o lidc0532 por padrão), `python src/figura_validacao.py` e
   `python src/figura_planos.py`.

As saídas vão para `resultados_lidc/`.

## Rodar com outros exames

Os scripts geram as mesmas tabelas e figuras com qualquer série de TC de
tórax em DICOM (de preferência com cortes de até 1 mm e sem contraste). Antes
de começar:

1. **Pasta dos DICOM:** coloque cada série em `D:/tcc_lidc/dicom/<código>/`
   (por exemplo, `D:/tcc_lidc/dicom/LIDC-IDRI-0123/`) ou troque o caminho na
   linha `DICOM = Path(...)` de `src/converter_lidc.py`. O exame recebe o nome
   `lidc` + o número do código (`lidc0123`).
2. **Lista de exames:** em `src/comum.py`, troque os nomes da lista
   `EXAMES_LIDC` pelos dos seus exames. Os scripts usam essa lista quando
   rodam sem argumentos. Também é possível passar os nomes no comando (por
   exemplo, `python src/refinamento.py lidc0123`); nesse caso,
   `refinamento.py` e `reconstrucao_3d.py` gravam as tabelas com o sufixo
   `_parcial`, e `ruido.py` usa sempre a lista.
3. **Validação manual:** em `src/comum.py`, ponha em `EXAMES_VALIDACAO` os
   exames que serão anotados. Rode `python src/preparar_validacao.py`, anote
   no 3D Slicer os cortes indicados em `validacao_lidc/cortes.csv`, salve cada
   anotação como `validacao_lidc/<exame>/anotacao.nii.gz` e rode
   `python src/validacao_dice.py`.

Depois, siga os passos de "Como reproduzir". As tabelas ficam em
`resultados_lidc/`:

| Tabela | Script |
|---|---|
| `conversao/conversao.csv` | `converter_lidc.py` |
| `segmentacao/segmentacao.csv` | `segmentar_lote.py` |
| `medidas.csv` | `refinamento.py` e `borda_inferior.py` |
| `refinamento/sensibilidade_dilatacao.csv` | `refinamento.py` |
| `qualidade_exames.csv` | `ruido.py` |
| `reconstrucao_3d.csv` | `reconstrucao_3d.py` |
| `validacao/formas_sinteticas.csv` | `formas_sinteticas.py` (não usa exames) |
| `validacao/dice.csv` | `validacao_dice.py` (precisa das anotações) |

Na primeira execução, o TotalSegmentator baixa os modelos da internet. Em
CPU, a segmentação leva alguns minutos por exame (testado com 16 GB de RAM).

## Interface web

```
python src/interface.py
```

e abra http://127.0.0.1:7860 no navegador.

- **Exame processado:** escolha um dos 11 exames do estudo. Os resultados são
  lidos de `resultados_lidc/`, sem recalcular.
- **Enviar exame:** aceita dois formatos.
  - **Série DICOM compactada (.zip):** uma série por arquivo. É convertida com
    as mesmas funções do `src/converter_lidc.py`.
  - **`.npz` já convertido:** chave `"ct"`; eixos axial, anteroposterior e
    esquerda-direita; 0,8 mm; HU.

  Depois roda o pipeline completo, com as mesmas funções e os mesmos
  parâmetros do estudo: TotalSegmentator em CPU, refinamento, calcificação,
  medidas e malhas. A segmentação leva alguns minutos. Os resultados vão para
  `resultados_lidc/interface/<nome>/`.
- A interface roda localmente, no computador de quem a executa: servidor em
  127.0.0.1, sem link público e sem envio de estatísticas de uso do Gradio.

## Scripts (`src/`)

| Script | Função |
|---|---|
| `comum.py` | Definições compartilhadas (pastas, exames, espaçamento, leitura e gravação) |
| `converter_lidc.py` | DICOM → formato do pipeline (0,8 mm, HU) |
| `conferir_contraste.py`, `conferir_metal_lidc.py` | Conferência de contraste e de metal (seleção dos exames) |
| `inspecionar_candidatos.py` | Limites do corpo e projeções de inspeção (usado pelo refinamento e pela interface) |
| `segmentar_lote.py` | Segmentação (TotalSegmentator) |
| `refinamento.py` | Refinamento, calcificação e medidas |
| `borda_inferior.py` | Colunas de truncamento pela borda inferior no `medidas.csv` |
| `ruido.py` | Ruído no músculo perto das cartilagens (`qualidade_exames.csv`) |
| `reconstrucao_3d.py` | Malhas (marching cubes) e modelo `.glb` |
| `preparar_validacao.py`, `validacao_dice.py`, `formas_sinteticas.py` | Validação |
| `figura_refinamento.py`, `figura_3d.py`, `figura_validacao.py`, `figura_planos.py` | Figuras da monografia |
| `interface.py` | Interface web (Gradio) |
