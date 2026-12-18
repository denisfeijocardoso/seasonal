# Previsao Climatica Sazonal - Multimodelo

Sistema em Python para geracao operacional de previsoes climaticas sazonais, com modelos individuais e multimodelo.

Os multimodelos sao gerados usando as bases NMME e Copernicus/C3S, alem do modelo BAM - Brazilian Global Atmospheric Model, do CPTEC/INPE, e do ECHAM processado na FUNCEME.

O pipeline processa previsoes em tempo real, aplica calibracoes, gera produtos em NetCDF, mapas, curvas por ponto e documentacao da versao do multimodelo.

## Ambiente

Ative o ambiente antes de executar:

```bash
source /scripts/subsaz/miniconda3/etc/profile.d/conda.sh
conda activate /scripts/subsaz/miniconda3/envs/subc
```

Dependencias principais:

```bash
pip install numpy pandas requests beautifulsoup4 tqdm xarray cftime cdsapi netCDF4 python-dateutil scipy joblib lifelines scikit-learn matplotlib cartopy lxml
```

No ambiente operacional, a lista de dependencias tambem esta em `requirements.txt`.

## Estrutura

O repositorio GitHub contem `src/` e este README. Os scripts auxiliares, testes, visualizadores e arquivos de dados ficam no ambiente local.

```text
src/
  calibration/   Metodos de calibracao: regressao, COX e sem calibracao
  config/        Configuracoes de modelos, variaveis, periodos e caminhos
  curves/        Geracao de curvas por ponto para o multimodelo
  data/          Download e interpolacao de dados
  forecast/      Processamento da previsao em tempo real
  hindcast/      Processamento dos hindcasts
  io/            Escrita de NetCDFs, caminhos e README de versao
  observation/   Estatisticas observacionais
  plotting/      Mapas em Python e recursos de plotagem
  processing/    Agregacoes mensais/sazonais e montagem de produtos
  run/           Entrypoints executaveis
  verification/  Rotinas de verificacao
```

Diretorios auxiliares do ambiente local:

```text
scripts/legacy/grads/  Scripts GrADS e executor histórico, fora do fluxo operacional

streamlit/
  app.py         Visualizador local das figuras geradas
```

## Configuracao

As principais configuracoes ficam em:

```text
src/config/models.yaml
src/config/parameters_run.yaml
src/config/variables_download.yaml
src/config/paths.py
```

O periodo climatologico e definido em `parameters_run.yaml`. Para Copernicus/C3S, janeiro usa 1994–2016 (23 anos) em todos os modelos e no multimodelo, devido a ausencia documentada do UKMO em janeiro de 1993. De fevereiro a dezembro, utiliza-se 1993–2016. O NMME utiliza 1991–2020 em todos os meses. A configuracao e aplicada a prontidao dos hindcasts para calculo, interpolacao operacional, observacoes, calibracao operacional e validacao cruzada. O download do arquivo historico continua tentando todos os anos de 1993–2016 para todos os modelos, inclusive UKMO em janeiro. Quando o CDS/MARS informa que um arquivo esta indisponivel, o download registra o aviso e segue para os demais anos.

`models.yaml` define modelos, versoes, diretorios e a versao do multimodelo (`multimodel_version`). Essa versao controla a pasta de saida, por exemplo:

```text
/dados/mmclima/multimodelo/seasonal/posproc/nmme/v1
/dados/mmclima/multimodelo/seasonal/figures/nmme/v1
```

Ao mudar a versao do multimodelo no YAML, o pipeline passa a escrever em `v2`, `v3`, etc.

## Pipeline Operacional

O entrypoint recomendado e:

```bash
python -m src.run.operational --base nmme --year 2026 --month 6
```

Ele executa:

1. `realtime`: download, interpolacao, produtos NetCDF, README da versao e mapas;
2. validacao minima dos NetCDFs do multimodelo;
3. `curves`: curvas do multimodelo por ponto.

Opcionalmente, com `--run-verification`, tambem executa `operational_verification`.

Exemplo para uma variavel:

```bash
python -m src.run.operational --base nmme --year 2026 --month 6 --var prec
```

Gerar somente as curvas, usando NetCDFs ja existentes (sem download, interpolacao,
produtos, mapas ou verificacao):

```bash
python -m src.run.operational --base nmme --year 2026 --month 6 --only-curves
```

Refazer somente as curvas, mesmo que as figuras ja existam:

```bash
python -m src.run.operational --base nmme --year 2026 --month 6 --only-curves --overwrite-curves
```

Pular curvas:

```bash
python -m src.run.operational --base nmme --year 2026 --month 6 --skip-curves
```

Refazer curvas ja existentes:

```bash
python -m src.run.operational --base nmme --year 2026 --month 6 --overwrite-curves
```

Rodar tambem a verificacao operacional e seus mapas:

```bash
python -m src.run.operational --base nmme --year 2026 --month 6 --run-verification
```

Rodar tambem a verificacao operacional excluindo um modelo apenas da etapa de verificacao:

```bash
python -m src.run.operational --base nmme --year 2026 --month 6 --run-verification --exclude-verification-model cansips
```

Rodar somente verificacao operacional:

```bash
python -m src.run.operational --base nmme --year 2026 --month 6 --skip-realtime --run-verification
```

Para a base `copernicus`, o pipeline operacional confere os hindcasts brutos e interpolados dos modelos configurados antes de gerar os produtos. O modulo `src/run/copernicus_hindcast_readiness.py` baixa os arquivos ausentes, completa as interpolacoes e interrompe a rodada quando persistem pendencias ou arquivos invalidos. As opcoes `--skip-hindcast-download` e `--skip-hindcast-interpolation` permitem desativar essas etapas.

Principais opcoes de controle do `operational`:

- `--only-curves`: valida os NetCDFs existentes e gera somente as curvas;
- `--overwrite-curves`: refaz curvas que ja existem;
- `--skip-curves`: executa o pipeline de previsao sem gerar curvas;
- `--skip-realtime`: pula todo o pipeline de previsao, incluindo validacao e curvas;
- `--skip-validation`: pula a validacao minima dos NetCDFs do multimodelo;
- `--run-verification`: executa tambem a verificacao operacional.

## Mapas

A geracao de mapas usa Python, e e enfileirada apos a escrita dos NetCDFs. A fila pode rodar em paralelo:

```bash
--map-workers 4
```

Mapas ja existentes sao pulados automaticamente.

## Curvas

As curvas do multimodelo sao geradas por:

```bash
python -m src.run.curves --base nmme --year 2026 --month 6
```

Por padrao, curvas ja existentes sao puladas. Para sobrescrever:

```bash
python -m src.run.curves --base nmme --year 2026 --month 6 --overwrite
```

## Execucao Realtime Direta

Para rodar apenas a etapa realtime:

```bash
python -m src.run.realtime --base nmme --year 2026 --month 6
```

Rodar so uma variavel:

```bash
python -m src.run.realtime --base nmme --year 2026 --month 6 --var t2mt
```

Rodar mapas a partir de NetCDFs ja existentes:

```bash
python -m src.run.realtime --base nmme --year 2026 --month 6 --skip-products
```

## Verificacao Operacional

Para baixar/interpolar hindcasts, rodar a verificacao e gerar mapas das metricas:

```bash
python -m src.run.operational_verification --base nmme --year 2026 --month 6
```

Para reaproveitar hindcasts ja baixados/interpolados:

```bash
python -m src.run.operational_verification --base nmme --year 2026 --month 6 --skip-download --skip-interpolation
```

Para reaproveitar hindcasts ja baixados/interpolados e excluir temporariamente um modelo do multimodelo/verificacao:

```bash
python -m src.run.operational_verification --base nmme --year 2026 --month 6 --skip-download --skip-interpolation --exclude-model cansips
```

Para rodar apenas os mapas a partir dos NetCDFs de verificacao existentes:

```bash
python -m src.run.operational_verification --base nmme --year 2026 --month 6 --only-maps
```

Para rodar apenas os mapas de verificacao de um modelo/calibracao especificos via pipeline operacional:

```bash
python -m src.run.operational --base nmme --year 2026 --month 2 --model canesm --calibration regr --skip-realtime --run-verification --verification-only-maps
```

Para pular mapas:

```bash
python -m src.run.operational_verification --base nmme --year 2026 --month 6 --skip-maps
```

Para rodar apenas o calculo/escrita das metricas, sem download, interpolacao e mapas:

```bash
python -m src.run.verification --base nmme --year 2026 --month 6
```

## Visualizador Streamlit (ambiente local)

Com os scripts locais e a dependencia `streamlit` instalados, e possivel visualizar as figuras.

Para visualizar mapas de forecast:

```bash
streamlit run streamlit/app.py
```

Para visualizar mapas de verificacao:

```bash
streamlit run streamlit/verification_app.py
```

Para visualizar curvas por ponto:

```bash
streamlit run streamlit/curves_app.py
```

O app procura figuras em `PATH_FIG`, definido em:

```text
src/config/paths.py
```

## Saidas Principais

Produtos NetCDF:

```text
/dados/mmclima/multimodelo/seasonal/posproc/<base>/<versao>/forecast/<calibracao>/<modelo>/<ano>/<data>
```

Produtos NetCDF de verificacao:

```text
/dados/mmclima/multimodelo/seasonal/posproc/<base>/<versao>/verification/<calibracao>/<modelo>
```

Figuras:

```text
/dados/mmclima/multimodelo/seasonal/figures/<base>/<versao>/forecast/<calibracao>/<modelo>/<ano>/<data>
```

Figuras de verificacao:

```text
/dados/mmclima/multimodelo/seasonal/figures/<base>/<versao>/verification/<calibracao>/<modelo>
```

README da versao do multimodelo:

```text
/dados/mmclima/multimodelo/seasonal/posproc/<base>/<versao>/README.md
```

## Variaveis e Calibracoes

Variaveis configuradas:

```text
prec
t2mt
```

Calibracoes configuradas:

```text
regr
cox
nocalib
```

Periodos gerados:

```text
mnth00, mnth01, mnth02, mnth03, mnth04
seas00, seas01, seas02
```

## Logs

Logs de execucao sao gerados em:

```text
/dados/mmclima/multimodelo/seasonal/logs/
```

Essa pasta e ignorada pelo Git.

### Participantes do multimodelo

Em `src/config/models.yaml`, a propriedade `models.<modelo>.include_in_multimodel`
controla a participação na média (padrão: `true`). SPEAR e ECHAM estão definidos
como `false`; isso não impede seus produtos individuais, inclusive com `--model all`
quando fazem parte da seleção da execução.

No tempo-real, o filtro é aplicado aos modelos disponíveis para a variável e o mês.
Na verificação, é aplicado à lista da base após as exclusões da execução.
Um modelo cadastrado pode ser solicitado individualmente na verificação sem ser
adicionado aos integrantes do multimodelo. As médias de previsão, hindcast e as
probabilidades da verificação usam esse filtro, assim como os geradores auxiliares
de anomalias. As curvas de tempo-real consomem os produtos multimodelo resultantes.

Alterar o YAML não recalcula arquivos existentes nem atualiza processos já iniciados.
Produtos antigos precisam ser regenerados para incorporar a nova composição.

### Conversao dos hindcasts ECHAM4.6 (script local)

`scripts/change_echam_data.py` separa as fontes de 1991–2020 em arquivos
anuais, com 20 membros e seis meses, nas grades original e GPCP (2,5°).
A precipitacao e a opcao padrao (`--variable prec`). Para temperatura:

```bash
python scripts/change_echam_data.py --variable t2mt
python scripts/change_echam_data.py --variable t2mt --validate-only
python scripts/change_echam_data.py --variable t2mt --install
```

A fonte de temperatura fica em `echam46/9120/monthly/t2m`. A conversao usa
`echam46/.replacement_9120_t2mt` como staging e gera nomes como
`1991/t2mt_monthly_echam46_hcst_19910101.nc` e
`1991/t2mt_monthly_echam46_hcst_interp_19910101.nc`. A variavel interna continua
`t2m`, com valores preservados em Kelvin e dimensoes `ens`, `time`, `lat`, `lon`.
`time` representa os seis leads (0–5); `valid_month` preserva os meses da fonte.
Como na precipitacao, dezembro usa o ano anterior da fonte (1990–2019) para
os diretorios 1991–2020. A instalacao movimenta somente a variavel selecionada,
preserva os arquivos das demais variaveis e salva eventuais arquivos substituidos
em um backup ao lado do diretorio `echam46`.

## Logs

O logging é independente e fica em `src/config/simple_logging.py`.

Os logs novos ficam em `/dados/mmclima/multimodelo/seasonal/logs/realtime.log`.
Cada arquivo tem rotação a 20 MB e cinco cópias antigas, limitando essa família
a aproximadamente 120 MB. O monitoramento, quando solicitado, é gravado no mesmo arquivo. Uma pequena trava vazia protege a
rotação contra escritas simultâneas de workers.

O primeiro exemplo de um WARNING é mantido; repetições são contadas e
resumidas a cada mil ocorrências e no encerramento normal. Erros e tracebacks
não são suprimidos. Os lançadores gravam uma única vez e preservam a saída
ao vivo. Não há prazo por idade nem retenção diferenciada para falhas.

Relatórios científicos e resultados de validação continuam separados em
`posproc`, fora da rotação. Logs históricos e arquivos já abertos por
execuções anteriores são preservados; essas execuções não são reiniciadas.
