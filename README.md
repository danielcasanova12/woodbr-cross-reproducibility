# WoodBR-Cross — pacote de análise reprodutível

**Snapshot público de reprodutibilidade.** O conteúdo original incluído neste repositório está sob CC0 1.0 Universal. A licença do dataset de origem e as pendências relativas a materiais de terceiros permanecem separadas; veja `docs/DATA_AND_LICENSE.md` e `docs/PUBLICATION_GATES.md`.

## Conteúdo

- `configs/`: configuração congelada dos protocolos LOSO e LOGO.
- `scripts/`: agregadores/auditorias analíticas, treinamento e reconciliação de metadados. Os scripts de treinamento não foram executados ao preparar este pacote.
- `results/`: resultados agregados e tabela final; não contém decisões individuais por voucher.
- `figures/`: cinco figuras de resultados em PNG e SVG.
- `manifests/`: hash e descrição das entradas. Manifests individualizados por voucher foram retidos até confirmação de redistribuição.
- `docs/`: reprodução, atribuição e pendências de publicação.

## Disponibilidade de dados e código

O [repositório público](https://github.com/danielcasanova12/woodbr-cross-reproducibility) disponibiliza os scripts, as configurações, as tabelas agregadas e as figuras. Os materiais originais do repositório estão sob CC0 1.0. As imagens estão disponíveis no [WoodBR-Cross](https://huggingface.co/datasets/Casanovafeat/WoodBR-Cross/tree/6e36ebaa5e7a0f2d69b6831e4df07e9a45d00d4a) sob CC BY-NC 4.0. A reprodução completa exige acesso autorizado aos manifestos individuais e às decisões por voucher. Os pesos treinados e os caches também ficam fora da distribuição pública.

## Dataset fixado

O estudo usa `Casanovafeat/WoodBR-Cross` no commit `6e36ebaa5e7a0f2d69b6831e4df07e9a45d00d4a`. A licença registrada nessa revisão é CC BY-NC 4.0. Esta distribuição não inclui imagens do dataset. Para recuperar o mesmo snapshot, use Git LFS, faça checkout desse commit e preserve os caminhos em `scripts/training/dataset/`. A versão `metadata_full.csv` tem hash SHA-256 `5081654c70eb8a8171ece0378dd4e7741c797514d330756cf98457cdf993760e`.

O subconjunto congelado parte de 3.406 linhas em `dataset_final`, retém 3.404 hashes distintos, 20 espécies, 14 gêneros e 214 vouchers após remover duas duplicatas exatas. Consulte `manifests/README.md` e `docs/DATA_AND_LICENSE.md` antes de preparar manifests derivados.

## Reprodução analítica

Os agregadores precisam das tabelas de decisão LOSO/LOGO por voucher sob `new_protocol_outputs/`, além de `unknown_genus_rates_95.csv`. Esses arquivos não estão nesta distribuição porque incluem identificadores/decisões derivadas cuja redistribuição aguarda confirmação. Por isso, os scripts estão preparados, mas não podem ser executados apenas com os arquivos públicos. A reconstrução analítica foi testada separadamente no pacote interno e está descrita em `docs/REPRODUCIBILITY.md`.

Depois que as entradas autorizadas forem fornecidas, com Python 3.10.12 e dependências instaladas:

```bash
python scripts/analyze_new_protocol_outputs.py
python scripts/audit_loso_aggregate.py
python scripts/audit_logo_aggregate.py
```

Isso não treina modelos. Treinamento é opcional, exige dataset e GPU, e requer execução por Slurm nos nós H100-02/03.

## Citação e licenças

Todo o conteúdo original incluído neste repositório — código, documentação, figuras, resultados agregados, configurações e manifests — está dedicado ao domínio público sob CC0 1.0 Universal (consulte `LICENSE` e https://creativecommons.org/publicdomain/zero/1.0/). A dedicação cobre os direitos que o responsável pode licenciar; não altera a licença do dataset de origem nem os direitos de materiais de terceiros. O snapshot do dataset indicado acima permanece sob CC BY-NC 4.0. `CITATION.cff` continua como rascunho até a confirmação da autoria e dos metadados bibliográficos.
