# WoodBR-Cross — candidato de análise para GitHub

**Snapshot público de reprodutibilidade.** Esta distribuição contém código, resultados agregados e figuras. A licença do código, os metadados finais de autoria/citação e a autorização para materiais derivados omitidos continuam pendentes; veja `docs/PUBLICATION_GATES.md`.

## Conteúdo

- `configs/`: configuração congelada dos protocolos LOSO e LOGO.
- `scripts/`: agregadores/auditorias analíticas, treinamento e reconciliação de metadados. Os scripts de treinamento não foram executados ao preparar este pacote.
- `results/`: resultados agregados e tabela final; não contém decisões individuais por voucher.
- `figures/`: cinco figuras de resultados em PNG e SVG.
- `manifests/`: hash e descrição das entradas. Manifests individualizados por voucher foram retidos até confirmação de redistribuição.
- `docs/`: reprodução, atribuição e pendências de publicação.

## Dataset fixado

O estudo usa `Casanovafeat/WoodBR-Cross` no commit `6e36ebaa5e7a0f2d69b6831e4df07e9a45d00d4a`. A licença registrada nessa revisão é CC BY-NC 4.0. Este candidato não inclui imagens do dataset. Para recuperar o mesmo snapshot, use Git LFS, faça checkout desse commit e preserve os caminhos em `scripts/training/dataset/`. A versão `metadata_full.csv` tem hash SHA-256 `5081654c70eb8a8171ece0378dd4e7741c797514d330756cf98457cdf993760e`.

O subconjunto congelado parte de 3.406 linhas em `dataset_final`, retém 3.404 hashes distintos, 20 espécies, 14 gêneros e 214 vouchers após remover duas duplicatas exatas. Consulte `manifests/README.md` e `docs/DATA_AND_LICENSE.md` antes de preparar manifests derivados.

## Reprodução analítica

Os agregadores precisam das tabelas de decisão LOSO/LOGO por voucher sob `new_protocol_outputs/`, além de `unknown_genus_rates_95.csv`. Esses arquivos não estão nesta distribuição candidata porque incluem identificadores/decisões derivadas cuja redistribuição aguarda confirmação. Por isso, os scripts estão preparados, mas não podem ser executados apenas com este ZIP. A reconstrução analítica foi testada separadamente no pacote interno e está descrita em `docs/REPRODUCIBILITY.md`.

Depois que as entradas autorizadas forem fornecidas, com Python 3.10.12 e dependências instaladas:

```bash
python scripts/analyze_new_protocol_outputs.py
python scripts/audit_loso_aggregate.py
python scripts/audit_logo_aggregate.py
```

Isso não treina modelos. Treinamento é opcional, exige dataset e GPU, e requer execução por Slurm nos nós H100-02/03.

## Citação e licenças

`CITATION.cff` é um rascunho sem autores confirmados. Nenhuma licença foi atribuída ao código. A licença do dataset não cobre automaticamente o código ou outputs derivados. Consulte `docs/PUBLICATION_GATES.md`; não publique enquanto os itens pendentes não forem aprovados.

