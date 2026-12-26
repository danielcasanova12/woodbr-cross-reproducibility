# Reprodução do pacote WoodBR-Cross

## Escopo e estado

Este guia descreve a versão congelada do estudo e seus artefatos de revisão. Os 375 treinamentos únicos já foram executados e auditados; **nenhum treinamento foi iniciado durante a preparação deste pacote**. Os resultados de LOSO e LOGO estão condicionados aos modelos congelados e os folds compartilham a partição 1907.

## Dataset e revisão usada

O experimento usa `Casanovafeat/WoodBR-Cross` no commit fixo `6e36ebaa5e7a0f2d69b6831e4df07e9a45d00d4a`. O hash SHA-256 de `metadata_full.csv` registrado na reconciliação é `5081654c70eb8a8171ece0378dd4e7741c797514d330756cf98457cdf993760e`. A atribuição/licença que acompanha essa revisão é CC BY-NC 4.0; isso não licencia o código do estudo.

- Página do dataset: <https://huggingface.co/datasets/Casanovafeat/WoodBR-Cross>
- Snapshot fixo: <https://huggingface.co/datasets/Casanovafeat/WoodBR-Cross/tree/6e36ebaa5e7a0f2d69b6831e4df07e9a45d00d4a>
- `metadata_full.csv` fixado: <https://huggingface.co/datasets/Casanovafeat/WoodBR-Cross/resolve/6e36ebaa5e7a0f2d69b6831e4df07e9a45d00d4a/metadata_full.csv>

Para baixar o snapshot completo, use Git LFS e faça checkout do commit acima antes de executar `git lfs pull`. Preserve os caminhos relativos do dataset ao colocá-lo em `scripts/training/dataset/`.

## Subconjunto e deduplicação

O subconjunto congelado contém 20 espécies: 3.406 linhas de origem em `source_dataset=dataset_final`, 3.404 hashes distintos, 214 vouchers e 14 gêneros. A seleção reteve a primeira `relative_image_path` em ordem lexicográfica para cada SHA-256 e removeu duas cópias exatas. O manifesto congelado tem SHA-256 `91385cb7111ac2b4d50ad2eb75aede25d16e56f94a84cdd9f3e6dec451f169dd`. A reconciliação exige o manifesto privado em `scripts/training/inputs/image_manifest.csv`.

Com o snapshot baixado, a checagem de metadados é:

```bash
python scripts/reconcile_public_dataset.py   --source-metadata scripts/training/dataset/metadata_full.csv   --experiment-manifest scripts/training/inputs/image_manifest.csv   --output results/public_dataset_reconciliation.json
```

A checagem compara caminhos, SHA-256, gênero, espécie e voucher; ela não baixa nem redistribui imagens.

## Splits, calibração e treinamento

As configurações LOSO e LOGO estão em `configs/loso_config.json` e `configs/logo_config.json`. As partições agrupam vouchers/componentes com `StratifiedGroupKFold`, semente 1907. Em cada modelo, o fold `f` é teste, `(f+1) mod 5` é calibração do mesmo modelo e os outros três folds conhecidos fornecem o ajuste/validação. O táxon retido não participa de treino, validação, calibração ou ajuste de score.

Arquitetura: ResNet-50 IMAGENET1K_V2, todas as camadas ajustadas, entrada 448×448, normalização ImageNet, AdamW (`lr=1e-4`, `weight_decay=1e-4`), lote 24, até 50 épocas, early stopping com paciência 8 por macro-F1 de voucher na validação. Aumentações registradas: rotações de 90°, flips horizontal/vertical e variação de brilho/contraste de ±15%. Semente de treino 20261007; calibração para 90/95/99%, por modelo. Os manifestos LOSO/LOGO preservam atribuições de voucher e partição.

O ambiente auditado foi Python 3.10.12, PyTorch 2.5.1+cu124, torchvision 0.20.1+cu124, NumPy 1.26.4, scikit-learn 1.5.2 e CUDA runtime 12.4 em Tesla V100-SXM2-32GB. O ZIP não contém imagens originais nem checkpoints, portanto não permite reexecutar os treinamentos isoladamente.

Se houver dados e recursos autorizados, os scripts são `scripts/training/train_loso.py` e `train_logo.py`. A execução padrão inicia novos treinamentos e não faz parte da reprodução analítica. Em DGX-H100-02/03, submeta qualquer treino exclusivamente pelo Slurm e na partição correspondente; não execute o Python diretamente no nó.

## Reproduzir tabelas e auditorias a partir das decisões congeladas

A partir da raiz, instale as dependências com `python -m pip install -r requirements.txt`. Para recalcular os resultados, obtenha as entradas autorizadas descritas no README. Use uma cópia de trabalho separada, pois os scripts geram arquivos na raiz.

```bash
python scripts/analyze_new_protocol_outputs.py
python scripts/audit_loso_aggregate.py
python scripts/audit_logo_aggregate.py
```

As tabelas publicadas estão em `results/` e as figuras em `figures/`. A validação anterior utilizou o pacote interno. A formatação dos scripts altera seus hashes. Para consultar os arquivos originais, use a revisão `aa9362d` do repositório.
