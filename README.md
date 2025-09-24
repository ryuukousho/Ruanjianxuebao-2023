# FS-Net: Frequency Statistical Network

## Quick Start

Run the following shell code in sequence for the different datasets. We provide the trained model in the 'results' folder, or you can run the test shell code directly to achieve the results in the paper.

### YAGO

get history record：

```shell
python get_history_record.py --dataset YAGO
```

direct predict entity without training：

```shell
python frequency_statistic.py --dataset YAGO --raw --ent-prediction --current --his-len 1
```

direct predict predicate without training：

```shell
python frequency_statistic.py --dataset YAGO --raw --rel-prediction --current
```

### WIKI

get history record：

```shell
python get_history_record.py --dataset WIKI
```

direct predict entity without training：

```shell
python frequency_statistic.py --dataset WIKI --raw --ent-prediction --current --his-len 1
```

direct predict predicate without training：

```shell
python frequency_statistic.py --dataset WIKI --raw --rel-prediction --current
```
