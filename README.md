# Aula 11 — Detecção de Discurso de Ódio com LSTM

Classificação de texto com **LSTM** (Long Short-Term Memory), uma evolução das RNNs
capaz de capturar dependências de longo prazo.

## Tópicos abordados
- Limpeza de texto (remoção de pontuação com expressões regulares)
- Construção de vocabulário com tokens especiais (`<PAD>`, `<UNK>`)
- Arquitetura LSTM bidirecional com dropout
- Treinamento em GPU/CUDA
- Avaliação com acurácia nos conjuntos de treino e teste

## Tecnologias
- PyTorch (`nn.LSTM`, `nn.Embedding`, `nn.Dropout`)
- scikit-learn (`train_test_split`)
- `torch.utils.data.DataLoader` para batching

## Arquivos
- `aula11.ipynb` — notebook da aula

## Como executar
```bash
pip install torch scikit-learn
jupyter notebook aula11.ipynb
```
