# Perceptrons

Problema 4 de Inteligência Artificial (UAlg, 2026/27): um único perceptrão sigmoide que distingue o dígito 3 do 8 em imagens 20×20.

## Requisitos

- Java 21
- Maven

## Estrutura

- `src/main/java/perceptron/`: `Perceptron`, `Trainer`
- `src/main/java/utils/`: `CsvUtils`, `Augmentation`
- `src/main/java/app/`: `Experiments`, `Pruning`, `KaggleSubmission`
- `src/test/java/`: testes JUnit 5

## Como correr

Pela ordem e a partir da raiz do projeto:

```
mvn compile
java -cp target/classes app.Experiments
java -cp target/classes app.Pruning
java -cp target/classes app.KaggleSubmission [modelo] [evalX.csv] [saída] [rótulos opcionais]
mvn test
```

- `Experiments` escreve `results/results.csv`, `results/summary.csv`, `results/weights.csv` e `results/mse.csv`.
- `Pruning` lê `results/weights.csv` e escreve `results/pruning.csv`, `results/pruned_weights.csv` e `results/pruned_mse.csv`.
- `KaggleSubmission` usa por omissão `results/pruned_weights.csv`, `data/evalX.csv` e `submission.csv`.

## Reprodutibilidade

Todos os treinos usam seeds fixas, por isso os resultados são reproduzíveis.
