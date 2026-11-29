package app;

import perceptron.Trainer;
import utils.Augmentation;
import utils.CsvUtils;

import java.io.PrintWriter;
import java.nio.charset.StandardCharsets;
import java.util.*;

import static app.Experiments.*;

/**
 * Retira píxeis ao perceptrão, para o desempate do Kaggle (ganha quem tiver menos pesos).
 * <p>
 * Usa os mesmos dados, a mesma divisão e os mesmos conjuntos de avaliação do {@link Experiments}
 * ({@link Experiments#loadData()}), e a sua configuração final. Passos:
 * <ol>
 *   <li>ordena os píxeis do menos para o mais importante; a importância de cada píxel é
 *       |peso| no perceptrão final ({@code results/weights.csv}) vezes o desvio-padrão do píxel nas
 *       imagens de treino e em 10 cópias aumentadas de cada uma (a validação não entra na ordem);</li>
 *   <li>para cada número de píxeis em {@link #PIXELS_TO_REMOVE}, retira os menos importantes e treina
 *       de novo um perceptrão para cada seed, só com os píxeis que ficam. O augmentation é feito na
 *       imagem 20x20 completa e só depois se tiram os píxeis;</li>
 *   <li>escolhe o maior corte cujo MSE médio na validação mista não passa o MSE médio sem cortes mais
 *       um desvio-padrão entre seeds; dentro dele, a seed com menor MSE na validação mista.</li>
 * </ol>
 * Ficheiros escritos no diretório atual:
 * <ul>
 *   <li>{@code results/pruning.csv}: uma linha por corte e seed, com o número de pesos, o MSE na
 *       validação mista e a exatidão na validação mista, na validação limpa e no teste interno, e a melhor época;</li>
 *   <li>{@code results/pruned_weights.csv}: o perceptrão escolhido, com w0 na linha {@code bias}
 *       e depois {@code píxel,peso} de cada píxel que fica;</li>
 *   <li>{@code results/pruned_mse.csv}: MSE de treino e na validação mista ({@code mseValidacaoMista})
 *       por época do perceptrão escolhido, no formato de {@code results/mse.csv}.</li>
 * </ul>
 * No fim, mostra no ecrã a exatidão do escolhido e a grelha 20x20 dos píxeis retirados e mantidos.
 */
public final class Pruning {

    /**
     * Número de cópias aumentadas de cada imagem de treino por época (configuração final do Experiments).
     */
    private static final int COPIES = 10;
    /**
     * Taxa de aprendizagem inicial (configuração final do Experiments).
     */
    private static final double INITIAL_RATE = 0.1;
    /**
     * Número de épocas ao fim do qual a taxa de aprendizagem fica a metade (configuração final do Experiments).
     */
    private static final double DECAY_EPOCHS = 10;
    /**
     * Seeds dos treinos de cada corte; as mesmas do Experiments.
     */
    private static final int[] SEEDS = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10};
    /**
     * Números de píxeis retirados que se experimentam; o primeiro tem de ser 0, a referência sem cortes.
     */
    private static final int[] PIXELS_TO_REMOVE = {0, 100, 150, 200, 250, 300, 350};

    /**
     * Classe utilitária: não é instanciável.
     */
    private Pruning() {
    }

    /**
     * Ponto de entrada: experimenta cada corte, escolhe um e grava o perceptrão reduzido.
     *
     * @param args Ignorados.
     * @throws Exception se um ficheiro não puder ser lido ou escrito.
     * @pre {@code data/dataset.csv} e {@code data/labels.csv} existem e têm o mesmo número de linhas.
     * @pre {@code results/weights.csv} existe (escrito pelo {@link Experiments}) e tem um peso por píxel mais w0.
     * @pos {@code results/pruning.csv}, {@code results/pruned_weights.csv} e {@code results/pruned_mse.csv} são (re)escritos.
     */
    public static void main(String[] args) throws Exception {
        // 1. os mesmos dados, a mesma divisão e os mesmos conjuntos de avaliação do Experiments
        Experiments.Data data = loadData();
        double[][] trainImages = data.train().x;
        double[] trainTargets = data.train().t;
        double[][] validationImages = data.validation().x;
        double[] validationTargets = data.validation().t;
        Augmentation.Dataset validationMix = data.validationMix();
        Augmentation.Dataset internalTest = data.internalTest();

        // 2. ordem dos píxeis, do menos para o mais importante, pelo perceptrão final
        //    (só dados de treino: a validação não entra na ordem)
        double[] weights = CsvUtils.readWeights("results/weights.csv");
        Augmentation.Dataset augmentedTrain = Experiments.concat(
                new Augmentation.Dataset(trainImages, trainTargets),
                Experiments.augmentedCopies(trainImages, trainTargets, 10, new Random(13)));
        double[] importance = importance(weights, augmentedTrain.x);
        Integer[] order = new Integer[importance.length];
        for (int j = 0; j < order.length; j++) {
            order[j] = j;
        }
        Arrays.sort(order, Comparator.comparingDouble(j -> importance[j]));

        // 3. treinar de novo, só com os píxeis que ficam, para cada corte e cada seed
        List<List<Trainer.TrainingResult>> resultsByCut = new ArrayList<>();
        List<int[]> keptByCut = new ArrayList<>();
        double[] meanMse = new double[PIXELS_TO_REMOVE.length];
        double[] stdMse = new double[PIXELS_TO_REMOVE.length];

        try (PrintWriter out = new PrintWriter("results/pruning.csv", StandardCharsets.UTF_8)) {
            out.println("retirados,pesos,seed,valMixMSE,valMixAcc,cleanAcc,internalAcc,melhorEpoca");

            for (int c = 0; c < PIXELS_TO_REMOVE.length; c++) {
                int[] kept = keptPixels(order, PIXELS_TO_REMOVE[c]);
                double[][] mixX = selectColumns(validationMix.x, kept);
                double[][] cleanX = selectColumns(validationImages, kept);
                double[][] testX = selectColumns(internalTest.x, kept);

                List<Trainer.TrainingResult> results = new ArrayList<>();
                double[] mse = new double[SEEDS.length];
                for (int s = 0; s < SEEDS.length; s++) {
                    Random trainRandom = new Random(SEEDS[s] * 1000L + 2);  // a mesma do Experiments
                    double decaySteps = DECAY_EPOCHS * trainImages.length * (COPIES + 1);
                    Trainer trainer = new Trainer(INITIAL_RATE, decaySteps, MAX_EPOCHS, PATIENCE, MIN_DELTA);

                    // o augmentation é feito na imagem 20x20; só depois se tiram os píxeis
                    Trainer.TrainingResult r = trainer.train(trainImages, trainTargets, COPIES,
                            image -> selectColumns(image, kept),
                            mixX, validationMix.t, trainRandom);

                    mse[s] = r.validationMse()[r.bestEpoch()];
                    results.add(r);
                    out.printf(Locale.ROOT, "%d,%d,%d,%.6f,%.4f,%.4f,%.4f,%d%n",
                            PIXELS_TO_REMOVE[c], kept.length + 1, SEEDS[s], mse[s],
                            accuracy(r.best(), mixX, validationMix.t),
                            accuracy(r.best(), cleanX, validationTargets),
                            accuracy(r.best(), testX, internalTest.t),
                            r.bestEpoch() + 1);
                    out.flush();
                }
                meanMse[c] = mean(mse);
                stdMse[c] = std(mse);
                resultsByCut.add(results);
                keptByCut.add(kept);
                System.out.printf("retirados %3d (%3d pesos): MSE mista %.6f ± %.6f%n",
                        PIXELS_TO_REMOVE[c], kept.length + 1, meanMse[c], stdMse[c]);
            }
        }

        // 4. escolha: o maior corte cujo MSE médio não piora mais do que um desvio-padrão
        //    entre seeds em relação ao perceptrão sem cortes (a primeira linha, 0 retirados)
        int chosen = 0;
        for (int c = 1; c < PIXELS_TO_REMOVE.length; c++) {
            if (meanMse[c] <= meanMse[0] + stdMse[0]) {
                chosen = c;
            }
        }

        // dentro do corte escolhido, a seed com menor MSE (como no Experiments)
        Trainer.TrainingResult best = resultsByCut.get(chosen).get(0);
        for (Trainer.TrainingResult r : resultsByCut.get(chosen)) {
            if (r.validationMse()[r.bestEpoch()] < best.validationMse()[best.bestEpoch()]) {
                best = r;
            }
        }
        int[] kept = keptByCut.get(chosen);
        double[] reducedWeights = best.best().getWeights();

        // 5. gravar: cabeçalho, w0 na linha "bias" e depois "píxel,peso" de cada píxel que fica
        try (PrintWriter out = new PrintWriter("results/pruned_weights.csv", StandardCharsets.UTF_8)) {
            out.println("pixel,peso");
            out.println("bias," + reducedWeights[0]);
            for (int j = 0; j < kept.length; j++) {
                out.println(kept[j] + "," + reducedWeights[j + 1]);
            }
        }

        // 6. gravar a curva do MSE por época do escolhido, no formato de results/mse.csv
        try (PrintWriter out = new PrintWriter("results/pruned_mse.csv", StandardCharsets.UTF_8)) {
            out.println("epoca,mseTreino,mseValidacaoMista");
            for (int e = 0; e < best.trainMse().length; e++) {
                out.printf(Locale.ROOT, "%d,%.6f,%.6f%n", e + 1, best.trainMse()[e], best.validationMse()[e]);
            }
        }

        System.out.println();
        System.out.printf("Escolhido: retirar %d píxeis, ficam %d pesos%n",
                PIXELS_TO_REMOVE[chosen], reducedWeights.length);
        System.out.printf("Validação limpa %.2f%%, validação mista %.2f%%, teste interno %.2f%%%n",
                100 * accuracy(best.best(), selectColumns(validationImages, kept), validationTargets),
                100 * accuracy(best.best(), selectColumns(validationMix.x, kept), validationMix.t),
                100 * accuracy(best.best(), selectColumns(internalTest.x, kept), internalTest.t));
        System.out.println();
        boolean[] keep = new boolean[importance.length];
        for (int j : kept) {
            keep[j] = true;
        }
        for (int row = 0; row < Augmentation.SIDE; row++) {
            StringBuilder line = new StringBuilder();
            for (int col = 0; col < Augmentation.SIDE; col++) {
                line.append(keep[row * Augmentation.SIDE + col] ? "# " : ". ");
            }
            System.out.println(line);
        }
    }

    /**
     * Calcula a importância de cada píxel j: |w_j| vezes o desvio-padrão de x_j nas imagens dadas.
     * Um píxel só muda a saída se tiver peso grande e variar de imagem para imagem.
     *
     * @param weights Pesos do perceptrão, com w0 na posição 0. Não pode ser nulo.
     * @param images  Imagens onde se mede o desvio-padrão. Não pode ser nulo nem vazio.
     * @return A importância de cada píxel, com weights.length - 1 valores, todos >= 0.
     * @pre weights != null &amp;&amp; images != null &amp;&amp; images.length > 0
     * @pre Todas as imagens têm weights.length - 1 píxeis.
     * @pos Os pesos e as imagens não são modificados.
     */
    private static double[] importance(double[] weights, double[][] images) {
        int pixels = weights.length - 1;
        double[] result = new double[pixels];
        for (int j = 0; j < pixels; j++) {
            double sum = 0;
            double sumSquares = 0;
            for (double[] image : images) {
                sum += image[j];
                sumSquares += image[j] * image[j];
            }
            double mean = sum / images.length;
            double variance = Math.max(0, sumSquares / images.length - mean * mean);
            result[j] = Math.abs(weights[j + 1]) * Math.sqrt(variance);
        }
        return result;
    }

    /**
     * Calcula os índices dos píxeis que ficam: todos menos os {@code removed} primeiros de {@code order}.
     *
     * @param order   Índices dos píxeis, do menos para o mais importante. Não pode ser nulo.
     * @param removed Número de píxeis a retirar.
     * @return Os índices dos píxeis que ficam, por ordem crescente, com order.length - removed valores.
     * @pre order != null &amp;&amp; 0 &lt;= removed &lt;= order.length
     * @pos order não é modificado.
     */
    private static int[] keptPixels(Integer[] order, int removed) {
        int[] kept = new int[order.length - removed];
        for (int r = removed; r < order.length; r++) {
            kept[r - removed] = order[r];
        }
        Arrays.sort(kept);
        return kept;
    }

    /**
     * Fica só com as colunas (píxeis) dadas de cada imagem.
     *
     * @param images  Imagens, uma por linha. Não pode ser nulo.
     * @param columns Índices das colunas a manter, pela ordem em que ficam. Não pode ser nulo.
     * @return Um array novo com images.length imagens de columns.length píxeis.
     * @pre images != null &amp;&amp; columns != null
     * @pre Todos os índices de columns são válidos em cada imagem.
     * @pos As imagens não são modificadas.
     */
    private static double[][] selectColumns(double[][] images, int[] columns) {
        double[][] result = new double[images.length][];
        for (int i = 0; i < images.length; i++) {
            result[i] = selectColumns(images[i], columns);
        }
        return result;
    }

    /**
     * Fica só com os píxeis dados de uma imagem.
     *
     * @param image   Imagem. Não pode ser nulo.
     * @param columns Índices dos píxeis a manter, pela ordem em que ficam. Não pode ser nulo.
     * @return Um array novo com columns.length píxeis.
     * @pre image != null &amp;&amp; columns != null
     * @pre Todos os índices de columns são válidos em image.
     * @pos A imagem não é modificada.
     */
    private static double[] selectColumns(double[] image, int[] columns) {
        return CsvUtils.selectRows(image, columns);
    }
}
