package app;

import perceptron.Perceptron;
import perceptron.Trainer;
import utils.Augmentation;
import utils.CsvUtils;
import utils.Preprocessing;

import java.io.PrintWriter;
import java.nio.charset.StandardCharsets;
import java.util.*;
import java.util.function.UnaryOperator;

/**
 * Experiências de treino do perceptrão que distingue o dígito 3 do 8.
 * <p>
 * Divide {@code data/dataset.csv} uma única vez em treino (80%) e validação (20%) e treina um
 * perceptrão para cada combinação de seed, número de cópias aumentadas por imagem, modo de
 * aumentação, pré-processamento, taxa de aprendizagem inicial e decaimento (em épocas).
 * Há dois modos de aumentação:
 * <ul>
 *   <li>fixo: as cópias são geradas uma vez e usadas em todas as épocas;</li>
 *   <li>época: o {@link Trainer} gera cópias novas em cada época (só com cópias > 0).</li>
 * </ul>
 * E dois modos de pré-processamento ({@link Preprocessing}):
 * <ul>
 *   <li>nenhum: as imagens só passam por {@code clip01};</li>
 *   <li>tudo: mediana 3×3, centrar e endireitar, normalizar o contraste. É aplicado a todas
 *       as imagens, sempre depois do augmentation.</li>
 * </ul>
 * O decaimento em épocas é convertido em atualizações com o tamanho de uma época,
 * imagens de treino · (cópias + 1), igual nos dois modos.
 * <p>
 * A partir das imagens de validação constroem-se, uma única vez e com seeds fixas, três conjuntos:
 * <ul>
 *   <li>validação limpa: as imagens de validação sem alterações;</li>
 *   <li>validação mista: a validação limpa mais 10 cópias aumentadas de cada imagem. É a única
 *       que decide: serve para a paragem antecipada e para escolher a melhor configuração;</li>
 *   <li>teste interno: outras 10 cópias aumentadas de cada imagem, com outra seed. Só dá
 *       informação e nunca entra em nenhuma escolha.</li>
 * </ul>
 * Cada conjunto existe em duas versões, sem e com pré-processamento; cada treino é medido na
 * versão que corresponde ao seu modo.
 * <p>
 * Ficheiros escritos no diretório atual:
 * <ul>
 *   <li>{@code results.csv}: uma linha por treino, com o MSE na validação mista e a exatidão
 *       na validação limpa e no teste interno;</li>
 *   <li>{@code summary.csv}: média e desvio-padrão de cada configuração sobre as seeds,
 *       ordenado pelo MSE médio na validação mista;</li>
 *   <li>{@code weights.csv}: pesos do perceptrão final, lidos depois por {@link KaggleSubmission};</li>
 *   <li>{@code mse.csv}: MSE de treino e na validação mista por época do melhor treino.</li>
 * </ul>
 * A melhor configuração é escolhida entre todas, com e sem pré-processamento. Se ela não usar o
 * pré-processamento {@link #FINAL_PREPROCESS} (o que a {@link KaggleSubmission} aplica), o programa
 * para com um erro a pedir para atualizar essa constante, por isso a decisão vem dos resultados.
 * Dentro da melhor configuração, escolhe-se a seed com menor MSE na validação mista. O perceptrão
 * final é o dessa seed ou o que tem a média dos pesos de todas as seeds da configuração,
 * o que tiver menor MSE na validação mista.
 * <p>
 * A classificação usa sempre o limiar fixo {@link #THRESHOLD}.
 */
public final class Experiments {

    /**
     * Número máximo de épocas de cada treino.
     */
    private static final int MAX_EPOCHS = 500;
    /**
     * Número de épocas seguidas sem melhoria no MSE de validação até parar o treino.
     */
    private static final int PATIENCE = 20;
    /**
     * Descida mínima do MSE de validação para contar como melhoria.
     */
    private static final double MIN_DELTA = 1e-4;
    /**
     * Limiar de classificação: a saída é 1 quando passa este valor.
     */
    private static final double THRESHOLD = 0.5;
    /**
     * Pré-processamento do perceptrão final. A {@link KaggleSubmission} lê esta constante,
     * por isso o treino e a submissão usam sempre o mesmo pré-processamento.
     */
    static final boolean FINAL_PREPROCESS = true;

    /**
     * Classe utilitária: não é instanciável.
     */
    private Experiments() {
    }

    /**
     * Ponto de entrada: corre todas as experiências e escreve os ficheiros de resultados.
     *
     * @param args Ignorados.
     * @throws Exception se um ficheiro não puder ser lido ou escrito.
     * @pre {@code data/dataset.csv} e {@code data/labels.csv} existem e têm o mesmo número de linhas.
     * @pos {@code results.csv}, {@code summary.csv}, {@code weights.csv} e {@code mse.csv} são (re)escritos.
     */
    public static void main(String[] args) throws Exception {
        double[][] images = CsvUtils.clip01(CsvUtils.readMatrix("data/dataset.csv"));
        double[] targets = CsvUtils.encodeLabels(CsvUtils.readLabels("data/labels.csv"));

        int[] seeds = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10};
        int[] copies = {0, 5, 10, 20};
        double[] initialRates = {0.05, 0.1, 0.5, 1.0, 2.0};
        double[] decays = {10, 100, 1e6};
        boolean[] perEpochModes = {false, true};   // false = cópias fixas, true = cópias novas em cada época
        boolean[] preprocessModes = {false, true}; // false = nenhum, true = tudo

        List<Run> runs = new ArrayList<>();

        // divisão treino/validação feita uma vez: todos os treinos usam a mesma validação
        int[][] split = CsvUtils.trainValidationSplit(images.length, 0.8, new Random(42));
        double[][] trainImages = CsvUtils.selectRows(images, split[0]);
        double[] trainTargets = CsvUtils.selectRows(targets, split[0]);
        double[][] validationImages = CsvUtils.selectRows(images, split[1]);
        double[] validationTargets = CsvUtils.selectRows(targets, split[1]);

        // os três conjuntos de validação, ainda sem pré-processamento
        Augmentation.Dataset validationRaw = new Augmentation.Dataset(validationImages, validationTargets);
        // validação mista: decide a paragem antecipada e a escolha da configuração
        Augmentation.Dataset validationMixRaw = concat(validationRaw,
                augmentedCopies(validationImages, validationTargets, 10, new Random(11)));
        // teste interno: só informação, nunca entra em escolha nenhuma
        Augmentation.Dataset internalTestRaw = augmentedCopies(validationImages, validationTargets, 10, new Random(7));

        // as mesmas imagens, pré-processadas (o augmentation já foi feito antes)
        Augmentation.Dataset validationPre = preprocessed(validationRaw);
        Augmentation.Dataset validationMixPre = preprocessed(validationMixRaw);
        Augmentation.Dataset internalTestPre = preprocessed(internalTestRaw);

        int total = seeds.length * preprocessModes.length * initialRates.length * decays.length
                * (1 + 2 * (copies.length - 1));   // com 0 cópias só há o modo fixo
        int done = 0;

        // abrir results.csv e escrever o cabeçalho
        try (PrintWriter results = new PrintWriter("results.csv", StandardCharsets.UTF_8)) {
            results.println("seed,copias,modo,pre,initialRate,decayEpochs,valMixMSE,cleanAcc,internalAcc,melhorEpoca,epocas");

            for (int seed : seeds) {
                for (boolean pre : preprocessModes) {
                    UnaryOperator<double[]> prep = pre ? Preprocessing::preprocess : UnaryOperator.identity();
                    Augmentation.Dataset validation = pre ? validationPre : validationRaw;
                    Augmentation.Dataset validationMix = pre ? validationMixPre : validationMixRaw;
                    Augmentation.Dataset internalTest = pre ? internalTestPre : internalTestRaw;

                    for (int k : copies) {
                        for (boolean perEpoch : perEpochModes) {
                            if (k == 0 && perEpoch) {
                                continue;
                            }

                            Augmentation.Dataset fixedTrain = null;
                            if (!perEpoch) {
                                Random augRandom = new Random(seed * 1000L + 1);
                                Augmentation.Dataset raw = (k == 0)
                                        ? new Augmentation.Dataset(trainImages, trainTargets)
                                        : Augmentation.augmentDataset(trainImages, trainTargets, k, augRandom);
                                // pré-processamento sempre depois do augmentation
                                fixedTrain = pre ? preprocessed(raw) : raw;
                            }

                            for (double initialRate : initialRates) {
                                for (double decayEpochs : decays) {
                                    Random trainRandom = new Random(seed * 1000L + 2);
                                    int epochSize = trainImages.length * (k + 1);                 // igual nos dois modos
                                    double decaySteps = decayEpochs * epochSize;
                                    Trainer trainer = new Trainer(initialRate, decaySteps, MAX_EPOCHS, PATIENCE, MIN_DELTA);

                                    Trainer.TrainingResult r = perEpoch
                                            ? trainer.train(trainImages, trainTargets, k, prep,
                                            validationMix.x, validationMix.t, trainRandom)
                                            : trainer.train(fixedTrain, validationMix.x, validationMix.t, trainRandom);

                                    double valMixMse = r.validationMse()[r.bestEpoch()];                 // decide
                                    double cleanAcc = accuracy(r.best(), validation.x, validation.t);     // informação
                                    double internalAcc = accuracy(r.best(), internalTest.x, internalTest.t); // informação

                                    results.printf(Locale.ROOT, "%d,%d,%s,%s,%s,%s,%.6f,%.4f,%.4f,%d,%d%n",
                                            seed, k, perEpoch ? "epoca" : "fixo", pre ? "tudo" : "nenhum",
                                            initialRate, decayEpochs, valMixMse, cleanAcc, internalAcc,
                                            r.bestEpoch() + 1, r.trainMse().length);
                                    results.flush();

                                    runs.add(new Run(seed, k, perEpoch, pre, initialRate, decayEpochs,
                                            valMixMse, cleanAcc, internalAcc, r));

                                    done++;
                                    System.out.printf(Locale.ROOT,
                                            "[%d/%d] seed=%d copias=%d modo=%s pre=%s a0=%s decay=%s valMixMSE=%.4f interno=%.2f%%%n",
                                            done, total, seed, k, perEpoch ? "epoca" : "fixo", pre ? "tudo" : "nenhum",
                                            initialRate, decayEpochs, valMixMse, 100 * internalAcc);
                                }
                            }
                        }
                    }
                }
            }
        }

        Map<String, List<Run>> byConfig = new LinkedHashMap<>();
        for (Run run : runs) {
            byConfig.computeIfAbsent(run.config(), k -> new ArrayList<>()).add(run);
        }

        List<List<Run>> configs = new ArrayList<>(byConfig.values());
        configs.sort(Comparator.comparingDouble(Experiments::meanMse));

        try (PrintWriter summary = new PrintWriter("summary.csv", StandardCharsets.UTF_8)) {
            summary.println("copias,modo,pre,initialRate,decayEpochs,valMixMSE_media,valMixMSE_dp,"
                    + "cleanAcc_media,cleanAcc_dp,internalAcc_media,internalAcc_dp");
            for (List<Run> g : configs) {
                double[] mse = new double[g.size()];
                double[] acc = new double[g.size()];
                double[] augAcc = new double[g.size()];
                for (int i = 0; i < g.size(); i++) {
                    mse[i] = g.get(i).valMixMse();
                    acc[i] = g.get(i).cleanAcc();
                    augAcc[i] = g.get(i).internalAcc();
                }
                summary.printf(Locale.ROOT, "%s,%.6f,%.6f,%.4f,%.4f,%.4f,%.4f%n",
                        g.get(0).config(), mean(mse), std(mse), mean(acc), std(acc), mean(augAcc), std(augAcc));
            }
        }

        // melhor configuração = a primeira da lista (menor MSE médio na validação mista), com ou sem pré-processamento
        List<Run> bestConfig = configs.get(0);
        if (bestConfig.get(0).preprocess() != FINAL_PREPROCESS) {
            throw new IllegalStateException("A melhor configuração tem pre=" + bestConfig.get(0).preprocess()
                    + " mas FINAL_PREPROCESS=" + FINAL_PREPROCESS
                    + ". Atualiza a constante FINAL_PREPROCESS e volta a correr.");
        }

        // dentro dela, a seed com menor MSE na validação mista
        Run best = bestConfig.get(0);
        for (Run run : bestConfig) {
            if (run.valMixMse() < best.valMixMse()) {
                best = run;
            }
        }

        Augmentation.Dataset validation = FINAL_PREPROCESS ? validationPre : validationRaw;
        Augmentation.Dataset validationMix = FINAL_PREPROCESS ? validationMixPre : validationMixRaw;
        Augmentation.Dataset internalTest = FINAL_PREPROCESS ? internalTestPre : internalTestRaw;

        Perceptron bestSingle = best.result().best();
        Perceptron averaged = averageWeights(bestConfig);

        double singleMse = Trainer.mse(bestSingle, validationMix.x, validationMix.t);
        double averagedMse = Trainer.mse(averaged, validationMix.x, validationMix.t);

        Perceptron finalPerceptron = (averagedMse < singleMse) ? averaged : bestSingle;

        Trainer.TrainingResult r = best.result();
        CsvUtils.writeWeights("weights.csv", finalPerceptron.getWeights());

        // escrever mse.csv a partir do melhor treino
        try (PrintWriter mse = new PrintWriter("mse.csv", StandardCharsets.UTF_8)) {
            mse.println("epoca,mseTreino,mseValidacaoMista");
            for (int e = 0; e < r.trainMse().length; e++) {
                mse.printf(Locale.ROOT, "%d,%.6f,%.6f%n",
                        e + 1, r.trainMse()[e], r.validationMse()[e]);
            }
        }
        System.out.printf(Locale.ROOT,
                "melhor configuracao: copias=%d modo=%s pre=%s initialRate=%s decayEpochs=%s, valMSE medio=%.4f%n",
                best.copies(), best.perEpoch() ? "epoca" : "fixo", best.preprocess() ? "tudo" : "nenhum",
                best.initialRate(), best.decayEpochs(), meanMse(bestConfig));
        System.out.printf(Locale.ROOT, "melhor seed dessa configuracao: %d, valMSE=%.4f, melhor epoca %d%n",
                best.seed(), best.valMixMse(), r.bestEpoch() + 1);
        System.out.printf(Locale.ROOT, "individual: valMixMSE=%.6f clean=%.4f interno=%.4f%n",
                singleMse,
                accuracy(bestSingle, validation.x, validation.t),
                accuracy(bestSingle, internalTest.x, internalTest.t));
        System.out.printf(Locale.ROOT, "media:      valMixMSE=%.6f clean=%.4f interno=%.4f%n",
                averagedMse,
                accuracy(averaged, validation.x, validation.t),
                accuracy(averaged, internalTest.x, internalTest.t));
        System.out.printf(Locale.ROOT, "final (%s): clean=%.4f interno=%.4f%n",
                finalPerceptron == averaged ? "media" : "individual",
                accuracy(finalPerceptron, validation.x, validation.t),
                accuracy(finalPerceptron, internalTest.x, internalTest.t));
    }

    /**
     * Devolve uma cópia de um conjunto com todas as imagens pré-processadas.
     *
     * @param d Conjunto original. Não pode ser nulo.
     * @return Um conjunto novo com {@link Preprocessing#preprocessAll} aplicado às imagens e os mesmos alvos.
     * @pos d não é modificado.
     */
    private static Augmentation.Dataset preprocessed(Augmentation.Dataset d) {
        return new Augmentation.Dataset(Preprocessing.preprocessAll(d.x), d.t);
    }

    /**
     * Calcula a exatidão de um perceptrão com o limiar {@link #THRESHOLD}.
     *
     * @param p       Perceptrão a avaliar. Não pode ser nulo.
     * @param images  Imagens, uma por linha. Não pode ser nulo.
     * @param targets Rótulos (0 ou 1), um por imagem. Não pode ser nulo.
     * @return A fração de imagens bem classificadas, em [0, 1].
     * @pre p != null &amp;&amp; images != null &amp;&amp; targets != null
     * @pre images.length == targets.length &amp;&amp; images.length > 0
     * @pos O perceptrão, as imagens e os rótulos não são modificados.
     */
    private static double accuracy(Perceptron p, double[][] images, double[] targets) {
        int correct = 0;
        for (int i = 0; i < images.length; i++) {
            if (p.classify(images[i], THRESHOLD) == (int) targets[i]) {
                correct++;
            }
        }
        return (double) correct / images.length;
    }

    /**
     * Calcula a média do MSE de validação de um grupo de treinos.
     *
     * @param g Treinos de uma mesma configuração. Não pode ser nulo nem vazio.
     * @return A média de {@code valMixMse()} dos treinos.
     * @pre g != null &amp;&amp; !g.isEmpty()
     * @pos A lista não é modificada.
     */
    private static double meanMse(List<Run> g) {
        double sum = 0;
        for (Run run : g) {
            sum += run.valMixMse();
        }
        return sum / g.size();
    }

    /**
     * Calcula a média aritmética de um vetor.
     *
     * @param v Valores. Não pode ser nulo nem vazio.
     * @return A média dos valores.
     * @pre v != null &amp;&amp; v.length > 0
     * @pos O vetor não é modificado.
     */
    private static double mean(double[] v) {
        double sum = 0;
        for (double a : v) {
            sum += a;
        }
        return sum / v.length;
    }

    /**
     * Calcula o desvio-padrão amostral de um vetor (divide por n - 1).
     *
     * @param v Valores. Não pode ser nulo.
     * @return O desvio-padrão amostral, ou 0 se v tiver menos de 2 valores.
     * @pre v != null
     * @pos std(v) >= 0
     * @pos O vetor não é modificado.
     */
    private static double std(double[] v) {
        if (v.length < 2) {
            return 0;
        }
        double m = mean(v);
        double sum = 0;
        for (double a : v) {
            sum += (a - m) * (a - m);
        }
        return Math.sqrt(sum / (v.length - 1));
    }

    /**
     * Cria um perceptrão cujos pesos são a média dos pesos dos melhores perceptrões de um grupo de treinos.
     *
     * @param group Treinos de uma mesma configuração. Não pode ser nulo nem vazio.
     * @return Um perceptrão novo com a média, peso a peso, de {@code run.result().best()} de cada treino.
     * @pre group != null &amp;&amp; !group.isEmpty()
     * @pre Todos os perceptrões têm o mesmo número de pesos.
     * @pos A lista e os perceptrões não são modificados.
     */
    private static Perceptron averageWeights(List<Run> group) {
        double[] sum = new double[group.get(0).result().best().weightCount()];
        for (Run run : group) {
            double[] w = run.result().best().getWeights();
            for (int j = 0; j < w.length; j++) {
                sum[j] += w[j];
            }
        }
        for (int j = 0; j < sum.length; j++) {
            sum[j] /= group.size();
        }
        return new Perceptron(sum);
    }

    /**
     * Gera cópias aumentadas de um conjunto de imagens, sem incluir as originais.
     *
     * @param images  Imagens a aumentar, uma por linha. Não pode ser nulo.
     * @param targets Saídas desejadas, uma por imagem. Não pode ser nulo.
     * @param copies  Número de cópias aumentadas de cada imagem. Não pode ser negativo.
     * @param random  Gerador de números aleatórios usado na aumentação. Não pode ser nulo.
     * @return Um conjunto com images.length · copies exemplos: a cópia c da imagem i fica na
     * posição c · images.length + i, com o alvo de i.
     * @throws IllegalArgumentException se images e targets tiverem tamanhos diferentes.
     * @pre images != null &amp;&amp; targets != null &amp;&amp; random != null &amp;&amp; copies >= 0
     * @pos As imagens e os alvos originais não são modificados.
     */
    private static Augmentation.Dataset augmentedCopies(double[][] images, double[] targets,
                                                        int copies, Random random) {
        if (images.length != targets.length) {
            throw new IllegalArgumentException("images e targets têm tamanhos diferentes");
        }
        double[][] x = new double[images.length * copies][];
        double[] t = new double[images.length * copies];
        for (int copy = 0; copy < copies; copy++) {
            for (int i = 0; i < images.length; i++) {
                x[copy * images.length + i] = Augmentation.randomAugment(images[i], random);
                t[copy * images.length + i] = targets[i];
            }
        }
        return new Augmentation.Dataset(x, t);
    }

    /**
     * Junta dois conjuntos num só, com os exemplos de a seguidos dos de b.
     *
     * @param a Primeiro conjunto. Não pode ser nulo.
     * @param b Segundo conjunto. Não pode ser nulo.
     * @return Um conjunto novo com a.x.length + b.x.length exemplos.
     * @throws IllegalArgumentException se, em a ou em b, x e t tiverem tamanhos diferentes.
     * @pre a != null &amp;&amp; b != null
     * @pre Em cada conjunto, x e t têm o mesmo tamanho.
     * @pos a e b não são modificados (as imagens são partilhadas, não copiadas).
     */
    private static Augmentation.Dataset concat(Augmentation.Dataset a, Augmentation.Dataset b) {
        if (a.x.length != a.t.length || b.x.length != b.t.length) {
            throw new IllegalArgumentException("x e t têm tamanhos diferentes");
        }
        double[][] x = new double[a.x.length + b.x.length][];
        double[] t = new double[a.t.length + b.t.length];
        System.arraycopy(a.x, 0, x, 0, a.x.length);
        System.arraycopy(b.x, 0, x, a.x.length, b.x.length);
        System.arraycopy(a.t, 0, t, 0, a.t.length);
        System.arraycopy(b.t, 0, t, a.t.length, b.t.length);
        return new Augmentation.Dataset(x, t);
    }

    /**
     * Resultado de um treino.
     *
     * @param seed        Seed usada na aumentação e no treino.
     * @param copies      Número de cópias aumentadas por imagem de treino (0 = sem aumentação).
     * @param perEpoch    true se as cópias são geradas de novo em cada época; false se são fixas.
     * @param preprocess  true se as imagens foram pré-processadas com {@link Preprocessing#preprocess}.
     * @param initialRate Taxa de aprendizagem inicial.
     * @param decayEpochs Número de épocas ao fim do qual a taxa fica a metade.
     * @param valMixMse   MSE na validação mista na melhor época.
     * @param cleanAcc    Exatidão do melhor perceptrão na validação limpa, em [0, 1].
     * @param internalAcc Exatidão do melhor perceptrão no teste interno, em [0, 1].
     * @param result      Resultado completo devolvido pelo {@link Trainer}.
     */
    private record Run(int seed, int copies, boolean perEpoch, boolean preprocess,
                       double initialRate, double decayEpochs,
                       double valMixMse, double cleanAcc, double internalAcc,
                       Trainer.TrainingResult result) {
        /**
         * Identifica a configuração deste treino, sem a seed.
         *
         * @return {@code "copies,modo,pre,initialRate,decayEpochs"}, usado para agrupar treinos
         * e como prefixo das linhas de {@code summary.csv}.
         */
        String config() {
            return copies + "," + (perEpoch ? "epoca" : "fixo") + "," + (preprocess ? "tudo" : "nenhum")
                    + "," + initialRate + "," + decayEpochs;
        }
    }
}
