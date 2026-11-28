package app;

import perceptron.Perceptron;
import perceptron.Trainer;
import utils.Augmentation;
import utils.CsvUtils;

import java.io.PrintWriter;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.*;

/**
 * Experiências de treino do perceptrão que distingue o dígito 3 do 8.
 * <p>
 * Divide {@code data/dataset.csv} uma única vez em treino (80%) e validação (20%) e treina um
 * perceptrão para cada combinação de seed, número de cópias aumentadas por imagem, modo de
 * aumentação, taxa de aprendizagem inicial e decaimento (em épocas). Há dois modos de aumentação:
 * <ul>
 *   <li>fixo: as cópias são geradas uma vez e usadas em todas as épocas;</li>
 *   <li>época: o {@link Trainer} gera cópias novas em cada época (só com cópias > 0).</li>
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
 * <p>
 * Ficheiros escritos no diretório atual:
 * <ul>
 *   <li>{@code results.csv}: uma linha por treino, com o MSE na validação mista e a exatidão
 *       na validação limpa e no teste interno;</li>
 *   <li>{@code summary.csv}: média e desvio-padrão de cada configuração sobre as seeds
 *       (MSE na validação mista, exatidão limpa e exatidão no teste interno), ordenado pelo
 *       MSE médio na validação mista;</li>
 *   <li>{@code weights.csv}: pesos do perceptrão final, lidos depois por {@link KaggleSubmission};</li>
 *   <li>{@code threshold.txt}: limiar de classificação escolhido para o perceptrão final;</li>
 *   <li>{@code mse.csv}: MSE de treino e na validação mista ({@code mseValidacaoMista}) por época
 *       do melhor treino. No modo época, o MSE de treino é medido nas imagens originais.</li>
 * </ul>
 * A melhor configuração é a de menor MSE médio na validação mista; dentro dela, escolhe-se a
 * seed com menor MSE na validação mista. O perceptrão final é o dessa seed ou o que tem a média
 * dos pesos de todas as seeds da configuração, o que tiver menor MSE na validação mista.
 * <p>
 * O limiar começa em 0.5 e percorre 0.30, 0.32, ..., 0.70; só muda se a exatidão na validação
 * mista subir mais de 0.002 em relação ao melhor limiar até aí.
 * <p>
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
     * @pos {@code results.csv}, {@code summary.csv}, {@code weights.csv}, {@code threshold.txt}
     * e {@code mse.csv} são (re)escritos.
     */
    public static void main(String[] args) throws Exception {
        double[][] images = CsvUtils.clip01(CsvUtils.readMatrix("data/dataset.csv"));
        double[] targets = CsvUtils.encodeLabels(CsvUtils.readLabels("data/labels.csv"));

        int[] seeds = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10};
        int[] copies = {0, 5, 10, 20};
        double[] initialRates = {0.05, 0.1, 0.5, 1.0, 2.0};
        double[] decays = {10, 100, 1e6};
        boolean[] perEpochModes = {false, true};   // false = cópias fixas, true = cópias novas em cada época

        List<Run> runs = new ArrayList<>();

        // divisão treino/validação feita uma vez: todos os treinos usam a mesma validação
        int[][] split = CsvUtils.trainValidationSplit(images.length, 0.8, new Random(42));
        double[][] trainImages = CsvUtils.selectRows(images, split[0]);
        double[] trainTargets = CsvUtils.selectRows(targets, split[0]);
        double[][] validationImages = CsvUtils.selectRows(images, split[1]);
        double[] validationTargets = CsvUtils.selectRows(targets, split[1]);

        Augmentation.Dataset validation = new Augmentation.Dataset(validationImages, validationTargets);

        // validação mista: decide a paragem antecipada e a escolha da configuração
        Augmentation.Dataset validationMix = concat(validation,
                augmentedCopies(validationImages, validationTargets, 10, new Random(11)));

        // teste interno: só informação, nunca entra em escolha nenhuma
        Augmentation.Dataset internalTest = augmentedCopies(validationImages, validationTargets, 10, new Random(7));

        // abrir results.csv e escrever o cabeçalho
        try (PrintWriter results = new PrintWriter("results.csv", StandardCharsets.UTF_8)) {
            results.println("seed,copias,modo,initialRate,decayEpochs,valMixMSE,cleanAcc,internalAcc,melhorEpoca,epocas");

            for (int seed : seeds) {
                for (int k : copies) {
                    for (boolean perEpoch : perEpochModes) {
                        if (k == 0 && perEpoch) {
                            continue;
                        }

                        Augmentation.Dataset fixedTrain = null;
                        if (!perEpoch) {
                            Random augRandom = new Random(seed * 1000L + 1);
                            fixedTrain = (k == 0)
                                    ? new Augmentation.Dataset(trainImages, trainTargets)
                                    : Augmentation.augmentDataset(trainImages, trainTargets, k, augRandom);
                        }

                        for (double initialRate : initialRates) {
                            for (double decayEpochs : decays) {
                                Random trainRandom = new Random(seed * 1000L + 2);
                                int epochSize = trainImages.length * (k + 1);                 // igual nos dois modos
                                double decaySteps = decayEpochs * epochSize;
                                Trainer trainer = new Trainer(initialRate, decaySteps, MAX_EPOCHS, PATIENCE, MIN_DELTA);

                                Trainer.TrainingResult r = perEpoch
                                        ? trainer.train(trainImages, trainTargets, k, validationMix.x, validationMix.t, trainRandom)
                                        : trainer.train(fixedTrain, validationMix.x, validationMix.t, trainRandom);

                                double valMixMse = r.validationMse()[r.bestEpoch()];              // decide
                                double cleanAcc = accuracy(r.best(), validation.x, validation.t); // informação
                                double internalAcc = accuracy(r.best(), internalTest.x, internalTest.t); // informação

                                results.printf(Locale.ROOT, "%d,%d,%s,%s,%s,%.6f,%.4f,%.4f,%d,%d%n",
                                        seed, k, perEpoch ? "epoca" : "fixo", initialRate, decayEpochs, valMixMse, cleanAcc, internalAcc,
                                        r.bestEpoch() + 1, r.trainMse().length);

                                runs.add(new Run(seed, k, perEpoch, initialRate, decayEpochs, valMixMse, cleanAcc, internalAcc, r));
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
            summary.println("copias,modo,initialRate,decayEpochs,valMixMSE_media,valMixMSE_dp,cleanAcc_media,cleanAcc_dp,internalAcc_media,internalAcc_dp");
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

        // 4. melhor configuração = a primeira; dentro dela, a seed com menor MSE de validação
        List<Run> bestConfig = configs.get(0);
        Run best = bestConfig.get(0);
        for (Run run : bestConfig) {
            if (run.valMixMse() < best.valMixMse()) {
                best = run;
            }
        }
        Perceptron bestSingle = best.result().best();
        Perceptron averaged = averageWeights(bestConfig);

        double singleMse = Trainer.mse(bestSingle, validationMix.x, validationMix.t);
        double averagedMse = Trainer.mse(averaged, validationMix.x, validationMix.t);

        Perceptron finalPerceptron = (averagedMse < singleMse) ? averaged : bestSingle;

        double bestThreshold = 0.5;
        double bestThresholdAcc = accuracy(finalPerceptron, validationMix.x, validationMix.t, 0.5);
        for (int i = 0; i <= 20; i++) {
            double th = 0.30 + i * 0.02;
            double acc = accuracy(finalPerceptron, validationMix.x, validationMix.t, th);
            if (acc > bestThresholdAcc + 0.002) {   // só troca se ganhar mais que ~4 imagens em 2200
                bestThreshold = th;
                bestThresholdAcc = acc;
            }
        }

        Files.writeString(Path.of("threshold.txt"), Double.toString(bestThreshold));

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
                "melhor configuracao: copias=%d modo=%s initialRate=%s decayEpochs=%s, valMSE medio=%.4f%n",
                best.copies(), best.perEpoch() ? "epoca" : "fixo", best.initialRate(), best.decayEpochs(), meanMse(bestConfig));
        System.out.printf(Locale.ROOT, "melhor seed dessa configuracao: %d, valMSE=%.4f, melhor epoca %d%n",
                best.seed(), best.valMixMse(), r.bestEpoch() + 1);
        System.out.printf(Locale.ROOT, "individual: valMixMSE=%.6f clean=%.4f interno=%.4f%n",
                singleMse,
                accuracy(bestSingle, validation.x, validation.t, 0.5),
                accuracy(bestSingle, internalTest.x, internalTest.t, 0.5));
        System.out.printf(Locale.ROOT, "media:      valMixMSE=%.6f clean=%.4f interno=%.4f%n",
                averagedMse,
                accuracy(averaged, validation.x, validation.t, 0.5),
                accuracy(averaged, internalTest.x, internalTest.t, 0.5));
        System.out.printf(Locale.ROOT, "final (%s), limiar %.2f: clean=%.4f interno=%.4f%n",
                finalPerceptron == averaged ? "media" : "individual", bestThreshold,
                accuracy(finalPerceptron, validation.x, validation.t, bestThreshold),
                accuracy(finalPerceptron, internalTest.x, internalTest.t, bestThreshold));
    }

    /**
     * Calcula a exatidão de um perceptrão com limiar 0.5.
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
        return accuracy(p, images, targets, 0.5);
    }

    /**
     * Calcula a exatidão de um perceptrão com o limiar dado.
     *
     * @param p         Perceptrão a avaliar. Não pode ser nulo.
     * @param images    Imagens, uma por linha. Não pode ser nulo.
     * @param targets   Rótulos (0 ou 1), um por imagem. Não pode ser nulo.
     * @param threshold Limiar de classificação: a saída é 1 quando passa este valor.
     * @return A fração de imagens bem classificadas, em [0, 1].
     * @pre p != null &amp;&amp; images != null &amp;&amp; targets != null
     * @pre images.length == targets.length &amp;&amp; images.length > 0
     * @pos O perceptrão, as imagens e os rótulos não são modificados.
     */
    private static double accuracy(Perceptron p, double[][] images, double[] targets, double threshold) {
        int correct = 0;
        for (int i = 0; i < images.length; i++) {
            if (p.classify(images[i], threshold) == (int) targets[i]) {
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
     * @param initialRate Taxa de aprendizagem inicial.
     * @param decayEpochs Número de épocas ao fim do qual a taxa fica a metade.
     * @param valMixMse   MSE na validação mista na melhor época.
     * @param cleanAcc    Exatidão do melhor perceptrão na validação limpa, em [0, 1].
     * @param internalAcc Exatidão do melhor perceptrão no teste interno, em [0, 1].
     * @param result      Resultado completo devolvido pelo {@link Trainer}.
     */
    private record Run(int seed, int copies, boolean perEpoch, double initialRate, double decayEpochs,
                       double valMixMse, double cleanAcc, double internalAcc,
                       Trainer.TrainingResult result) {
        /**
         * Identifica a configuração deste treino, sem a seed.
         *
         * @return {@code "copies,modo,initialRate,decayEpochs"}, com modo {@code epoca} ou {@code fixo},
         * usado para agrupar treinos e como prefixo das linhas de {@code summary.csv}.
         */
        String config() {
            return copies + "," + (perEpoch ? "epoca" : "fixo") + "," + initialRate + "," + decayEpochs;
        }
    }
}