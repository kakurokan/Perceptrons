package app;

import perceptron.Perceptron;
import utils.Augmentation;
import utils.CsvUtils;

import java.io.BufferedReader;
import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Paths;
import java.util.ArrayList;
import java.util.List;

/**
 * Submissão ao Kaggle do Problema 4 (perceptrão que distingue o dígito 3 do 8).
 * <p>
 * Este programa não treina. Carrega o perceptrão reduzido escolhido em {@link Pruning}
 * (só com os píxeis que ficaram), classifica todas as imagens de {@code evalX.csv}, usando
 * só esses píxeis de cada uma, e escreve o ficheiro de submissão com cabeçalho
 * {@code id,label}, onde {@code id} é o índice da linha em {@code evalX.csv} (a começar em 0)
 * e {@code label} é 0 (dígito 3) ou 1 (dígito 8), obtido com limiar 0.5 na saída do perceptrão.
 * <p>
 * Uso:
 * <pre>
 * java -cp out app.KaggleSubmission results/pruned_weights.csv data/evalX.csv submission.csv
 * </pre>
 * Para testar antes da janela do Kaggle, usa-se o conjunto rotulado como se fosse o de
 * avaliação (o quarto argumento é opcional e só serve para mostrar a exatidão):
 * <pre>
 * java -cp out app.KaggleSubmission results/pruned_weights.csv data/dataset.csv test.csv data/labels.csv
 * </pre>
 */
public final class KaggleSubmission {

    /** Classe utilitária: não é instanciável. */
    private KaggleSubmission() {
    }

    /**
     * Modelo reduzido.
     *
     * @param pixels  Índices dos píxeis usados, pela ordem do ficheiro.
     * @param weights Pesos: w0 na posição 0 e o peso de {@code pixels[j]} na posição {@code j + 1}.
     * @inv weights.length == pixels.length + 1
     */
    private record PrunedModel(int[] pixels, double[] weights) {
    }

    /**
     * Ponto de entrada: carrega o modelo, classifica as imagens de avaliação e escreve a submissão.
     *
     * @param args Argumentos opcionais, por ordem: ficheiro do modelo (por omissão
     *             {@code results/pruned_weights.csv}), ficheiro de avaliação ({@code data/evalX.csv}),
     *             ficheiro de saída ({@code submission.csv}) e ficheiro de rótulos para calcular
     *             a exatidão (nenhum).
     * @throws Exception                se um ficheiro não puder ser lido ou escrito.
     * @throws IllegalArgumentException se o ficheiro do modelo for inválido (ver {@link #readModel}),
     *                                  se uma imagem não tiver {@code Augmentation.SIZE} píxeis
     *                                  ou se o número de rótulos for diferente do número de imagens.
     * @pre args != null
     * @pos O ficheiro de saída contém uma linha {@code id,label} por imagem, com label em {0, 1}.
     * @pos Os ficheiros de entrada não são modificados.
     */
    public static void main(String[] args) throws Exception {
        String modelPath = args.length > 0 ? args[0] : "results/pruned_weights.csv";
        String evalPath = args.length > 1 ? args[1] : "data/evalX.csv";
        String outPath = args.length > 2 ? args[2] : "submission.csv";
        String labelPath = args.length > 3 ? args[3] : null;

        // 1. load the pruned perceptron
        PrunedModel model = readModel(modelPath);
        Perceptron p = new Perceptron(model.weights());

        // 2. read the evaluation images and prepare them exactly like the training data
        double[][] x = CsvUtils.clip01(CsvUtils.readMatrix(evalPath));
        checkSize(x, evalPath);

        // 3. classify: keep only the model's pixels, output g(z), then threshold at 0.5
        //    (never submit the raw outputs)
        double[] o = new double[x.length];
        for (int i = 0; i < x.length; i++) {
            double[] reduced = CsvUtils.selectRows(x[i], model.pixels());   // reduced[j] = x[i][pixels[j]]
            o[i] = p.output(reduced);
        }
        int[] labels = CsvUtils.threshold(o);

        // 4. write the submission
        CsvUtils.writeSubmission(outPath, labels);
        int eights = 0;
        for (int label : labels) {
            eights += label;
        }
        System.out.printf("wrote %s: %d images, %d classified as 8 and %d as 3 (%d weights)%n",
                outPath, labels.length, eights, labels.length - eights, p.weightCount());

        // optional: accuracy, when testing with labelled data
        if (labelPath != null) {
            double[] t = CsvUtils.encodeLabels(CsvUtils.readLabels(labelPath));
            if (t.length != labels.length) {
                throw new IllegalArgumentException(labelPath + " has " + t.length
                        + " labels but " + evalPath + " has " + labels.length + " images");
            }
            int correct = 0;
            for (int i = 0; i < labels.length; i++) {
                if (labels[i] == (int) t[i]) {
                    correct++;
                }
            }
            System.out.printf("accuracy: %.2f%%%n", 100.0 * correct / labels.length);
        }
    }

    /**
     * Lê o modelo escrito por {@link Pruning}: um cabeçalho, uma linha {@code bias,w0} e uma linha
     * {@code pixel,peso} por cada píxel que ficou. Não usa {@link CsvUtils#readMatrix}, que
     * saltaria a linha {@code bias} como se fosse um segundo cabeçalho.
     *
     * @param path Ficheiro do modelo. Não pode ser nulo.
     * @return Os índices dos píxeis e os pesos, pela ordem do ficheiro.
     * @throws IOException              se o ficheiro não puder ser lido.
     * @throws IllegalArgumentException se uma linha não tiver dois campos numéricos (fora o
     *                                  {@code bias}), se não houver exatamente uma linha {@code bias}
     *                                  ou se um índice se repetir ou não estiver em
     *                                  [0, {@code Augmentation.SIZE}).
     * @pre path != null
     * @pos result.weights().length == result.pixels().length + 1
     * @pos O ficheiro não é modificado.
     */
    private static PrunedModel readModel(String path) throws IOException {
        Double bias = null;
        List<Integer> pixelList = new ArrayList<>();
        List<Double> weightList = new ArrayList<>();
        boolean[] seen = new boolean[Augmentation.SIZE];

        try (BufferedReader in = Files.newBufferedReader(Paths.get(path), StandardCharsets.UTF_8)) {
            in.readLine();                       // header: pixel,peso
            int lineNumber = 1;
            String line;
            while ((line = in.readLine()) != null) {
                lineNumber++;
                line = line.trim();
                if (line.isEmpty()) {
                    continue;
                }
                String where = path + ", line " + lineNumber + ": ";
                String[] parts = line.split(",", -1);
                if (parts.length != 2) {
                    throw new IllegalArgumentException(where + "expected 2 columns but found " + parts.length);
                }
                String key = parts[0].trim();
                try {
                    double weight = Double.parseDouble(parts[1].trim());
                    if (key.equals("bias")) {
                        if (bias != null) {
                            throw new IllegalArgumentException(where + "second bias line");
                        }
                        bias = weight;
                    } else {
                        int pixel = Integer.parseInt(key);
                        if (pixel < 0 || pixel >= Augmentation.SIZE) {
                            throw new IllegalArgumentException(where + "pixel out of range: " + pixel);
                        }
                        if (seen[pixel]) {
                            throw new IllegalArgumentException(where + "repeated pixel: " + pixel);
                        }
                        seen[pixel] = true;
                        pixelList.add(pixel);
                        weightList.add(weight);
                    }
                } catch (NumberFormatException e) {
                    throw new IllegalArgumentException(where + "not a number: \"" + line + "\"", e);
                }
            }
        }
        if (bias == null) {
            throw new IllegalArgumentException(path + ": no bias line");
        }

        int[] pixels = new int[pixelList.size()];
        double[] weights = new double[weightList.size() + 1];
        weights[0] = bias;
        for (int j = 0; j < pixels.length; j++) {
            pixels[j] = pixelList.get(j);
            weights[j + 1] = weightList.get(j);
        }
        if (weights.length != pixels.length + 1) {
            throw new IllegalArgumentException(path + ": " + weights.length + " weights for "
                    + pixels.length + " pixels");
        }
        return new PrunedModel(pixels, weights);
    }

    /**
     * Verifica que todas as imagens têm exatamente {@code Augmentation.SIZE} pixels
     * (por exemplo, que o ficheiro não tem uma coluna de id).
     *
     * @param x    Imagens, uma por linha. Não pode ser nulo.
     * @param path Nome do ficheiro, usado na mensagem de erro.
     * @throws IllegalArgumentException se alguma linha não tiver {@code Augmentation.SIZE} valores.
     * @pre x != null
     * @pos As imagens não são modificadas.
     */
    private static void checkSize(double[][] x, String path) {
        for (int i = 0; i < x.length; i++) {
            if (x[i].length != Augmentation.SIZE) {
                throw new IllegalArgumentException(path + ", row " + (i + 1) + ": expected "
                        + Augmentation.SIZE + " pixels but found " + x[i].length);
            }
        }
    }
}