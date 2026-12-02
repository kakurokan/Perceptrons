package perceptron;

import org.junit.jupiter.api.Nested;
import org.junit.jupiter.api.Test;
import utils.Augmentation;

import java.util.Random;

import static org.assertj.core.api.Assertions.*;

public class TrainerTest {

    @Nested
    class MseTests {

        @Test
        void mseIsZeroWhenPredictionsMatchTargetsExactly() {
            Perceptron p = new Perceptron(new double[]{-1000.0, 2000.0});
            double[][] images = {{0.0}, {1.0}};
            double[] targets = {0.0, 1.0};

            assertThat(Trainer.mse(p, images, targets)).isZero();
        }

        @Test
        void mseMatchesHandCalculationAndPreservesState() {
            // bias = 0.0, w1 = 1.0, w2 = -1.0
            Perceptron p = new Perceptron(new double[]{0.0, 1.0, -1.0});
            double[][] images = {
                    {1.0, 0.0}, // z =  1.0 -> o = sigmoid(1.0),  t = 1.0
                    {0.0, 1.0}, // z = -1.0 -> o = sigmoid(-1.0), t = 0.0
                    {1.0, 1.0}  // z =  0.0 -> o = 0.5,           t = 1.0
            };
            double[] targets = {1.0, 0.0, 1.0};

            // MSE = ((1 - g(1))^2 + (0 - g(-1))^2 + (1 - 0.5)^2) / 3 ≈ 0.131552992085676
            double mse = Trainer.mse(p, images, targets);

            assertThat(mse).isGreaterThanOrEqualTo(0.0)
                    .isCloseTo(0.131552992085676, within(1e-9));

            // Garante que mse() é estritamente de leitura (@pos)
            assertThat(p.getWeights()).containsExactly(0.0, 1.0, -1.0);
            assertThat(images[0]).containsExactly(1.0, 0.0);
            assertThat(targets).containsExactly(1.0, 0.0, 1.0);
        }
    }

    @Nested
    class ConvergenciaEDeterminismoTests {

        @Test
        void convergesOnOrLogicalFunction() {
            double[][] x = {{0.0, 0.0}, {0.0, 1.0}, {1.0, 0.0}, {1.0, 1.0}};
            double[] t = {0.0, 1.0, 1.0, 1.0};
            Augmentation.Dataset dataset = new Augmentation.Dataset(x, t);

            Trainer trainer = new Trainer(1.5, 500.0, 300, 300, 1e-6);
            Trainer.TrainingResult res = trainer.train(dataset, dataset, new Random(42));

            assertThat(res.bestValidationMse()).isLessThan(0.02);
            assertThat(Trainer.mse(res.best(), x, t)).isCloseTo(res.bestValidationMse(), within(1e-12));

            for (int i = 0; i < x.length; i++) {
                assertThat(res.best().classify(x[i], 0.5)).isEqualTo((int) t[i]);
            }
        }

        @Test
        void convergesOnAndLogicalFunction() {
            double[][] x = {{0.0, 0.0}, {0.0, 1.0}, {1.0, 0.0}, {1.0, 1.0}};
            double[] t = {0.0, 0.0, 0.0, 1.0};
            Augmentation.Dataset dataset = new Augmentation.Dataset(x, t);

            Trainer trainer = new Trainer(1.5, 500.0, 400, 400, 1e-6);
            Trainer.TrainingResult res = trainer.train(dataset, dataset, new Random(42));

            assertThat(res.bestValidationMse()).isLessThan(0.02);
            for (int i = 0; i < x.length; i++) {
                assertThat(res.best().classify(x[i], 0.5)).isEqualTo((int) t[i]);
            }
        }

        @Test
        void smallerDecayStepsReducesEffectiveLearningRateFaster() {
            double[][] x = {{0.0, 0.0}, {0.0, 1.0}, {1.0, 0.0}, {1.0, 1.0}};
            double[] t = {0.0, 0.0, 0.0, 1.0}; // Porta AND
            Augmentation.Dataset dataset = new Augmentation.Dataset(x, t);

            // Mesma seed (mesmos pesos iniciais e mesma ordem), mas decaySteps agressivo vs quase nulo
            Trainer fastDecay = new Trainer(1.0, 1.0, 5, 5, 0.0);
            Trainer slowDecay = new Trainer(1.0, 1_000_000.0, 5, 5, 0.0);

            Trainer.TrainingResult resFast = fastDecay.train(dataset, dataset, new Random(77));
            Trainer.TrainingResult resSlow = slowDecay.train(dataset, dataset, new Random(77));

            assertThat(resFast.best().getWeights()).isNotEqualTo(resSlow.best().getWeights());
            assertThat(resSlow.bestValidationMse()).isLessThan(resFast.bestValidationMse());
        }

        @Test
        void sameSeedProducesBitForBitIdenticalResults() {
            double[][] x = {{0.0, 0.0}, {0.0, 1.0}, {1.0, 0.0}, {1.0, 1.0}};
            double[] t = {0.0, 0.0, 0.0, 1.0};
            Augmentation.Dataset dataset = new Augmentation.Dataset(x, t);

            Trainer trainer = new Trainer(0.8, 200.0, 50, 20, 1e-5);
            Trainer.TrainingResult r1 = trainer.train(dataset, dataset, new Random(123));
            Trainer.TrainingResult r2 = trainer.train(dataset, dataset, new Random(123));

            assertThat(r1.bestEpoch()).isEqualTo(r2.bestEpoch());
            assertThat(r1.trainMse()).containsExactly(r2.trainMse());
            assertThat(r1.validationMse()).containsExactly(r2.validationMse());
            assertThat(r1.best().getWeights()).containsExactly(r2.best().getWeights());
        }

        @Test
        void differentSeedsProduceDifferentWeights() {
            double[][] x = {{0.0, 0.0}, {1.0, 1.0}};
            double[] t = {0.0, 1.0};
            Augmentation.Dataset dataset = new Augmentation.Dataset(x, t);

            Trainer trainer = new Trainer(0.5, 100.0, 10, 10, 1e-5);
            Trainer.TrainingResult r1 = trainer.train(dataset, dataset, new Random(1));
            Trainer.TrainingResult r2 = trainer.train(dataset, dataset, new Random(999));

            assertThat(r1.best().getWeights()).isNotEqualTo(r2.best().getWeights());
        }
    }

    @Nested
    class EarlyStoppingTests {

        @Test
        void earlyStoppingHaltsBeforeMaxEpochsAndRestoresBestWeights() {
            double[][] trainX = {{1.0, 0.0}, {0.0, 1.0}};
            double[] trainT = {1.0, 0.0};
            // Validação invertida: à medida que aprende o treino, o erro de validação sobe sempre
            double[][] valX = {{1.0, 0.0}, {0.0, 1.0}};
            double[] valT = {0.0, 1.0};

            int patience = 3;
            Trainer trainer = new Trainer(2.0, 500.0, 100, patience, 1e-4);
            Trainer.TrainingResult res = trainer.train(
                    new Augmentation.Dataset(trainX, trainT),
                    new Augmentation.Dataset(valX, valT),
                    new Random(7));

            // Época 0 melhora de +Infinity; épocas 1, 2, 3 falham, para na época 3 (total = 4 épocas)
            assertThat(res.trainMse()).hasSize(1 + patience);
            assertThat(res.validationMse()).hasSize(1 + patience);
            assertThat(res.bestEpoch()).isZero();

            // O perceptron devolvido tem de ser a cópia da bestEpoch e NÃO o da última época
            assertThat(Trainer.mse(res.best(), valX, valT))
                    .isCloseTo(res.validationMse()[0], within(1e-12))
                    .isLessThan(res.validationMse()[patience]);
        }

        @Test
        void minDeltaPreventsResettingPatienceOnNegligibleImprovements() {
            double[][] x = {{1.0, 0.0}, {0.0, 1.0}};
            double[] t = {1.0, 0.0};
            Augmentation.Dataset dataset = new Augmentation.Dataset(x, t);

            // minDelta = 0.5 é impossível de superar entre épocas consecutivas, para após 1 + patience épocas
            Trainer trainer = new Trainer(0.01, 1000.0, 50, 2, 0.5);
            Trainer.TrainingResult res = trainer.train(dataset, dataset, new Random(10));

            assertThat(res.trainMse()).hasSize(3);
            assertThat(res.bestEpoch()).isZero();
        }

        @Test
        void runsUntilMaxEpochsWhenPatienceIsNotExhausted() {
            double[][] x = {{0.0, 0.0}, {1.0, 1.0}};
            double[] t = {0.0, 1.0};
            Augmentation.Dataset dataset = new Augmentation.Dataset(x, t);

            int maxEpochs = 6;
            Trainer trainer = new Trainer(0.5, 100.0, maxEpochs, 50, 0.0);
            Trainer.TrainingResult res = trainer.train(dataset, dataset, new Random(15));

            assertThat(res.trainMse()).hasSize(maxEpochs);
            assertThat(res.validationMse()).hasSize(maxEpochs);
            assertThat(res.bestEpoch()).isBetween(0, maxEpochs - 1);
            assertThat(res.bestValidationMse()).isEqualTo(res.validationMse()[res.bestEpoch()]);
        }
    }

    @Nested
    class AugmentationETransformacaoTests {

        @Test
        void perEpochAugmentationAppliesTransformAndPreservesInputs() {
            double[][] images = new double[4][Augmentation.SIZE];
            images[0][0] = 1.0;
            images[1][1] = 1.0;
            images[2][2] = 1.0;
            images[3][3] = 1.0;
            double[] targets = {0.0, 0.0, 1.0, 1.0};

            // Simula a poda: extrai apenas 4 píxeis específicos
            Augmentation.Dataset valReduced = new Augmentation.Dataset(
                    new double[][]{
                            {1.0, 0.0, 0.0, 0.0},
                            {0.0, 1.0, 0.0, 0.0},
                            {0.0, 0.0, 1.0, 0.0},
                            {0.0, 0.0, 0.0, 1.0}
                    },
                    targets);

            Trainer trainer = new Trainer(0.5, 100.0, 8, 8, 1e-5);
            Trainer.TrainingResult res = trainer.train(
                    images, targets, 2,
                    img -> new double[]{img[0], img[1], img[2], img[3]},
                    valReduced, new Random(9));

            assertThat(res.best()).isNotNull();
            assertThat(res.best().weightCount()).isEqualTo(5); // 4 píxeis + bias
            assertThat(res.trainMse()).hasSize(8);
            assertThat(res.validationMse()).hasSize(8);

            // Garante que as imagens originais de treino não foram modificadas (@pos)
            assertThat(images[0][0]).isEqualTo(1.0);
            assertThat(images[0][1]).isZero();
            assertThat(targets).containsExactly(0.0, 0.0, 1.0, 1.0);
        }

        @Test
        void perEpochAugmentationSupportsZeroCopies() {
            double[][] images = new double[2][Augmentation.SIZE];
            images[0][0] = 1.0;
            images[1][1] = 1.0;
            double[] targets = {0.0, 1.0};
            Augmentation.Dataset validation = new Augmentation.Dataset(images, targets);

            Trainer trainer = new Trainer(0.5, 50.0, 5, 5, 1e-5);
            Trainer.TrainingResult res = trainer.train(
                    images, targets, 0,
                    img -> img,
                    validation, new Random(3));

            assertThat(res.best().weightCount()).isEqualTo(Augmentation.SIZE + 1);
            assertThat(res.trainMse()).hasSize(5);
        }
    }
}