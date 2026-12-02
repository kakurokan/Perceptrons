package perceptron;

import org.junit.jupiter.api.Nested;
import org.junit.jupiter.api.Test;

import java.util.Random;

import static org.assertj.core.api.Assertions.*;

public class PerceptronTest {

    @Nested
    class ConstrucaoEEncapsulamentoTests {

        @Test
        void constructorValuesMustBeValid() {
            int imagePixels = 10;
            Random ran = new Random(42);
            double r = Math.sqrt(6.0 / (imagePixels + 1));
            Perceptron per = new Perceptron(imagePixels, ran);

            assertThat(per.weightCount()).isEqualTo(11);

            for (double weight : per.getWeights()) {
                assertThat(weight).isGreaterThanOrEqualTo(-r).isLessThan(r);
            }
        }

        @Test
        void weightsEncapsulationAndCopyMustBeIndependent() {
            double[] initialWeights = {0.1, 0.2, -0.3};
            Perceptron original = new Perceptron(initialWeights);

            // Alterar o array original passado ao construtor não afeta o perceptron
            initialWeights[0] = 999;
            assertThat(original.getWeights()).containsExactly(0.1, 0.2, -0.3);

            // Alterar o array devolvido por getWeights() não afeta o perceptron original
            double[] alterado = original.getWeights();
            alterado[1] = 888.0;
            assertThat(original.getWeights()).containsExactly(0.1, 0.2, -0.3);

            // Treinar cópia não altera os pesos do original
            Perceptron clone = original.copy();
            clone.update(new double[]{1.0, 1.0}, 1.0, 0.5);
            assertThat(original.getWeights()).containsExactly(0.1, 0.2, -0.3);
        }
    }

    @Nested
    class SigmoidTests {

        @Test
        void testSigmoidZeroAndSymmetry() {
            assertThat(Perceptron.sigmoid(0.0)).isCloseTo(0.5, within(1e-9));

            double z = 2.5;
            assertThat(Perceptron.sigmoid(-z))
                    .isCloseTo(1.0 - Perceptron.sigmoid(z), within(1e-9));
        }

        @Test
        void testSigmoidNumericalExtremes() {
            assertThat(Perceptron.sigmoid(1000.0)).isNotNaN().isCloseTo(1.0, within(1e-9));
            assertThat(Perceptron.sigmoid(-1000.0)).isNotNaN().isCloseTo(0.0, within(1e-9));
            assertThat(Perceptron.sigmoid(Double.POSITIVE_INFINITY)).isEqualTo(1.0);
            assertThat(Perceptron.sigmoid(Double.NEGATIVE_INFINITY)).isEqualTo(0.0);
        }
    }

    @Nested
    class OutputEClassifyTests {

        @Test
        void outputMatchesHandCalculationIncludingBias() {
            // w0 (bias) = 0.5, w1 = -1.0, w2 = 2.0
            Perceptron p = new Perceptron(new double[]{0.5, -1.0, 2.0});
            double[] image = {0.25, 0.5};

            // z = 0.5 + (-1.0 * 0.25) + (2.0 * 0.5) = 1.25
            // g(1.25) = 1 / (1 + e^-1.25) ≈ 0.777299861174691
            assertThat(p.output(image)).isCloseTo(0.777299861174691, within(1e-9));
            assertThat(image).containsExactly(0.25, 0.5); // imagem não foi alterada
        }

        @Test
        void classifyRespectsStrictThresholdBoundary() {
            // w0 = -0.5, w1 = 1.0 -> para image = {0.5}, z = 0.0 -> output = 0.5
            Perceptron p = new Perceptron(new double[]{-0.5, 1.0});
            double[] boundaryImage = {0.5};

            assertThat(p.output(boundaryImage)).isCloseTo(0.5, within(1e-9));
            assertThat(p.classify(boundaryImage, 0.5)).isZero();      // exatamente 0.5 deve dar 0
            assertThat(p.classify(boundaryImage, 0.499999)).isOne();  // acima do limiar dá 1
        }

        @Test
        void outputAndClassifyRejectInvalidImageLength() {
            Perceptron p = new Perceptron(new double[]{0.1, 0.2, 0.3}); // espera 2 píxeis

            assertThatThrownBy(() -> p.output(new double[]{1.0}))
                    .isInstanceOf(IllegalArgumentException.class);
            assertThatThrownBy(() -> p.classify(new double[]{1.0, 2.0, 3.0}, 0.5))
                    .isInstanceOf(IllegalArgumentException.class);
        }
    }

    @Nested
    class UpdateTests {

        @Test
        void updateMatchesHandCalculationAndPreservesImage() {
            Perceptron p = new Perceptron(new double[]{0.1, 0.2, -0.4});
            double[] image = {0.5, 1.0};

            // z = 0.1 + 0.2*0.5 + (-0.4)*1.0 = -0.2
            // o = sigmoid(-0.2) ≈ 0.450166002687522
            // step = 0.5 * (1.0 - o) * o * (1.0 - o) ≈ 0.068046513287623
            p.update(image, 1.0, 0.5);

            double[] updated = p.getWeights();
            assertThat(updated[0]).isCloseTo(0.168046513287623, within(1e-9));
            assertThat(updated[1]).isCloseTo(0.234023256643812, within(1e-9));
            assertThat(updated[2]).isCloseTo(-0.331953486712377, within(1e-9));

            assertThat(image).containsExactly(0.5, 1.0); // garante que a imagem não foi modificada
        }

        @Test
        void analyticalGradientMatchesFiniteDifferences() {
            Perceptron p = new Perceptron(new double[]{0.2, -0.5, 0.8});
            double[] x = {0.4, 0.9};
            double target = 1.0;
            double eps = 1e-7;

            // learningRate = 1.0, (w_depois - w_antes) = -dE/dw para E = 0.5 * (target - o)^2
            double[] wBefore = p.getWeights();
            Perceptron copy = p.copy();
            copy.update(x, target, 1.0);
            double[] analyticalNegGrad = copy.getWeights();

            for (int j = 0; j < wBefore.length; j++) {
                double[] wPlus = wBefore.clone();
                double[] wMinus = wBefore.clone();
                wPlus[j] += eps;
                wMinus[j] -= eps;

                double ePlus = 0.5 * Math.pow(target - new Perceptron(wPlus).output(x), 2);
                double eMinus = 0.5 * Math.pow(target - new Perceptron(wMinus).output(x), 2);
                double numericalNegGrad = -(ePlus - eMinus) / (2.0 * eps);

                assertThat(analyticalNegGrad[j] - wBefore[j])
                        .isCloseTo(numericalNegGrad, within(1e-7));
            }
        }

        @Test
        void smallUpdateStepReducesExampleError() {
            Perceptron p = new Perceptron(new double[]{0.1, -0.3, 0.4});
            double[] x = {0.8, 0.2};
            double target = 1.0;

            double errorBefore = Math.abs(target - p.output(x));
            p.update(x, target, 0.05);
            double errorAfter = Math.abs(target - p.output(x));

            assertThat(errorAfter).isLessThan(errorBefore);
        }

        @Test
        void updateDoesNotChangeWeightsWhenGradientIsZero() {
            // w0 = 1000.0 satura a sigmoide em 1.0 -> derivada o*(1-o) = 0
            Perceptron p = new Perceptron(new double[]{1000.0, 0.5});
            double[] image = {1.0};

            p.update(image, 0.0, 0.5);

            assertThat(p.getWeights()).containsExactly(1000.0, 0.5);
        }

        @Test
        void updateDoesNotChangeWeightsWhenOutputEqualsTarget() {
            // z = 0.0 -> output = 0.5 -> se target = 0.5, erro (t - o) = 0
            Perceptron p = new Perceptron(new double[]{0.0, 0.0});
            double[] image = {1.0};

            p.update(image, 0.5, 0.5);

            assertThat(p.getWeights()).containsExactly(0.0, 0.0);
        }

        @Test
        void updateRejectsInvalidArguments() {
            Perceptron p = new Perceptron(new double[]{0.1, 0.2});

            assertThatThrownBy(() -> p.update(new double[]{1.0}, 1.0, 0.0))
                    .isInstanceOf(IllegalArgumentException.class);
            assertThatThrownBy(() -> p.update(new double[]{1.0}, 1.0, -0.1))
                    .isInstanceOf(IllegalArgumentException.class);
            assertThatThrownBy(() -> p.update(new double[]{1.0, 2.0}, 1.0, 0.1))
                    .isInstanceOf(IllegalArgumentException.class);
        }
    }
}