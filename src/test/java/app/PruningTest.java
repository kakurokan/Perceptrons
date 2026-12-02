package app;

import org.junit.jupiter.api.Test;

import static org.assertj.core.api.Assertions.*;

public class PruningTest {

    @Test
    void importanceExcludesBiasAndZeroesConstantOrZeroWeightPixels() {
        // bias = 0.5; pixel 0: peso -2.0 e varia; pixel 1: peso 3.0 mas constante; pixel 2: peso 0.0
        double[] weights = {0.5, -2.0, 3.0, 0.0};
        double[][] images = {
                {0.2, 0.5, 0.1},
                {0.8, 0.5, 0.9}
        };

        double[] imp = Pruning.importance(weights, images);

        assertThat(imp).hasSize(3);
        assertThat(imp[0]).isCloseTo(0.6, within(1e-9)); // |-2.0| * std({0.2, 0.8}) = 2.0 * 0.3
        assertThat(imp[1]).isZero();
        assertThat(imp[2]).isZero();
    }

    @Test
    void keptPixelsDiscardsLeastImportantAndReturnsSortedIndices() {
        // Ordem crescente de importância: pixel 3 (pior), 0, 4, 1, 2 (melhor)
        Integer[] order = {3, 0, 4, 1, 2};

        int[] kept = Pruning.keptPixels(order, 2); // remove 3 e 0

        assertThat(kept).containsExactly(1, 2, 4);
    }

    @Test
    void selectColumnsExtractsOnlyKeptPixelsWithoutMutatingImages() {
        double[][] images = {
                {10.0, 20.0, 30.0, 40.0},
                {50.0, 60.0, 70.0, 80.0}
        };

        double[][] reduced = Pruning.selectColumns(images, new int[]{1, 3});

        assertThat(reduced).hasDimensions(2, 2);
        assertThat(reduced[0]).containsExactly(20.0, 40.0);
        assertThat(reduced[1]).containsExactly(60.0, 80.0);
        assertThat(images[0]).containsExactly(10.0, 20.0, 30.0, 40.0);
    }
}