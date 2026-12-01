package utils;

import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.HashSet;
import java.util.Random;
import java.util.Set;

import static org.assertj.core.api.Assertions.*;

public class CsvUtilsTest {

    @Test
    void normalizationClipsPixelsTo01() {
        double[][] clipped = CsvUtils.clip01(new double[][]{{-0.15, 0.0, 0.6, 1.0, 1.12}});
        assertThat(clipped[0]).containsExactly(0.0, 0.0, 0.6, 1.0, 1.0);
    }

    @Test
    void encodeLabelsMaps3To0And8To1() {
        assertThat(CsvUtils.encodeLabels(new int[]{3, 8, 3})).containsExactly(0.0, 1.0, 0.0);
    }

    @Test
    void trainValidationSplitProducesDisjoint800And200Sets() {
        int[][] split = CsvUtils.trainValidationSplit(1000, 0.8, new Random(42));
        assertThat(split[0]).hasSize(800);
        assertThat(split[1]).hasSize(200);

        Set<Integer> union = new HashSet<>();
        for (int i : split[0]) assertThat(union.add(i)).isTrue();
        for (int i : split[1]) assertThat(union.add(i)).isTrue();
        assertThat(union).hasSize(1000);
    }

    @Test
    void writeSubmissionGeneratesValidKaggleFormat(@TempDir Path tempDir) throws IOException {
        Path file = tempDir.resolve("submission.csv");
        CsvUtils.writeSubmission(file.toString(), new int[]{0, 1, 0});

        assertThat(Files.readAllLines(file, StandardCharsets.UTF_8))
                .containsExactly("id,label", "0,0", "1,1", "2,0");
    }
}