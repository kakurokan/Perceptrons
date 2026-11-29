package utils;

import java.util.Arrays;

/**
 * Pré-processamento das imagens 20×20, aplicado da mesma forma ao treino (depois do
 * augmentation), à validação, ao teste interno e ao {@code evalX.csv}.
 *
 * <p>Passos, por esta ordem:</p>
 * <ol>
 *   <li>filtro de mediana 3×3: tira o ruído sal e pimenta e reduz o gaussiano;</li>
 *   <li>centrar e endireitar: desloca o centro de massa para o centro da imagem e anula a
 *       inclinação do dígito (deskew), numa só interpolação bilinear;</li>
 *   <li>normalizar o contraste: o pixel mais claro passa a valer 1.</li>
 * </ol>
 */
public final class Preprocessing {

    private static final int SIDE = Augmentation.SIDE;
    private static final int SIZE = Augmentation.SIZE;
    private static final double CENTER = (SIDE - 1) / 2.0;
    /** Inclinação máxima corrigida, para não deformar imagens quase vazias ou estranhas. */
    private static final double MAX_SKEW = 1.0;

    private Preprocessing() {
    }

    /** Aplica todos os passos a uma imagem. */
    public static double[] preprocess(double[] img) {
        return normalizeContrast(centerAndDeskew(medianFilter(img)));
    }

    /** Aplica {@link #preprocess} a todas as imagens (não modifica as originais). */
    public static double[][] preprocessAll(double[][] images) {
        double[][] out = new double[images.length][];
        for (int i = 0; i < images.length; i++) {
            out[i] = preprocess(images[i]);
        }
        return out;
    }

    /** Filtro de mediana 3×3: cada pixel passa a ser a mediana dele e dos 8 vizinhos. */
    public static double[] medianFilter(double[] img) {
        double[] out = new double[SIZE];
        double[] window = new double[9];
        for (int r = 0; r < SIDE; r++) {
            for (int c = 0; c < SIDE; c++) {
                int n = 0;
                for (int dr = -1; dr <= 1; dr++) {
                    for (int dc = -1; dc <= 1; dc++) {
                        window[n++] = pixel(img, r + dr, c + dc);
                    }
                }
                Arrays.sort(window);
                out[r * SIDE + c] = window[4];   // o do meio dos 9
            }
        }
        return out;
    }

    /**
     * Centra o dígito pelo centro de massa e endireita-o.
     * Centro: (cx, cy) = média das posições pesada pela intensidade.
     * Inclinação: skew = mu11 / mu02, com mu11 = soma de (x - cx)(y - cy)·I
     * e mu02 = soma de (y - cy)²·I.
     */
    public static double[] centerAndDeskew(double[] img) {
        double mass = 0, cx = 0, cy = 0;
        for (int r = 0; r < SIDE; r++) {
            for (int c = 0; c < SIDE; c++) {
                double v = img[r * SIDE + c];
                mass += v;
                cx += v * c;
                cy += v * r;
            }
        }
        if (mass <= 1e-9) {
            return img.clone();   // imagem vazia: nada a centrar
        }
        cx /= mass;
        cy /= mass;

        double mu11 = 0, mu02 = 0;
        for (int r = 0; r < SIDE; r++) {
            for (int c = 0; c < SIDE; c++) {
                double v = img[r * SIDE + c];
                mu11 += v * (c - cx) * (r - cy);
                mu02 += v * (r - cy) * (r - cy);
            }
        }
        double skew = mu02 > 1e-9 ? mu11 / mu02 : 0;
        skew = Math.max(-MAX_SKEW, Math.min(MAX_SKEW, skew));

        // cada pixel novo vai buscar o ponto correspondente da imagem original
        double[] out = new double[SIZE];
        for (int r = 0; r < SIDE; r++) {
            for (int c = 0; c < SIDE; c++) {
                double sy = cy + (r - CENTER);
                double sx = cx + (c - CENTER) + skew * (r - CENTER);
                out[r * SIDE + c] = bilinear(img, sy, sx);
            }
        }
        return out;
    }

    /** Divide a imagem pelo seu valor máximo, para o pixel mais claro valer 1. */
    public static double[] normalizeContrast(double[] img) {
        double max = 0;
        for (double v : img) {
            max = Math.max(max, v);
        }
        double[] out = img.clone();
        if (max > 1e-9) {
            for (int k = 0; k < SIZE; k++) {
                out[k] = Math.min(1.0, Math.max(0.0, img[k] / max));
            }
        }
        return out;
    }

    /** Interpolação bilinear; fora da imagem conta como 0. */
    private static double bilinear(double[] img, double row, double col) {
        int r0 = (int) Math.floor(row);
        int c0 = (int) Math.floor(col);
        double fr = row - r0;
        double fc = col - c0;
        return (1 - fr) * ((1 - fc) * pixel(img, r0, c0) + fc * pixel(img, r0, c0 + 1))
                + fr * ((1 - fc) * pixel(img, r0 + 1, c0) + fc * pixel(img, r0 + 1, c0 + 1));
    }

    /** Valor do pixel (r, c), ou 0 se estiver fora da imagem. */
    private static double pixel(double[] img, int r, int c) {
        if (r < 0 || r >= SIDE || c < 0 || c >= SIDE) {
            return 0;
        }
        return img[r * SIDE + c];
    }
}