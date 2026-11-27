package ma.enset.neuralnetwork.strategy;

import java.util.Objects;

/**
 * Numerically stable Softmax activation function operating on vector logits:
 * P(y = i | z) = exp(z_i - max(z)) / sum_j(exp(z_j - max(z))).
 *
 * <p>Subtracting max(z) prevents floating-point overflow for large positive inputs.
 */
public class SoftmaxActivation implements VectorActivationFunction {

    @Override
    public double[] activateVector(double[] inputs) {
        Objects.requireNonNull(inputs, "Inputs vector cannot be null");
        if (inputs.length == 0) {
            throw new IllegalArgumentException("Inputs vector cannot be empty");
        }

        // Find maximum logit for numerical stability
        double max = Double.NEGATIVE_INFINITY;
        for (double v : inputs) {
            if (Double.isNaN(v)) {
                throw new IllegalArgumentException("Inputs cannot contain NaN");
            }
            if (v > max) {
                max = v;
            }
        }

        double[] exp = new double[inputs.length];
        double sum = 0.0;
        for (int i = 0; i < inputs.length; i++) {
            exp[i] = Math.exp(inputs[i] - max);
            sum += exp[i];
        }

        double[] probabilities = new double[inputs.length];
        for (int i = 0; i < inputs.length; i++) {
            probabilities[i] = exp[i] / sum;
        }
        return probabilities;
    }

    @Override
    public String getName() {
        return "SoftMax";
    }

    @Override
    public String toString() {
        return getName();
    }
}
