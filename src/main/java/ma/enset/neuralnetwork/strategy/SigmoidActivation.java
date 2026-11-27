package ma.enset.neuralnetwork.strategy;

/**
 * Standard logistic Sigmoid activation function: f(x) = 1 / (1 + e^(-x)).
 *
 * <p><strong>Note on Mathematical Correction:</strong>
 * The examination statement printed "f(x) = 1 / (1 - e^(-x))", which is mathematically
 * invalid (asymptote at x=0, not bounded in [0, 1]). This class implements the mathematically
 * correct logistic sigmoid with numerical clipping for stability.
 */
public class SigmoidActivation implements ActivationFunction {

    private static final double MAX_EXP_INPUT = 40.0;
    private static final double MIN_EXP_INPUT = -40.0;

    @Override
    public double activate(double x) {
        if (Double.isNaN(x)) {
            throw new IllegalArgumentException("Cannot activate NaN value");
        }
        if (x >= MAX_EXP_INPUT) {
            return 1.0;
        }
        if (x <= MIN_EXP_INPUT) {
            return 0.0;
        }
        return 1.0 / (1.0 + Math.exp(-x));
    }

    @Override
    public String getName() {
        return "Sigmoid";
    }

    @Override
    public String toString() {
        return getName();
    }
}
