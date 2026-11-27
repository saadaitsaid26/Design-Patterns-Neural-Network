package ma.enset.neuralnetwork.strategy;

/**
 * Rectified Linear Unit (ReLU) activation function: f(x) = max(0, x).
 * Widely used in modern deep neural networks to prevent vanishing gradients.
 */
public class ReLUActivation implements ActivationFunction {

    @Override
    public double activate(double x) {
        if (Double.isNaN(x)) {
            throw new IllegalArgumentException("Cannot activate NaN value");
        }
        return Math.max(0.0, x);
    }

    @Override
    public String getName() {
        return "ReLU";
    }

    @Override
    public String toString() {
        return getName();
    }
}
