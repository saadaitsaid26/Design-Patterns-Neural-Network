package ma.enset.neuralnetwork.strategy;

/**
 * Identity activation function: f(x) = x.
 * Typically used for input layers or linear regression outputs.
 */
public class IdentityActivation implements ActivationFunction {

    @Override
    public double activate(double x) {
        if (Double.isNaN(x)) {
            throw new IllegalArgumentException("Cannot activate NaN value");
        }
        return x;
    }

    @Override
    public String getName() {
        return "Identity";
    }

    @Override
    public String toString() {
        return getName();
    }
}
