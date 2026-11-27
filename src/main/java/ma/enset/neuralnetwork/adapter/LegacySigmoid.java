package ma.enset.neuralnetwork.adapter;

/**
 * Concrete legacy implementation of an activation function.
 * Represents an older library component that must be integrated without changing its source code.
 */
public class LegacySigmoid implements LegacyActivation {

    @Override
    public double computeLegacyOutput(double rawNetInput) {
        if (Double.isNaN(rawNetInput)) {
            throw new IllegalArgumentException("Legacy input is NaN");
        }
        return 1.0 / (1.0 + Math.exp(-rawNetInput));
    }

    @Override
    public String getLegacyFormula() {
        return "LegacyFormula: 1 / (1 + exp(-x))";
    }
}
