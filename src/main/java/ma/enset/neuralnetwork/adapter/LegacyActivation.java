package ma.enset.neuralnetwork.adapter;

/**
 * Legacy interface from an older mathematical or neural network library.
 * This represents the Adaptee in the Adapter Design Pattern (GoF).
 * Its method signature (computeLegacyOutput) differs from the modern ActivationFunction interface.
 */
public interface LegacyActivation {

    /**
     * Computes the legacy output from a raw net input.
     *
     * @param rawNetInput the net input value
     * @return the legacy activation result
     */
    double computeLegacyOutput(double rawNetInput);

    /**
     * Returns legacy technical description.
     *
     * @return formula description
     */
    String getLegacyFormula();
}
