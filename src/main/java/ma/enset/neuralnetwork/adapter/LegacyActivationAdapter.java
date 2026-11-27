package ma.enset.neuralnetwork.adapter;

import ma.enset.neuralnetwork.strategy.ActivationFunction;

import java.util.Objects;

/**
 * Adapter that converts a {@link LegacyActivation} (Adaptee) to the modern
 * {@link ActivationFunction} (Target) interface in accordance with the GoF Adapter Pattern.
 *
 * <p>Neurons consume this adapter transparently without knowing that a legacy
 * implementation is performing the underlying computation.
 */
public class LegacyActivationAdapter implements ActivationFunction {

    private final LegacyActivation legacyActivation;

    /**
     * Constructs an adapter wrapping the legacy activation function.
     *
     * @param legacyActivation the legacy adaptee instance (cannot be null)
     */
    public LegacyActivationAdapter(LegacyActivation legacyActivation) {
        this.legacyActivation = Objects.requireNonNull(legacyActivation, "LegacyActivation cannot be null");
    }

    @Override
    public double activate(double x) {
        return legacyActivation.computeLegacyOutput(x);
    }

    @Override
    public String getName() {
        return "Adapter(" + legacyActivation.getClass().getSimpleName() + ")";
    }

    /**
     * Returns the underlying wrapped legacy instance.
     *
     * @return the legacy adaptee
     */
    public LegacyActivation getLegacyActivation() {
        return legacyActivation;
    }

    @Override
    public String toString() {
        return getName();
    }
}
