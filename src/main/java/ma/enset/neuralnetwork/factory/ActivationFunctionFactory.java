package ma.enset.neuralnetwork.factory;

import ma.enset.neuralnetwork.adapter.LegacyActivationAdapter;
import ma.enset.neuralnetwork.adapter.LegacySigmoid;
import ma.enset.neuralnetwork.strategy.ActivationFunction;
import ma.enset.neuralnetwork.strategy.IdentityActivation;
import ma.enset.neuralnetwork.strategy.ReLUActivation;
import ma.enset.neuralnetwork.strategy.SigmoidActivation;

import java.util.EnumMap;
import java.util.Map;
import java.util.Objects;

/**
 * Factory pattern (GoF) providing centralized construction and retrieval of
 * {@link ActivationFunction} strategy instances.
 */
public final class ActivationFunctionFactory {

    private static final Map<ActivationType, ActivationFunction> REGISTRY = new EnumMap<>(ActivationType.class);

    static {
        REGISTRY.put(ActivationType.SIGMOID, new SigmoidActivation());
        REGISTRY.put(ActivationType.IDENTITY, new IdentityActivation());
        REGISTRY.put(ActivationType.RELU, new ReLUActivation());
        REGISTRY.put(ActivationType.LEGACY_ADAPTED, new LegacyActivationAdapter(new LegacySigmoid()));
    }

    private ActivationFunctionFactory() {
    }

    /**
     * Retrieves the activation function strategy corresponding to the specified type.
     *
     * @param type the activation type
     * @return the activation strategy
     */
    public static ActivationFunction get(ActivationType type) {
        Objects.requireNonNull(type, "ActivationType cannot be null");
        ActivationFunction fn = REGISTRY.get(type);
        if (fn == null) {
            throw new IllegalArgumentException("Unknown activation type: " + type);
        }
        return fn;
    }

    /**
     * Resolves an activation function strategy by string name (case-insensitive).
     *
     * @param typeName name of the activation function
     * @return the activation strategy
     */
    public static ActivationFunction get(String typeName) {
        Objects.requireNonNull(typeName, "typeName cannot be null");
        String normalized = typeName.trim().toUpperCase().replace("-", "_");
        try {
            ActivationType type = ActivationType.valueOf(normalized);
            return get(type);
        } catch (IllegalArgumentException e) {
            // Also support common aliases
            return switch (normalized) {
                case "SIGMOIDE", "LOGISTIC" -> get(ActivationType.SIGMOID);
                case "LINEAR", "ID" -> get(ActivationType.IDENTITY);
                case "RECTIFIED_LINEAR" -> get(ActivationType.RELU);
                case "LEGACY", "ADAPTER" -> get(ActivationType.LEGACY_ADAPTED);
                default -> throw new IllegalArgumentException("No activation function registered for name: " + typeName);
            };
        }
    }
}
