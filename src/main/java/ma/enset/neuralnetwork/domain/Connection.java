package ma.enset.neuralnetwork.domain;

import java.util.Objects;

/**
 * Directed weighted connection between a source neuron and a destination neuron.
 * In accordance with the domain specification, the weight W must be a real number
 * in the closed interval [0.0, 1.0].
 */
public class Connection {

    private final Neuron source;
    private final Neuron destination;
    private double weight;

    /**
     * Constructs a connection with validation of the weight constraint.
     *
     * @param source source neuron
     * @param destination destination neuron
     * @param weight real number in [0.0, 1.0]
     * @throws IllegalArgumentException if weight is outside [0.0, 1.0] or NaN
     */
    public Connection(Neuron source, Neuron destination, double weight) {
        this.source = Objects.requireNonNull(source, "Source neuron cannot be null");
        this.destination = Objects.requireNonNull(destination, "Destination neuron cannot be null");
        validateWeight(weight);
        this.weight = weight;
    }

    private static void validateWeight(double w) {
        if (Double.isNaN(w)) {
            throw new IllegalArgumentException("Connection weight cannot be NaN");
        }
        if (w < 0.0 || w > 1.0) {
            throw new IllegalArgumentException(
                    String.format("Connection weight W must satisfy 0 <= W <= 1, received: %f", w)
            );
        }
    }

    public Neuron getSource() {
        return source;
    }

    public Neuron getDestination() {
        return destination;
    }

    public double getWeight() {
        return weight;
    }

    public void setWeight(double weight) {
        validateWeight(weight);
        this.weight = weight;
    }

    @Override
    public String toString() {
        return String.format("Connection(%s -> %s, W=%.4f)", source.getId(), destination.getId(), weight);
    }
}
