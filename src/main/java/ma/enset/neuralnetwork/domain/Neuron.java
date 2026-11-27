package ma.enset.neuralnetwork.domain;

import ma.enset.neuralnetwork.strategy.ActivationFunction;
import ma.enset.neuralnetwork.strategy.IdentityActivation;

import java.util.ArrayList;
import java.util.Collections;
import java.util.List;
import java.util.Objects;

/**
 * Represents an artificial neuron (Perceptron unit).
 *
 * <p>Each neuron:
 * <ul>
 *   <li>Possesses a unique identifier</li>
 *   <li>Holds an interchangeable {@link ActivationFunction} (Strategy Pattern)</li>
 *   <li>Maintains incoming connections from the previous layer</li>
 *   <li>Maintains outgoing connections to the next layer</li>
 *   <li>Owns a bias term b added to the weighted sum</li>
 *   <li>Computes S = sum(Xi * Wi) + b and output = f(S)</li>
 * </ul>
 */
public class Neuron {

    private final String id;
    private ActivationFunction activationFunction;
    private double value;
    private double bias;
    private final List<Connection> incomingConnections = new ArrayList<>();
    private final List<Connection> outgoingConnections = new ArrayList<>();

    public Neuron(String id, ActivationFunction activationFunction) {
        this(id, activationFunction, 0.0);
    }

    public Neuron(String id, ActivationFunction activationFunction, double bias) {
        this.id = Objects.requireNonNull(id, "Neuron id cannot be null");
        if (id.isBlank()) {
            throw new IllegalArgumentException("Neuron id cannot be blank");
        }
        this.activationFunction = Objects.requireNonNull(activationFunction, "ActivationFunction cannot be null");
        this.value = 0.0;
        this.bias = validateBias(bias);
    }

    public Neuron(String id) {
        this(id, new IdentityActivation());
    }

    /**
     * Calculates the pre-activation sum S = sum(Xi * Wi) + b over all incoming connections.
     *
     * @return the biased weighted sum S
     */
    public double computeWeightedSum() {
        double sum = 0.0;
        for (Connection c : incomingConnections) {
            double xi = c.getSource().getValue();
            double wi = c.getWeight();
            sum += xi * wi;
        }
        return sum + bias;
    }

    /**
     * Activates the neuron: computes S = sum(Xi * Wi) + b and sets current value to f(S).
     */
    public void activate() {
        double s = computeWeightedSum();
        this.value = activationFunction.activate(s);
    }

    public void addIncomingConnection(Connection connection) {
        Objects.requireNonNull(connection, "Connection cannot be null");
        if (!incomingConnections.contains(connection)) {
            incomingConnections.add(connection);
        }
    }

    public void addOutgoingConnection(Connection connection) {
        Objects.requireNonNull(connection, "Connection cannot be null");
        if (!outgoingConnections.contains(connection)) {
            outgoingConnections.add(connection);
        }
    }

    public String getId() {
        return id;
    }

    public double getValue() {
        return value;
    }

    public void setValue(double value) {
        if (Double.isNaN(value)) {
            throw new IllegalArgumentException("Neuron value cannot be NaN");
        }
        this.value = value;
    }

    public double getBias() {
        return bias;
    }

    public void setBias(double bias) {
        this.bias = validateBias(bias);
    }

    /**
     * Adjusts the bias by the given delta. Training algorithms that update connection
     * weights should call this method with the corresponding bias gradient step.
     *
     * @param delta bias increment (may be negative)
     */
    public void updateBias(double delta) {
        setBias(this.bias + delta);
    }

    public ActivationFunction getActivationFunction() {
        return activationFunction;
    }

    public void setActivationFunction(ActivationFunction activationFunction) {
        this.activationFunction = Objects.requireNonNull(activationFunction, "ActivationFunction cannot be null");
    }

    public List<Connection> getIncomingConnections() {
        return Collections.unmodifiableList(incomingConnections);
    }

    public List<Connection> getOutgoingConnections() {
        return Collections.unmodifiableList(outgoingConnections);
    }

    private static double validateBias(double bias) {
        if (Double.isNaN(bias) || Double.isInfinite(bias)) {
            throw new IllegalArgumentException("Neuron bias must be a finite number");
        }
        return bias;
    }

    @Override
    public String toString() {
        return String.format("Neuron[id='%s', val=%.4f, bias=%.4f, act=%s, in=%d, out=%d]",
                id, value, bias, activationFunction.getName(), incomingConnections.size(), outgoingConnections.size());
    }
}
