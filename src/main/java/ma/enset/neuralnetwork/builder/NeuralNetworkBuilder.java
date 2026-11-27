package ma.enset.neuralnetwork.builder;

import ma.enset.neuralnetwork.domain.Connection;
import ma.enset.neuralnetwork.domain.NeuralNetwork;
import ma.enset.neuralnetwork.domain.Neuron;
import ma.enset.neuralnetwork.domain.layer.HiddenLayer;
import ma.enset.neuralnetwork.domain.layer.InputLayer;
import ma.enset.neuralnetwork.domain.layer.Layer;
import ma.enset.neuralnetwork.domain.layer.OutputLayer;
import ma.enset.neuralnetwork.strategy.ActivationFunction;
import ma.enset.neuralnetwork.strategy.IdentityActivation;
import ma.enset.neuralnetwork.strategy.SigmoidActivation;
import ma.enset.neuralnetwork.strategy.VectorActivationFunction;

import java.util.ArrayList;
import java.util.List;
import java.util.Objects;
import java.util.Random;

/**
 * Builder pattern (GoF) for constructing fully connected feed-forward neural networks.
 * Provides a fluent API with validation before building, deterministic weight initialization,
 * and support for custom or reference topologies (such as the 3-5-2 architecture).
 */
public class NeuralNetworkBuilder {

    private final String networkId;
    private final List<LayerConfig> layerConfigs = new ArrayList<>();
    private WeightStrategy weightStrategy = new DeterministicRandomWeightStrategy(42L);
    private BiasStrategy biasStrategy = new ZeroBiasStrategy();

    public NeuralNetworkBuilder(String networkId) {
        this.networkId = Objects.requireNonNull(networkId, "networkId cannot be null");
    }

    public NeuralNetworkBuilder() {
        this("NeuralNetwork-" + System.currentTimeMillis());
    }

    /**
     * Adds an input layer with the specified number of neurons.
     *
     * @param size number of input neurons (>= 1)
     * @return builder instance
     */
    public NeuralNetworkBuilder addInputLayer(int size) {
        if (size <= 0) {
            throw new IllegalArgumentException("Input layer size must be >= 1");
        }
        if (!layerConfigs.isEmpty()) {
            throw new IllegalStateException("Input layer must be the first layer added");
        }
        layerConfigs.add(new LayerConfig(LayerType.INPUT, size, new IdentityActivation(), null, "Input Layer"));
        return this;
    }

    /**
     * Adds a hidden layer with the specified number of neurons and activation strategy.
     *
     * @param size number of hidden neurons (>= 1)
     * @param activationFunction activation strategy
     * @return builder instance
     */
    public NeuralNetworkBuilder addHiddenLayer(int size, ActivationFunction activationFunction) {
        if (size <= 0) {
            throw new IllegalArgumentException("Hidden layer size must be >= 1");
        }
        if (layerConfigs.isEmpty() || layerConfigs.get(0).type() != LayerType.INPUT) {
            throw new IllegalStateException("An Input layer must be configured before hidden layers");
        }
        int hiddenIndex = (int) layerConfigs.stream().filter(c -> c.type() == LayerType.HIDDEN).count() + 1;
        layerConfigs.add(new LayerConfig(
                LayerType.HIDDEN,
                size,
                Objects.requireNonNull(activationFunction, "ActivationFunction cannot be null"),
                null,
                "Hidden Layer " + hiddenIndex
        ));
        return this;
    }

    /**
     * Adds an output layer with the specified number of neurons and scalar activation strategy.
     *
     * @param size number of output neurons (>= 1)
     * @param activationFunction scalar activation strategy
     * @return builder instance
     */
    public NeuralNetworkBuilder addOutputLayer(int size, ActivationFunction activationFunction) {
        return addOutputLayer(size, activationFunction, null);
    }

    /**
     * Adds an output layer with scalar activation and optional vector normalization (e.g. SoftMax).
     *
     * @param size number of output neurons (>= 1)
     * @param activationFunction scalar activation strategy
     * @param vectorFunction vector normalization strategy (nullable)
     * @return builder instance
     */
    public NeuralNetworkBuilder addOutputLayer(int size, ActivationFunction activationFunction, VectorActivationFunction vectorFunction) {
        if (size <= 0) {
            throw new IllegalArgumentException("Output layer size must be >= 1");
        }
        if (layerConfigs.isEmpty()) {
            throw new IllegalStateException("Input layer must be configured before output layer");
        }
        layerConfigs.add(new LayerConfig(
                LayerType.OUTPUT,
                size,
                Objects.requireNonNull(activationFunction, "ActivationFunction cannot be null"),
                vectorFunction,
                "Output Layer"
        ));
        return this;
    }

    /**
     * Configures deterministic pseudo-random weight initialization with a fixed seed.
     *
     * @param seed random seed
     * @return builder instance
     */
    public NeuralNetworkBuilder withDeterministicWeights(long seed) {
        this.weightStrategy = new DeterministicRandomWeightStrategy(seed);
        return this;
    }

    /**
     * Configures deterministic pseudo-random bias initialization with a fixed seed.
     * Bias values are drawn from [-1.0, 1.0].
     *
     * @param seed random seed
     * @return builder instance
     */
    public NeuralNetworkBuilder withDeterministicBiases(long seed) {
        this.biasStrategy = new DeterministicRandomBiasStrategy(seed);
        return this;
    }

    /**
     * Configures the same constant bias for every neuron.
     *
     * @param bias finite bias value
     * @return builder instance
     */
    public NeuralNetworkBuilder withConstantBias(double bias) {
        this.biasStrategy = new ConstantBiasStrategy(bias);
        return this;
    }

    /**
     * Resets bias initialization to zero (the default).
     *
     * @return builder instance
     */
    public NeuralNetworkBuilder withZeroBiases() {
        this.biasStrategy = new ZeroBiasStrategy();
        return this;
    }

    /**
     * Configures constant weights across all connections.
     *
     * @param weight constant weight in [0.0, 1.0]
     * @return builder instance
     */
    public NeuralNetworkBuilder withConstantWeights(double weight) {
        if (weight < 0.0 || weight > 1.0) {
            throw new IllegalArgumentException("Weight must be between 0.0 and 1.0");
        }
        this.weightStrategy = new ConstantWeightStrategy(weight);
        return this;
    }

    /**
     * Configures explicit weight matrices between consecutive layers.
     *
     * @param matrices list of weight matrices W[layer][src][dst]
     * @return builder instance
     */
    public NeuralNetworkBuilder withExplicitWeightMatrices(List<double[][]> matrices) {
        this.weightStrategy = new ExplicitWeightStrategy(matrices);
        return this;
    }

    /**
     * Builds and validates the complete neural network.
     *
     * @return fully initialized NeuralNetwork instance
     */
    public NeuralNetwork build() {
        validateTopology();

        NeuralNetwork network = new NeuralNetwork(networkId);
        List<Layer> createdLayers = new ArrayList<>();

        // 1. Create layers and neurons
        for (int layerIdx = 0; layerIdx < layerConfigs.size(); layerIdx++) {
            LayerConfig config = layerConfigs.get(layerIdx);
            Layer layer = switch (config.type()) {
                case INPUT -> new InputLayer(config.name());
                case HIDDEN -> new HiddenLayer(config.name());
                case OUTPUT -> new OutputLayer(config.name(), config.vectorFunction());
            };

            // Figure 11.1 labelling convention:
            // Input layer: 01, 02, 03
            // Hidden layer: 11, 12, 13, 14, 15
            // Output layer: 31, 32
            int prefix = (config.type() == LayerType.OUTPUT && layerIdx == 2) ? 3 : layerIdx;

            for (int neuronIdx = 1; neuronIdx <= config.size(); neuronIdx++) {
                String neuronId = String.format("%d%d", prefix, neuronIdx);
                Neuron neuron = new Neuron(neuronId, config.activationFunction());
                neuron.setBias(biasStrategy.getBias(layerIdx, neuronIdx - 1));
                layer.addNeuron(neuron);
            }

            network.addLayer(layer);
            createdLayers.add(layer);
        }

        // 2. Establish fully connected forward connections between consecutive layers
        for (int i = 0; i < createdLayers.size() - 1; i++) {
            Layer srcLayer = createdLayers.get(i);
            Layer dstLayer = createdLayers.get(i + 1);

            for (int s = 0; s < srcLayer.size(); s++) {
                Neuron srcNeuron = srcLayer.getNeurons().get(s);
                for (int d = 0; d < dstLayer.size(); d++) {
                    Neuron dstNeuron = dstLayer.getNeurons().get(d);
                    double weight = weightStrategy.getWeight(i, s, d, srcLayer.size(), dstLayer.size());
                    Connection conn = new Connection(srcNeuron, dstNeuron, weight);
                    srcNeuron.addOutgoingConnection(conn);
                    dstNeuron.addIncomingConnection(conn);
                }
            }
        }

        return network;
    }

    private void validateTopology() {
        if (layerConfigs.size() < 2) {
            throw new IllegalStateException("A neural network requires at least an Input layer and an Output layer");
        }
        if (layerConfigs.get(0).type() != LayerType.INPUT) {
            throw new IllegalStateException("The first layer must be an Input layer");
        }
        if (layerConfigs.get(layerConfigs.size() - 1).type() != LayerType.OUTPUT) {
            throw new IllegalStateException("The last layer must be an Output layer");
        }
        long inputCount = layerConfigs.stream().filter(c -> c.type() == LayerType.INPUT).count();
        if (inputCount != 1) {
            throw new IllegalStateException("A network must have exactly one Input layer");
        }
        long outputCount = layerConfigs.stream().filter(c -> c.type() == LayerType.OUTPUT).count();
        if (outputCount != 1) {
            throw new IllegalStateException("A network must have exactly one Output layer");
        }
    }

    /**
     * Pre-configured factory method for the reference 3-5-2 architecture from Figure 11.1.
     *
     * @param seed random seed for deterministic connection weights
     * @return configured NeuralNetwork
     */
    public static NeuralNetwork buildReference352(long seed) {
        return new NeuralNetworkBuilder("NN-3-5-2-REFERENCE")
                .addInputLayer(3)
                .addHiddenLayer(5, new SigmoidActivation())
                .addOutputLayer(2, new SigmoidActivation())
                .withDeterministicWeights(seed)
                .withDeterministicBiases(seed)
                .build();
    }

    /**
     * Pre-configured reference 3-5-2 architecture with constant weights (e.g. 0.5) for exact hand verification.
     *
     * @param weight constant connection weight in [0.0, 1.0]
     * @return configured NeuralNetwork
     */
    public static NeuralNetwork buildReference352Constant(double weight) {
        return new NeuralNetworkBuilder("NN-3-5-2-CONSTANT")
                .addInputLayer(3)
                .addHiddenLayer(5, new SigmoidActivation())
                .addOutputLayer(2, new SigmoidActivation())
                .withConstantWeights(weight)
                .withZeroBiases()
                .build();
    }

    private enum LayerType {
        INPUT,
        HIDDEN,
        OUTPUT
    }

    private record LayerConfig(
            LayerType type,
            int size,
            ActivationFunction activationFunction,
            VectorActivationFunction vectorFunction,
            String name
    ) {}

    public interface BiasStrategy {
        double getBias(int layerIndex, int neuronIndex);
    }

    public interface WeightStrategy {
        double getWeight(int layerIndex, int srcNeuronIndex, int dstNeuronIndex, int srcLayerSize, int dstLayerSize);
    }

    private static class ZeroBiasStrategy implements BiasStrategy {
        @Override
        public double getBias(int layerIndex, int neuronIndex) {
            return 0.0;
        }
    }

    private static class ConstantBiasStrategy implements BiasStrategy {
        private final double bias;

        public ConstantBiasStrategy(double bias) {
            if (Double.isNaN(bias) || Double.isInfinite(bias)) {
                throw new IllegalArgumentException("Bias must be a finite number");
            }
            this.bias = bias;
        }

        @Override
        public double getBias(int layerIndex, int neuronIndex) {
            return bias;
        }
    }

    private static class DeterministicRandomBiasStrategy implements BiasStrategy {
        private final Random random;

        public DeterministicRandomBiasStrategy(long seed) {
            this.random = new Random(seed);
        }

        @Override
        public double getBias(int layerIndex, int neuronIndex) {
            // Uniform value in [-1.0, 1.0], bounded to 4 decimal places
            double b = (random.nextDouble() * 2.0) - 1.0;
            return Math.round(b * 10000.0) / 10000.0;
        }
    }

    private static class DeterministicRandomWeightStrategy implements WeightStrategy {
        private final Random random;

        public DeterministicRandomWeightStrategy(long seed) {
            this.random = new Random(seed);
        }

        @Override
        public double getWeight(int layerIndex, int srcNeuronIndex, int dstNeuronIndex, int srcLayerSize, int dstLayerSize) {
            // Next double in [0.0, 1.0)
            double w = random.nextDouble();
            // Bound to 4 decimal places for clean logs and reproducibility
            return Math.round(w * 10000.0) / 10000.0;
        }
    }

    private static class ConstantWeightStrategy implements WeightStrategy {
        private final double weight;

        public ConstantWeightStrategy(double weight) {
            this.weight = weight;
        }

        @Override
        public double getWeight(int layerIndex, int srcNeuronIndex, int dstNeuronIndex, int srcLayerSize, int dstLayerSize) {
            return weight;
        }
    }

    private static class ExplicitWeightStrategy implements WeightStrategy {
        private final List<double[][]> matrices;

        public ExplicitWeightStrategy(List<double[][]> matrices) {
            this.matrices = matrices;
        }

        @Override
        public double getWeight(int layerIndex, int srcNeuronIndex, int dstNeuronIndex, int srcLayerSize, int dstLayerSize) {
            if (layerIndex >= matrices.size()) {
                return 0.5;
            }
            double[][] mat = matrices.get(layerIndex);
            return mat[srcNeuronIndex][dstNeuronIndex];
        }
    }
}
