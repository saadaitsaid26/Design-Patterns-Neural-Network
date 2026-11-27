package ma.enset.neuralnetwork.domain;

import ma.enset.neuralnetwork.builder.NeuralNetworkBuilder;
import ma.enset.neuralnetwork.security.Role;
import ma.enset.neuralnetwork.security.SecurityContext;
import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Test;

import static org.assertj.core.api.Assertions.*;

@DisplayName("Tests de la Topologie de Référence 3-5-2 (Figure 11.1)")
class ReferenceTopology352Test {

    @Test
    @DisplayName("Validation structurelle : 3 couches, 10 neurones, 25 connexions")
    void testStructuralDimensions() {
        NeuralNetwork network = NeuralNetworkBuilder.buildReference352(42L);

        // 3 layers
        assertThat(network.getLayers()).hasSize(3);

        // Layers breakdown
        assertThat(network.getLayers().get(0).size()).isEqualTo(3);
        assertThat(network.getLayers().get(1).size()).isEqualTo(5);
        assertThat(network.getLayers().get(2).size()).isEqualTo(2);

        // Total 10 neurons
        assertThat(network.getNeuronCount()).isEqualTo(10);

        // 3x5 = 15 incoming to hidden, 5x2 = 10 incoming to output => 25 connections
        assertThat(network.getConnectionCount()).isEqualTo(25);

        // Check neuron IDs conform to Figure 11.1
        assertThat(network.getLayers().get(0).getNeurons())
                .extracting(Neuron::getId)
                .containsExactly("01", "02", "03");

        assertThat(network.getLayers().get(1).getNeurons())
                .extracting(Neuron::getId)
                .containsExactly("11", "12", "13", "14", "15");

        assertThat(network.getLayers().get(2).getNeurons())
                .extracting(Neuron::getId)
                .containsExactly("31", "32");
    }

    @Test
    @DisplayName("Validation numérique exacte par calcul manuel avec poids constants W = 0.5")
    void testExactNumericalPredictionCalculation() {
        // Build 3-5-2 with constant weights W = 0.5
        NeuralNetwork network = NeuralNetworkBuilder.buildReference352Constant(0.5);

        try (var ignored = SecurityContext.runAs("trainer", Role.TRAINER)) {
            network.train();
        }

        double[] input = {1.0, 1.0, 1.0};
        double[] output;

        try (var ignored = SecurityContext.runAs("user", Role.USER)) {
            output = network.predict(input);
        }

        // --- THEORETICAL HAND CALCULATION ---
        // Hidden Layer (5 neurons):
        // Each receives 3 inputs of value 1.0 through connections of weight 0.5:
        // S_hidden = 3 * (1.0 * 0.5) = 1.5
        // h = sigmoid(1.5) = 1 / (1 + exp(-1.5))
        double expectedHiddenActivation = 1.0 / (1.0 + Math.exp(-1.5));
        assertThat(expectedHiddenActivation).isCloseTo(0.8175744761936437, within(1e-12));

        // Output Layer (2 neurons):
        // Each receives 5 inputs of value h through connections of weight 0.5:
        // S_output = 5 * (h * 0.5) = 2.5 * h
        double expectedOutputSum = 2.5 * expectedHiddenActivation;
        // y = sigmoid(S_output) = 1 / (1 + exp(-S_output))
        double expectedOutputActivation = 1.0 / (1.0 + Math.exp(-expectedOutputSum));
        assertThat(expectedOutputActivation).isCloseTo(0.8853334690896414, within(1e-12));

        // Output vector assertions
        assertThat(output).hasSize(2);
        assertThat(output[0]).isCloseTo(expectedOutputActivation, within(1e-9));
        assertThat(output[1]).isCloseTo(expectedOutputActivation, within(1e-9));
    }
}
