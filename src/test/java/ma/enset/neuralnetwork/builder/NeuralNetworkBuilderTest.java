package ma.enset.neuralnetwork.builder;

import ma.enset.neuralnetwork.domain.NeuralNetwork;
import ma.enset.neuralnetwork.strategy.IdentityActivation;
import ma.enset.neuralnetwork.strategy.ReLUActivation;
import ma.enset.neuralnetwork.strategy.SigmoidActivation;
import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Test;

import static org.assertj.core.api.Assertions.*;

@DisplayName("Tests du Patron Builder - Construction Fluide de Réseaux")
class NeuralNetworkBuilderTest {

    @Test
    @DisplayName("Construction d'une architecture arbitraire 4-8-4-2")
    void testCustomTopology4842() {
        NeuralNetwork network = new NeuralNetworkBuilder("NN-4-8-4-2")
                .addInputLayer(4)
                .addHiddenLayer(8, new ReLUActivation())
                .addHiddenLayer(4, new SigmoidActivation())
                .addOutputLayer(2, new IdentityActivation())
                .withDeterministicWeights(123L)
                .build();

        assertThat(network.getLayers()).hasSize(4);
        // Neurons: 4 + 8 + 4 + 2 = 18
        assertThat(network.getNeuronCount()).isEqualTo(18);
        // Connections: 4*8 + 8*4 + 4*2 = 32 + 32 + 8 = 72
        assertThat(network.getConnectionCount()).isEqualTo(72);
    }

    @Test
    @DisplayName("Construction d'un petit réseau 2-4-1")
    void testCustomTopology241() {
        NeuralNetwork network = new NeuralNetworkBuilder("NN-2-4-1")
                .addInputLayer(2)
                .addHiddenLayer(4, new SigmoidActivation())
                .addOutputLayer(1, new SigmoidActivation())
                .withConstantWeights(0.4)
                .build();

        assertThat(network.getLayers()).hasSize(3);
        // Neurons: 2 + 4 + 1 = 7
        assertThat(network.getNeuronCount()).isEqualTo(7);
        // Connections: 2*4 + 4*1 = 8 + 4 = 12
        assertThat(network.getConnectionCount()).isEqualTo(12);
    }

    @Test
    @DisplayName("Rejet d'une topologie sans couche de sortie")
    void testMissingOutputLayerRejected() {
        NeuralNetworkBuilder builder = new NeuralNetworkBuilder("INVALID-NN")
                .addInputLayer(3)
                .addHiddenLayer(5, new SigmoidActivation());

        assertThatThrownBy(builder::build)
                .isInstanceOf(IllegalStateException.class)
                .hasMessageContaining("Output layer");
    }

    @Test
    @DisplayName("Rejet d'une taille de couche invalide <= 0")
    void testInvalidLayerSizeRejected() {
        NeuralNetworkBuilder builder = new NeuralNetworkBuilder("INVALID-NN");

        assertThatThrownBy(() -> builder.addInputLayer(0))
                .isInstanceOf(IllegalArgumentException.class);

        builder.addInputLayer(3);

        assertThatThrownBy(() -> builder.addHiddenLayer(-2, new SigmoidActivation()))
                .isInstanceOf(IllegalArgumentException.class);
    }
}
