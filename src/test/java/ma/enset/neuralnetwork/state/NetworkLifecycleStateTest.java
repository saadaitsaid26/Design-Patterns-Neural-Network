package ma.enset.neuralnetwork.state;

import ma.enset.neuralnetwork.builder.NeuralNetworkBuilder;
import ma.enset.neuralnetwork.domain.NeuralNetwork;
import ma.enset.neuralnetwork.security.Role;
import ma.enset.neuralnetwork.security.SecurityContext;
import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Test;

import static org.assertj.core.api.Assertions.*;

@DisplayName("Tests du Patron State - Cycle de Vie du Réseau")
class NetworkLifecycleStateTest {

    @Test
    @DisplayName("L'état initial du réseau est strictement Construction")
    void testInitialStateIsConstruction() {
        NeuralNetwork network = NeuralNetworkBuilder.buildReference352(42L);
        assertThat(network.getCurrentState()).isInstanceOf(ConstructionState.class);
        assertThat(network.getCurrentState().getStateName()).isEqualTo("Construction");
    }

    @Test
    @DisplayName("predict() est rejeté dans l'état Construction")
    void testPredictRejectedInConstruction() {
        NeuralNetwork network = NeuralNetworkBuilder.buildReference352(42L);

        try (var ignored = SecurityContext.runAs("tester", Role.ADMIN)) {
            assertThatThrownBy(() -> network.predict(new double[]{0.5, 0.5, 0.5}))
                    .isInstanceOf(IllegalStateException.class)
                    .hasMessageContaining("Construction");
        }
    }

    @Test
    @DisplayName("train() fait passer le réseau de Construction à Training puis Trained")
    void testTrainLifecycleProgression() {
        NeuralNetwork network = NeuralNetworkBuilder.buildReference352(42L);

        try (var ignored = SecurityContext.runAs("trainer", Role.TRAINER)) {
            network.train();
        }

        assertThat(network.getCurrentState()).isInstanceOf(TrainedState.class);
        assertThat(network.getCurrentState().getStateName()).isEqualTo("Trained");
    }

    @Test
    @DisplayName("predict() est autorisé une fois le réseau dans l'état Trained")
    void testPredictAllowedInTrained() {
        NeuralNetwork network = NeuralNetworkBuilder.buildReference352(42L);

        try (var ignored = SecurityContext.runAs("admin", Role.ADMIN)) {
            network.train();
            double[] output = network.predict(new double[]{0.1, 0.2, 0.3});
            assertThat(output).isNotNull().hasSize(2);
        }
    }

    @Test
    @DisplayName("Le ré-entraînement d'un réseau déjà entraîné est supporté (Trained -> Training -> Trained)")
    void testRetrainingSupported() {
        NeuralNetwork network = NeuralNetworkBuilder.buildReference352(42L);

        try (var ignored = SecurityContext.runAs("trainer", Role.TRAINER)) {
            network.train();
            assertThat(network.getCurrentState()).isInstanceOf(TrainedState.class);

            // Re-train
            network.train();
            assertThat(network.getCurrentState()).isInstanceOf(TrainedState.class);
        }
    }

    @Test
    @DisplayName("Rejet des prédictions avec dimension d'entrée erronée")
    void testInvalidInputDimensionRejected() {
        NeuralNetwork network = NeuralNetworkBuilder.buildReference352(42L);

        try (var ignored = SecurityContext.runAs("admin", Role.ADMIN)) {
            network.train();
            // Input layer has size 3, passing array of 2
            assertThatThrownBy(() -> network.predict(new double[]{0.1, 0.2}))
                    .isInstanceOf(IllegalArgumentException.class)
                    .hasMessageContaining("expected 3 values, but received 2");
        }
    }
}
