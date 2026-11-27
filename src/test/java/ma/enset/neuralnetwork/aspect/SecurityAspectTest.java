package ma.enset.neuralnetwork.aspect;

import ma.enset.neuralnetwork.builder.NeuralNetworkBuilder;
import ma.enset.neuralnetwork.domain.NeuralNetwork;
import ma.enset.neuralnetwork.security.Role;
import ma.enset.neuralnetwork.security.SecurityContext;
import ma.enset.neuralnetwork.security.UnauthorizedAccessException;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Test;

import static org.assertj.core.api.Assertions.*;

@DisplayName("Tests de l'Aspect de Sécurité (SecurityAspect / AOP)")
class SecurityAspectTest {

    private NeuralNetwork network;

    @BeforeEach
    void setUp() {
        SecurityContext.clear();
        SecurityAspect.resetCounters();
        network = NeuralNetworkBuilder.buildReference352(42L);
    }

    @Test
    @DisplayName("L'accès anonyme (sans principal dans le SecurityContext) est strictement refusé")
    void testAnonymousAccessDenied() {
        SecurityContext.clear();

        assertThatThrownBy(() -> network.predict(new double[]{0.5, 0.5, 0.5}))
                .isInstanceOf(UnauthorizedAccessException.class)
                .hasMessageContaining("Unauthenticated");
    }

    @Test
    @DisplayName("Un utilisateur avec le rôle USER ne peut pas exécuter l'entraînement (réservé à TRAINER ou ADMIN)")
    void testUserCannotTrain() {
        try (var ignored = SecurityContext.runAs("alice_user", Role.USER)) {
            assertThatThrownBy(() -> network.train())
                    .isInstanceOf(UnauthorizedAccessException.class)
                    .hasMessageContaining("alice_user")
                    .hasMessageContaining("TRAINER");
        }
    }

    @Test
    @DisplayName("Un utilisateur avec le rôle TRAINER est autorisé à exécuter l'entraînement")
    void testTrainerCanTrain() {
        try (var ignored = SecurityContext.runAs("bob_trainer", Role.TRAINER)) {
            assertThatCode(() -> network.train()).doesNotThrowAnyException();
        }
        assertThat(network.getCurrentState().getStateName()).isEqualTo("Trained");
    }

    @Test
    @DisplayName("Un utilisateur avec le rôle USER est autorisé à exécuter la prédiction sur un réseau entraîné")
    void testUserCanPredictOnTrainedNetwork() {
        // 1. Train under TRAINER
        try (var ignored = SecurityContext.runAs("bob_trainer", Role.TRAINER)) {
            network.train();
        }

        // 2. Predict under USER
        try (var ignored = SecurityContext.runAs("alice_user", Role.USER)) {
            double[] out = network.predict(new double[]{0.1, 0.2, 0.3});
            assertThat(out).hasSize(2);
        }
    }

    @Test
    @DisplayName("Un administrateur (ADMIN) possède les pleins privilèges (train et predict)")
    void testAdminHasFullPrivileges() {
        try (var ignored = SecurityContext.runAs("super_admin", Role.ADMIN)) {
            assertThatCode(() -> network.train()).doesNotThrowAnyException();
            double[] out = network.predict(new double[]{0.3, 0.6, 0.9});
            assertThat(out).hasSize(2);
        }
    }
}
