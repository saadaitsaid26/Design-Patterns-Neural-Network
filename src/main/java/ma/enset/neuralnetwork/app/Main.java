package ma.enset.neuralnetwork.app;

import ma.enset.neuralnetwork.builder.NeuralNetworkBuilder;
import ma.enset.neuralnetwork.decorator.LoggingLayerDecorator;
import ma.enset.neuralnetwork.decorator.NormalizationLayerDecorator;
import ma.enset.neuralnetwork.domain.NeuralNetwork;
import ma.enset.neuralnetwork.domain.Neuron;
import ma.enset.neuralnetwork.domain.layer.Layer;
import ma.enset.neuralnetwork.observer.DashboardObserver;
import ma.enset.neuralnetwork.security.Role;
import ma.enset.neuralnetwork.security.SecurityContext;
import ma.enset.neuralnetwork.security.UnauthorizedAccessException;
import ma.enset.neuralnetwork.strategy.SigmoidActivation;

import java.util.Arrays;

/**
 * Main application demonstrator executing the end-to-end workflow:
 * 1. Network topology construction (3-5-2 reference MLP from Figure 11.1)
 * 2. Decorator pattern: dynamic normalization + logging on the hidden layer
 * 3. Observer pattern dashboard integration
 * 4. Lifecycle transitions (Construction -> Training -> Trained)
 * 5. Forward propagation and prediction with per-neuron bias terms
 * 6. AspectJ AOP logging and security verification
 */
public class Main {

    public static void main(String[] args) {
        System.out.println("===============================================================================");
        System.out.println("  ENSET Mohammedia - GLSID - Master Mission: Design Patterns & Neural Network  ");
        System.out.println("  Author: Saad AIT SAIDOU-ALI | Academic Year: 2026-2027                       ");
        System.out.println("===============================================================================\n");

        // 1. BUILDER PATTERN: Constructing the 3-5-2 Reference Network
        System.out.println("--- 1. BUILDING 3-5-2 REFERENCE TOPOLOGY (FIGURE 11.1) ---");
        NeuralNetwork network = new NeuralNetworkBuilder("NN-3-5-2-REF")
                .addInputLayer(3)
                .addHiddenLayer(5, new SigmoidActivation())
                .addOutputLayer(2, new SigmoidActivation())
                .withDeterministicWeights(42L)
                .withDeterministicBiases(42L)
                .build();

        double minBias = network.getLayers().stream()
                .flatMap(layer -> layer.getNeurons().stream())
                .mapToDouble(Neuron::getBias)
                .min()
                .orElse(0.0);
        double maxBias = network.getLayers().stream()
                .flatMap(layer -> layer.getNeurons().stream())
                .mapToDouble(Neuron::getBias)
                .max()
                .orElse(0.0);

        System.out.printf("Network ID        : %s%n", network.getId());
        System.out.printf("Total Layers      : %d%n", network.getLayers().size());
        System.out.printf("Total Neurons     : %d (Expected: 10)%n", network.getNeuronCount());
        System.out.printf("Total Connections : %d (Expected: 25)%n", network.getConnectionCount());
        System.out.printf("Bias Range        : [%.4f, %.4f]%n", minBias, maxBias);
        System.out.printf("Initial State     : %s%n%n", network.getCurrentState().getStateName());

        // Detail layers and neuron IDs matching Figure 11.1
        for (Layer layer : network.getLayers()) {
            System.out.printf("  [%s] Size: %d neurons -> ", layer.getName(), layer.size());
            for (Neuron n : layer.getNeurons()) {
                System.out.printf("(%s, in=%d, out=%d) ", n.getId(), n.getIncomingConnections().size(), n.getOutgoingConnections().size());
            }
            System.out.println();
        }
        System.out.println();

        // 2. DECORATOR PATTERN: Dynamically attaching behaviour to the hidden layer
        System.out.println("--- 2. ATTACHING DYNAMIC LAYER DECORATORS ---");
        network.decorateLayer(1, layer -> new LoggingLayerDecorator(
                new NormalizationLayerDecorator(layer)
        ));
        System.out.println("Hidden layer decorated with normalization + output logging.");
        System.out.println("Decorator chain: LoggingLayerDecorator -> NormalizationLayerDecorator -> HiddenLayer\n");

        // 3. OBSERVER PATTERN: Registering Dashboard Observer
        System.out.println("--- 3. REGISTERING DASHBOARD OBSERVER ---");
        DashboardObserver dashboard = new DashboardObserver("ENSET-MONITORING-DASHBOARD");
        network.addObserver(dashboard);
        System.out.println("Dashboard observer successfully registered.\n");

        // 4. STATE & SECURITY: Training Workflow under TRAINER Role
        System.out.println("--- 4. EXECUTING TRAINING WORKFLOW (ROLE: TRAINER) ---");
        try (var ignored = SecurityContext.runAs("trainer_expert", Role.TRAINER)) {
            System.out.println("Current Principal: " + SecurityContext.getPrincipal());
            network.train();
        }
        System.out.printf("Current Network State after training: %s%n%n", network.getCurrentState().getStateName());

        // 5. PREDICTION: Forward Propagation under USER Role
        System.out.println("--- 5. EXECUTING PREDICTION (ROLE: USER) ---");
        double[] inputVector = {0.5, 0.8, 0.2};
        double[] outputVector;
        try (var ignored = SecurityContext.runAs("student_user", Role.USER)) {
            System.out.println("Current Principal: " + SecurityContext.getPrincipal());
            System.out.printf("Input Vector (X0, X1, X2)   : %s%n", Arrays.toString(inputVector));
            outputVector = network.predict(inputVector);
            System.out.printf("Output Vector (y0, y1)      : %s%n%n", Arrays.toString(outputVector));
        }

        // 6. SECURITY ASPECT: Testing Authorization Denials
        System.out.println("--- 6. TESTING SECURITY ENFORCEMENT & ACCESS CONTROL ---");

        // Scenario A: Anonymous access rejected
        System.out.println("Scenario A: Attempting prediction without authentication...");
        try {
            SecurityContext.clear();
            network.predict(inputVector);
            System.err.println("FAILED: Unauthorized call was not blocked!");
        } catch (UnauthorizedAccessException e) {
            System.out.printf("PASSED: Access correctly blocked by SecurityAspect: %s%n", e.getMessage());
        }

        // Scenario B: Insufficient role (USER trying to invoke TRAINER method)
        System.out.println("\nScenario B: User 'guest_alice' (role USER) trying to invoke train()...");
        try (var ignored = SecurityContext.runAs("guest_alice", Role.USER)) {
            network.train();
            System.err.println("FAILED: User with insufficient role was not blocked!");
        } catch (UnauthorizedAccessException e) {
            System.out.printf("PASSED: Access correctly blocked by SecurityAspect: %s%n", e.getMessage());
        }

        // 7. DASHBOARD EVENT HISTORY
        System.out.println("\n--- 7. DASHBOARD OBSERVER RECORDED NOTIFICATIONS ---");
        dashboard.getHistory().forEach(event -> System.out.println("  * " + event));

        System.out.println("\n===============================================================================");
        System.out.println("  DEMONSTRATION COMPLETED SUCCESSFULLY WITH ALL PATTERNS & AOP ACTIVE          ");
        System.out.println("===============================================================================");
    }
}
