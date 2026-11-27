# Neural Network Modeling & Implementation in Java
## Object-Oriented Software Design Patterns (GoF) & Aspect-Oriented Programming (AspectJ)

---

## 1. Project Overview

This repository provides a complete, robust, and extensible object-oriented implementation of an **Artificial Neural Network (Multi-Layer Perceptron feed-forward)** in Java 17+.

The system demonstrates the practical application of classic **Gang of Four (GoF) Design Patterns** and **Aspect-Oriented Programming (AOP)** using AspectJ for cross-cutting technical concerns (logging and security).

---

## 2. Implemented Design Patterns

| Pattern | Architectural Role | Key Classes & Interfaces |
|---|---|---|
| **Strategy (GoF)** | Interchangeable scalar and vector activation functions without modifying the `Neuron` or `Layer` classes (Open/Closed Principle). | `ActivationFunction`, `SigmoidActivation`, `IdentityActivation`, `ReLUActivation`, `VectorActivationFunction`, `SoftmaxActivation` |
| **Adapter (GoF)** | Seamless integration of a legacy mathematical activation library without modifying its original source code. | `LegacyActivation` (Adaptee), `LegacySigmoid`, `LegacyActivationAdapter` (Adapter) |
| **Decorator (GoF)** | Dynamically attaches extra behaviour (output logging, dropout, layer normalization) to any layer at runtime without modifying its concrete class. | `LayerDecorator`, `LoggingLayerDecorator`, `DropoutLayerDecorator`, `NormalizationLayerDecorator` |
| **State (GoF)** | Encapsulation of the network lifecycle (`Construction` $\to$ `Training` $\to$ `Trained`). Rejects predictions prior to training and supports retraining. | `NetworkState`, `ConstructionState`, `TrainingState`, `TrainedState` |
| **Observer (GoF)** | Decoupled notification mechanism alerting dependent components (dashboards, monitoring services) on every state transition. | `NetworkObserver`, `NetworkStateChangedEvent`, `DashboardObserver` |
| **Builder (Creational)** | Safe, declarative, and validated construction of complex neural network topologies with deterministic weight and bias initialization. | `NeuralNetworkBuilder` |
| **Factory (Creational)** | Centralized lookup and instantiation of activation functions by type or case-insensitive string alias. | `ActivationFunctionFactory`, `ActivationType` |
| **AOP (AspectJ)** | Non-intrusive method execution logging with execution timing and Role-Based Access Control (RBAC) security enforcement. | `LoggingAspect`, `SecurityAspect`, `@RequiresRole`, `SecurityContext` |

---

## 3. Reference Architecture: 3-5-2 Topology

The system models and validates the classical feed-forward architecture:
- **Input Layer**: 3 neurons (`01`, `02`, `03`) receiving the input vector $X = [X_0, X_1, X_2]$.
- **Hidden Layer**: 5 neurons (`11`, `12`, `13`, `14`, `15`), each connected to the 3 input neurons ($3 \times 5 = 15$ connections).
- **Output Layer**: 2 neurons (`31`, `32`), each connected to the 5 hidden neurons ($5 \times 2 = 10$ connections), producing the output vector $Y = [y_0, y_1]$.
- **Totals**: Exactly **10 neurons** and **25 connections**.
- **Weight Invariant**: Every connection enforces the strict invariant $0.0 \le W \le 1.0$.
- **Bias Term**: Each neuron owns a bias $b$ and computes $S = \sum X_i W_i + b$ before applying its activation function. Biases are zero by default and can be initialized to a constant or pseudo-random deterministic values through the builder.

---

## 4. Technical Requirements

- **Java Development Kit (JDK)**: Java 17+ (tested with OpenJDK 17 and JDK 21).
- **Apache Maven**: Version 3.8+ (tested with Maven 3.9.15).
- **AspectJ Runtime & Weaver**: Version 1.9.22.
- **JUnit 5 / AssertJ**: JUnit Jupiter 5.10.2 & AssertJ 3.25.3.

---

## 5. Build and Execution Instructions

### 5.1 Compiling the Codebase
```powershell
mvn clean compile
```

### 5.2 Running the Full Automated Test Suite (50 Tests)
```powershell
mvn test
```

### 5.3 Packaging the Executable JAR
```powershell
mvn clean package
```

### 5.4 Running the Application with AspectJ Load-Time Weaving
On Windows (PowerShell):
```powershell
java -javaagent:$env:USERPROFILE\.m2\repository\org\aspectj\aspectjweaver\1.9.22\aspectjweaver-1.9.22.jar -cp target/classes ma.enset.neuralnetwork.app.Main
```

On Linux / macOS (Bash):
```bash
java -javaagent:~/.m2/repository/org/aspectj/aspectjweaver/1.9.22/aspectjweaver-1.9.22.jar -cp target/classes ma.enset.neuralnetwork.app.Main
```

---

## 6. Representative Console Execution Output

```text
===============================================================================
  Neural Network Modeling & Implementation - Java Design Patterns & AspectJ
===============================================================================

--- 1. BUILDING 3-5-2 REFERENCE TOPOLOGY (FIGURE 11.1) ---
Network ID        : NN-3-5-2-REF
Total Layers      : 3
Total Neurons     : 10 (Expected: 10)
Total Connections : 25 (Expected: 25)
Bias Range        : [-0.4485, 0.8067]
Initial State     : Construction

--- 2. ATTACHING DYNAMIC LAYER DECORATORS ---
Hidden layer decorated with normalization + output logging.
Decorator chain: LoggingLayerDecorator -> NormalizationLayerDecorator -> HiddenLayer

--- 3. REGISTERING DASHBOARD OBSERVER ---
Dashboard observer successfully registered.

--- 4. EXECUTING TRAINING WORKFLOW (ROLE: TRAINER) ---
Current Principal: AuthenticatedPrincipal[user='trainer_expert', roles=[TRAINER]]
[ENSET-MONITORING-DASHBOARD] >>> NOTIFICATION: Network 'NN-3-5-2-REF' transitioned [Construction -> Training] (Neurons: 10, Connections: 25)
[ENSET-MONITORING-DASHBOARD] >>> NOTIFICATION: Network 'NN-3-5-2-REF' transitioned [Training -> Trained] (Neurons: 10, Connections: 25)
Current Network State after training: Trained

--- 5. EXECUTING PREDICTION (ROLE: USER) ---
Current Principal: AuthenticatedPrincipal[user='student_user', roles=[USER]]
Input Vector (X0, X1, X2)   : [0.5, 0.8, 0.2]
[SECURITY][GRANTED] User 'student_user' authorized for 'NeuralNetwork.predict(..)'
[LOGGING][START] NeuralNetwork.predict(..)
[DECORATOR][LOG] Layer 'Hidden Layer 1' outputs: [11=0.091599, 12=0.711798, 13=1.369690, 14=-1.438501, 15=-0.734585]
[LOGGING][SUCCESS] NeuralNetwork.predict(..) - Duration: 10.768 ms
Output Vector (y0, y1)      : [0.5000196016152539, 0.7066647743000363]

--- 6. TESTING SECURITY ENFORCEMENT & ACCESS CONTROL ---
Scenario A: Attempting prediction without authentication...
[SECURITY][DENIED] Anonymous user attempted to invoke 'NeuralNetwork.predict(..)' requiring roles: [USER, ADMIN]
PASSED: Access correctly blocked by SecurityAspect.

Scenario B: User 'guest_alice' (role USER) trying to invoke train()...
[SECURITY][DENIED] User 'guest_alice' lacks required role for 'NeuralNetwork.train()'. Required: [TRAINER, ADMIN]
PASSED: Access correctly blocked by SecurityAspect.
```

---

## 7. Project Structure

```text
design-patterns-neural-network/
│
├── pom.xml                                   # Maven configuration with AspectJ & JUnit 5
├── README.md                                 # Project documentation
├── .gitignore                                # Exclusions (target/, IDE files, local assets)
│
├── src/
│   ├── main/
│   │   ├── java/ma/enset/neuralnetwork/
│   │   │   ├── domain/                       # Core model: NeuralNetwork, Neuron, Connection
│   │   │   │   └── layer/                    # Layer hierarchy: InputLayer, HiddenLayer, OutputLayer
│   │   │   ├── strategy/                     # Strategy pattern: ActivationFunction, Sigmoid, ReLU, Softmax
│   │   │   ├── adapter/                      # Adapter pattern: LegacyActivation, LegacyActivationAdapter
│   │   │   ├── decorator/                    # Decorator pattern: LayerDecorator, Logging, Dropout, Normalization
│   │   │   ├── state/                        # State pattern: ConstructionState, TrainingState, TrainedState
│   │   │   ├── observer/                     # Observer pattern: NetworkStateChangedEvent, DashboardObserver
│   │   │   ├── factory/                      # Factory pattern: ActivationFunctionFactory, ActivationType
│   │   │   ├── builder/                      # Builder pattern: NeuralNetworkBuilder
│   │   │   ├── security/                     # Security model: Role, SecurityContext, RequiresRole
│   │   │   ├── aspect/                       # AOP AspectJ: LoggingAspect, SecurityAspect
│   │   │   └── app/                          # Main demonstrator entry point
│   │   └── resources/META-INF/aop.xml        # AspectJ Load-Time Weaving configuration
│   │
│   └── test/java/ma/enset/neuralnetwork/     # 12 JUnit 5 test suites (50 unit & integration tests)
```

---

## 8. License

This project is released under the MIT License for educational and academic research purposes.
