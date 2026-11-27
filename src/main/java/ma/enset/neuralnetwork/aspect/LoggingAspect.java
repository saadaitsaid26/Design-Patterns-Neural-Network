package ma.enset.neuralnetwork.aspect;

import org.aspectj.lang.ProceedingJoinPoint;
import org.aspectj.lang.annotation.Around;
import org.aspectj.lang.annotation.Aspect;
import org.aspectj.lang.annotation.Pointcut;

import java.util.ArrayList;
import java.util.Collections;
import java.util.List;

/**
 * AspectJ aspect responsible for logging method executions across the neural network domain model.
 * In accordance with Requirement E (Condition e), this aspect intercepts method calls,
 * measures execution duration, logs entry, exit and exceptions.
 *
 * <p>Anti-recursion guards ensure aspects, internal loggers and trivial Object methods
 * are excluded from interception.
 */
@Aspect
public class LoggingAspect {

    private static final LoggingAspect INSTANCE = new LoggingAspect();
    private static final List<String> capturedLogs = Collections.synchronizedList(new ArrayList<>());
    private static volatile boolean active = false;

    public static LoggingAspect aspectOf() {
        return INSTANCE;
    }

    public static boolean hasAspect() {
        return true;
    }

    /**
     * Pointcut targeting meaningful domain operations, excluding trivial getters/setters.
     */
    @Pointcut("execution(* ma.enset.neuralnetwork.domain..*(..)) " +
            "&& !execution(* *.get*(..)) " +
            "&& !execution(* *.is*(..)) " +
            "&& !execution(String toString()) " +
            "&& !execution(int hashCode()) " +
            "&& !execution(boolean equals(..))")
    public void domainMethods() {
    }

    /**
     * Around advice logging method execution details and elapsed time.
     *
     * @param joinPoint proceeding join point
     * @return target method result
     * @throws Throwable if target method throws
     */
    @Around("domainMethods()")
    public Object logExecution(ProceedingJoinPoint joinPoint) throws Throwable {
        active = true;
        String signature = joinPoint.getSignature().toShortString();
        String entryMsg = String.format("[LOGGING][START] %s", signature);
        capturedLogs.add(entryMsg);
        System.out.println(entryMsg);

        long startNs = System.nanoTime();
        try {
            Object result = joinPoint.proceed();
            long durationNs = System.nanoTime() - startNs;
            double durationMs = durationNs / 1_000_000.0;

            String exitMsg = String.format("[LOGGING][SUCCESS] %s - Duration: %.3f ms", signature, durationMs);
            capturedLogs.add(exitMsg);
            System.out.println(exitMsg);
            return result;
        } catch (Throwable t) {
            long durationNs = System.nanoTime() - startNs;
            double durationMs = durationNs / 1_000_000.0;

            String errorMsg = String.format("[LOGGING][EXCEPTION] %s - Exception: %s (Duration: %.3f ms)",
                    signature, t.getClass().getSimpleName(), durationMs);
            capturedLogs.add(errorMsg);
            System.err.println(errorMsg);
            throw t;
        }
    }

    /**
     * Returns true if the aspect has been actively woven and intercepted at least one invocation.
     *
     * @return true if active
     */
    public static boolean isActive() {
        return active;
    }

    /**
     * Returns an unmodifiable view of captured log statements for testing assertions.
     *
     * @return captured logs
     */
    public static List<String> getCapturedLogs() {
        return Collections.unmodifiableList(new ArrayList<>(capturedLogs));
    }

    /**
     * Clears recorded logs (useful between test runs).
     */
    public static void clearLogs() {
        capturedLogs.clear();
        active = false;
    }
}
