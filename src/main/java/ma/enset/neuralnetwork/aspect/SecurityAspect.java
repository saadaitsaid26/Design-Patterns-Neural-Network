package ma.enset.neuralnetwork.aspect;

import ma.enset.neuralnetwork.security.AuthenticatedPrincipal;
import ma.enset.neuralnetwork.security.RequiresRole;
import ma.enset.neuralnetwork.security.Role;
import ma.enset.neuralnetwork.security.SecurityContext;
import ma.enset.neuralnetwork.security.UnauthorizedAccessException;
import org.aspectj.lang.ProceedingJoinPoint;
import org.aspectj.lang.annotation.Around;
import org.aspectj.lang.annotation.Aspect;

import java.util.Arrays;
import java.util.concurrent.atomic.AtomicInteger;

/**
 * AspectJ aspect enforcing method-level Role-Based Access Control (RBAC).
 * Intercepts invocations of methods annotated with {@link RequiresRole}, verifies the
 * presence and permissions of the {@link AuthenticatedPrincipal} in {@link SecurityContext},
 * and blocks unauthorized calls with {@link UnauthorizedAccessException}.
 */
@Aspect
public class SecurityAspect {

    private static final SecurityAspect INSTANCE = new SecurityAspect();
    private static final AtomicInteger authorizationChecks = new AtomicInteger(0);
    private static final AtomicInteger authorizedInvocations = new AtomicInteger(0);
    private static final AtomicInteger deniedInvocations = new AtomicInteger(0);
    private static volatile boolean active = false;

    public static SecurityAspect aspectOf() {
        return INSTANCE;
    }

    public static boolean hasAspect() {
        return true;
    }

    /**
     * Intercepts methods carrying the @RequiresRole annotation.
     *
     * @param joinPoint the proceeding join point
     * @param requiresRole the security annotation specifying required roles
     * @return the result of the intercepted method
     * @throws Throwable if method execution or authorization fails
     */
    @Around("@annotation(requiresRole)")
    public Object enforceSecurity(ProceedingJoinPoint joinPoint, RequiresRole requiresRole) throws Throwable {
        active = true;
        authorizationChecks.incrementAndGet();
        String signature = joinPoint.getSignature().toShortString();
        Role[] requiredRoles = requiresRole.value();

        AuthenticatedPrincipal principal = SecurityContext.getPrincipal();

        // 1. Check if an authenticated principal exists
        if (principal == null) {
            deniedInvocations.incrementAndGet();
            String errorMsg = String.format(
                    "[SECURITY][DENIED] Anonymous user attempted to invoke '%s' requiring roles: %s",
                    signature, Arrays.toString(requiredRoles)
            );
            System.err.println(errorMsg);
            throw new UnauthorizedAccessException("Unauthenticated: No user logged into SecurityContext. Access denied to " + signature);
        }

        // 2. Check if principal has at least one of the required roles
        if (!principal.hasAnyRole(requiredRoles)) {
            deniedInvocations.incrementAndGet();
            String errorMsg = String.format(
                    "[SECURITY][DENIED] User '%s' lacks required role for '%s'. Required: %s, User roles: %s",
                    principal.getUsername(), signature, Arrays.toString(requiredRoles), principal.getRoles()
            );
            System.err.println(errorMsg);
            throw new UnauthorizedAccessException(
                    principal.getUsername(),
                    signature,
                    String.format("Required roles: %s, user possesses: %s", Arrays.toString(requiredRoles), principal.getRoles())
            );
        }

        // 3. Authorization granted
        authorizedInvocations.incrementAndGet();
        System.out.printf("[SECURITY][GRANTED] User '%s' authorized for '%s'%n", principal.getUsername(), signature);
        return joinPoint.proceed();
    }

    public static boolean isActive() {
        return active;
    }

    public static int getAuthorizationChecks() {
        return authorizationChecks.get();
    }

    public static int getAuthorizedInvocations() {
        return authorizedInvocations.get();
    }

    public static int getDeniedInvocations() {
        return deniedInvocations.get();
    }

    public static void resetCounters() {
        authorizationChecks.set(0);
        authorizedInvocations.set(0);
        deniedInvocations.set(0);
        active = false;
    }
}
