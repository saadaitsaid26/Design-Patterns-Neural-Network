package ma.enset.neuralnetwork.security;

import java.lang.annotation.Documented;
import java.lang.annotation.ElementType;
import java.lang.annotation.Retention;
import java.lang.annotation.RetentionPolicy;
import java.lang.annotation.Target;

/**
 * Declares the roles required to execute the annotated method.
 * Intercepted by {@link ma.enset.neuralnetwork.aspect.SecurityAspect}.
 */
@Documented
@Retention(RetentionPolicy.RUNTIME)
@Target({ElementType.METHOD, ElementType.TYPE})
public @interface RequiresRole {

    /**
     * One or more roles required to access the target method.
     * The principal must possess AT LEAST ONE of these roles.
     *
     * @return array of allowed roles
     */
    Role[] value();
}
