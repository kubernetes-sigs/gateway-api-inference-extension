# Test Setup and Execution

This document provides steps to run the Gateway API Inference Extension conformance tests.

## Prerequisites

1.  You need a Kubernetes cluster with [LoadBalancer](https://kubernetes.io/docs/concepts/services-networking/service/#loadbalancer) support.

2.  Choose an Implementation -
Install an [existing implementation](https://gateway-api-inference-extension.sigs.k8s.io/implementations/gateways/). Alternatively run tests against your implementation after completing the [implementer's guide](https://gateway-api-inference-extension.sigs.k8s.io/guides/implementers/#implementers-guide).

The conformance suite in this repository still uses the legacy Lightweight Endpoint Picker (LWEPP) image. The picker is now maintained separately as [epp-basic](https://github.com/kubernetes-sigs/gateway-api-conformance-images/tree/main/epp-basic), which is also intended for testing only. The suite's base manifests configure LWEPP deployments with the name and namespace of their corresponding `InferencePool`. Tests use the `test-epp-endpoint-selection` header to direct requests to specific target Pods and verify routing.

### EPP log access

In addition to permissions to manage the conformance resources, the identity
running the suite needs `list` on `pods` and `get` on `pods/log` in the
application namespace (`inference-conformance-app-backend`). The
`GatewayDestinationEndpointServed` test reads the `epp` container's structured
logs to observe asynchronous response metadata independently of client headers.
For example, include these rules in a Role in that namespace and bind it to the
identity running the tests:

```yaml
rules:
- apiGroups: [""]
  resources: ["pods"]
  verbs: ["list"]
- apiGroups: [""]
  resources: ["pods/log"]
  verbs: ["get"]
```

The log query starts five minutes before the request to tolerate clock skew
between the runner and cluster nodes. A unique request ID excludes other test
runs. Authentication and authorization failures stop immediately; other API
errors are retried until the request timeout.

## Running Conformance Tests

1.  **Clone the Repository**:
    Create a local copy of the Gateway API Inference Extension repository:
    ```bash
    git clone https://github.com/kubernetes-sigs/gateway-api-inference-extension.git
    cd gateway-api-inference-extension/conformance
    ```

2.  **Execute Tests**:
    Run the following command to execute all available tests. Replace `<your_gatewayclass_name>` with the GatewayClass used by the implementation under test.

    ```bash
    go test . -args -gateway-class <your_gatewayclass_name>
    ```

### Test Execution Options

* **Speeding up Reruns**: For repeated runs, you can add the flag `-cleanup-base-resources=false`. This will preserve resources such as namespaces and gateways between test runs, speeding up the process.
    ```bash
    go test . -args -gateway-class <your_gatewayclass_name> -cleanup-base-resources=false
    ```

* **Running Specific Tests**: To run a specific test, you can reference the test name by using the `-run-test` flag. For example:
    ```bash
    go test . -args -gateway-class <your_gatewayclass_name> -run-test HTTPRouteMultipleGatewaysDifferentPools
    ```

* **Detailed Logging**: To view detailed logs, you can enable logging mode by adding the `-v` as well as `-debug` flags.
    ```bash
    go test -v . -args -debug -gateway-class <your_gatewayclass_name> -cleanup-base-resources=false -run-test HTTPRouteMultipleGatewaysDifferentPools
    ```
