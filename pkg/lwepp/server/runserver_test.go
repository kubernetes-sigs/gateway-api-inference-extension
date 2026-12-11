/*
Copyright 2025 The Kubernetes Authors.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
*/

package server_test

import (
	"context"
	"net"
	"strconv"
	"testing"
	"time"

	"google.golang.org/grpc"
	"google.golang.org/grpc/credentials/insecure"
	healthgrpc "google.golang.org/grpc/health/grpc_health_v1"
	"k8s.io/apimachinery/pkg/runtime"
	clientgoscheme "k8s.io/client-go/kubernetes/scheme"
	"sigs.k8s.io/controller-runtime/pkg/client/fake"
	"sigs.k8s.io/controller-runtime/pkg/manager"

	logutil "sigs.k8s.io/gateway-api-inference-extension/pkg/common/observability/logging"
	"sigs.k8s.io/gateway-api-inference-extension/pkg/lwepp/datastore"
	"sigs.k8s.io/gateway-api-inference-extension/pkg/lwepp/server"
)

func TestRunnable(t *testing.T) {
	// Make sure AsRunnable() does not use leader election.
	runner := server.NewDefaultExtProcServerRunner().AsRunnable(logutil.NewTestLogger())
	r, ok := runner.(manager.LeaderElectionRunnable)
	if !ok {
		t.Fatal("runner is not LeaderElectionRunnable")
	}
	if r.NeedLeaderElection() {
		t.Error("runner returned NeedLeaderElection = true, expected false")
	}
}

func TestNewDefaultExtProcServerRunnerAppliesOptionDefaults(t *testing.T) {
	opts := server.NewOptions()
	runner := server.NewDefaultExtProcServerRunner()

	if runner.GrpcPort != opts.GRPCPort {
		t.Errorf("GrpcPort = %d, want %d", runner.GrpcPort, opts.GRPCPort)
	}
	if runner.GrpcHealthPort != opts.GRPCHealthPort {
		t.Errorf("GrpcHealthPort = %d, want %d", runner.GrpcHealthPort, opts.GRPCHealthPort)
	}
	if runner.HealthChecking != opts.HealthChecking {
		t.Errorf("HealthChecking = %t, want %t", runner.HealthChecking, opts.HealthChecking)
	}
	// SecureServing defaults to true, so a runner built from the defaults must serve TLS.
	if runner.SecureServing != opts.SecureServing {
		t.Errorf("SecureServing = %t, want %t", runner.SecureServing, opts.SecureServing)
	}
}

func TestHealthServerRunnableReflectsPoolSyncTransitions(t *testing.T) {
	lis, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatalf("failed to allocate free port: %v", err)
	}
	port := lis.Addr().(*net.TCPAddr).Port
	if err := lis.Close(); err != nil {
		t.Fatalf("failed to close temporary listener: %v", err)
	}

	ctx, cancel := context.WithCancel(t.Context())
	defer cancel()

	scheme := runtime.NewScheme()
	if err := clientgoscheme.AddToScheme(scheme); err != nil {
		t.Fatalf("failed to add core scheme: %v", err)
	}
	fakeClient := fake.NewClientBuilder().WithScheme(scheme).Build()

	ds := datastore.NewDatastore(ctx)
	runner := &server.ExtProcServerRunner{
		GrpcHealthPort: port,
		Datastore:      ds,
	}

	healthRunnable := runner.HealthServerRunnable(logutil.NewTestLogger())
	if ler, ok := healthRunnable.(manager.LeaderElectionRunnable); !ok || ler.NeedLeaderElection() {
		t.Fatalf("HealthServerRunnable must disable leader election")
	}

	errCh := make(chan error, 1)
	go func() {
		errCh <- healthRunnable.Start(ctx)
	}()

	conn, err := grpc.NewClient(
		net.JoinHostPort("127.0.0.1", strconv.Itoa(port)),
		grpc.WithTransportCredentials(insecure.NewCredentials()),
	)
	if err != nil {
		t.Fatalf("failed to create gRPC client: %v", err)
	}
	t.Cleanup(func() {
		_ = conn.Close()
	})

	healthClient := healthgrpc.NewHealthClient(conn)

	// Starts NOT_SERVING before pool sync.
	waitForHealthStatus(t, ctx, healthClient, healthgrpc.HealthCheckResponse_NOT_SERVING)

	pool := &datastore.EndpointPool{
		Namespace:   "default",
		Selector:    map[string]string{"app": "vllm"},
		TargetPorts: []int{8000},
	}

	// Flips to SERVING once the pool is synced.
	if err := ds.PoolSet(ctx, fakeClient, pool); err != nil {
		t.Fatalf("PoolSet failed: %v", err)
	}
	waitForHealthStatus(t, ctx, healthClient, healthgrpc.HealthCheckResponse_SERVING)

	// Flips back to NOT_SERVING if the pool is deleted/cleared.
	ds.Clear()
	waitForHealthStatus(t, ctx, healthClient, healthgrpc.HealthCheckResponse_NOT_SERVING)

	// Flips back to SERVING if the pool is recreated.
	if err := ds.PoolSet(ctx, fakeClient, pool); err != nil {
		t.Fatalf("second PoolSet failed: %v", err)
	}
	waitForHealthStatus(t, ctx, healthClient, healthgrpc.HealthCheckResponse_SERVING)

	cancel()
	select {
	case err := <-errCh:
		if err != nil {
			t.Fatalf("HealthServerRunnable exited with error: %v", err)
		}
	case <-time.After(5 * time.Second):
		t.Fatal("HealthServerRunnable did not shut down within timeout")
	}
}

func waitForHealthStatus(t *testing.T, ctx context.Context, client healthgrpc.HealthClient, want healthgrpc.HealthCheckResponse_ServingStatus) {
	t.Helper()
	deadline := time.Now().Add(3 * time.Second)
	var lastStatus healthgrpc.HealthCheckResponse_ServingStatus
	var lastErr error

	for time.Now().Before(deadline) {
		callCtx, cancel := context.WithTimeout(ctx, 200*time.Millisecond)
		resp, err := client.Check(callCtx, &healthgrpc.HealthCheckRequest{Service: "inference-extension"})
		cancel()
		if err == nil {
			lastStatus = resp.GetStatus()
			lastErr = nil
			if lastStatus == want {
				return
			}
		} else {
			lastErr = err
		}
		time.Sleep(20 * time.Millisecond)
	}

	t.Fatalf("timed out waiting for health status %v (lastStatus=%v, lastErr=%v)", want, lastStatus, lastErr)
}
