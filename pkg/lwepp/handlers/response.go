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

package handlers

import (
	"context"
	"strings"

	configPb "github.com/envoyproxy/go-control-plane/envoy/config/core/v3"
	extProcPb "github.com/envoyproxy/go-control-plane/envoy/service/ext_proc/v3"
	"sigs.k8s.io/controller-runtime/pkg/log"

	envoy "sigs.k8s.io/gateway-api-inference-extension/pkg/common/envoy"
	"sigs.k8s.io/gateway-api-inference-extension/pkg/lwepp/metadata"
)

func (s *StreamingServer) handleResponseHeaders(ctx context.Context, fullReq *extProcPb.ProcessingRequest, respHeaders *extProcPb.ProcessingRequest_ResponseHeaders) *extProcPb.ProcessingResponse {
	logger := log.FromContext(ctx)
	logger.Info("Handling response headers")

	// Read the endpoint that actually served the request from Envoy's response metadata.
	// GKE Gateway sets envoy.lb.x-gateway-destination-endpoint-served after routing to the backend.
	var servedEndpoint string
	respMetadata := envoy.ExtractMetadataValues(fullReq)
	logger.Info("Extracted metadata in response headers", "metadata", respMetadata)
	lbMetadata, ok := respMetadata[metadata.DestinationEndpointNamespace].(map[string]any)
	if !ok {
		servedEndpoint = "fail: missing envoy lb metadata"
	} else if served, ok := lbMetadata[metadata.DestinationEndpointServedKey].(string); !ok {
		servedEndpoint = "fail: missing destination endpoint served metadata"
	} else {
		servedEndpoint = served
	}

	logger.Info(metadata.ServedEndpointObservation, metadata.ServedEndpointLogKey, servedEndpoint)

	logger.Info("Setting conformance test result header", "header", metadata.ConformanceTestResultHeader, "value", servedEndpoint)

	headers := []*configPb.HeaderValueOption{
		{
			Header: &configPb.HeaderValue{
				Key:      metadata.ConformanceTestResultHeader,
				RawValue: []byte(servedEndpoint),
			},
		},
		{
			Header: &configPb.HeaderValue{
				// This is for debugging purpose only.
				Key:      "x-went-into-resp-headers",
				RawValue: []byte("true"),
			},
		},
	}

	// Include any non-system-owned headers from the original response.
	if respHeaders != nil && respHeaders.ResponseHeaders != nil && respHeaders.ResponseHeaders.Headers != nil {
		originalHeaders := respHeaders.ResponseHeaders.Headers.Headers
		occurrences := make(map[string]int, len(originalHeaders))
		for _, header := range originalHeaders {
			occurrences[strings.ToLower(header.Key)]++
		}
		for _, header := range originalHeaders {
			key := header.Key
			// A set_headers entry replaces every value of its header, so re-setting a repeated
			// header such as set-cookie would leave only its last value. Those headers are
			// already on the response, so leave them as they are.
			if occurrences[strings.ToLower(key)] > 1 || isDataPlaneOwnedHeader(key) {
				continue
			}
			headers = append(headers, &configPb.HeaderValueOption{
				Header: &configPb.HeaderValue{
					Key:      key,
					RawValue: []byte(envoy.GetHeaderValue(header)),
				},
			})
		}
	}

	resp := &extProcPb.ProcessingResponse{
		Response: &extProcPb.ProcessingResponse_ResponseHeaders{
			ResponseHeaders: &extProcPb.HeadersResponse{
				Response: &extProcPb.CommonResponse{
					HeaderMutation: &extProcPb.HeaderMutation{
						SetHeaders: headers,
					},
				},
			},
		},
	}

	return resp
}

// isDataPlaneOwnedHeader reports whether the data plane owns a response header: pseudo-headers,
// x-envoy- headers, which Envoy does not let ext_proc set, and the framing headers content-length
// and transfer-encoding, which describe the body as the data plane forwards it.
func isDataPlaneOwnedHeader(key string) bool {
	key = strings.ToLower(key)
	return strings.HasPrefix(key, ":") || strings.HasPrefix(key, "x-envoy-") ||
		key == "content-length" || key == "transfer-encoding"
}
