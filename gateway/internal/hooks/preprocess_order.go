package hooks

import (
	"encoding/json"

	"eegagent/gateway/internal/agent"
	"eegagent/gateway/internal/domain/eeg"
)

func groundPreprocessOrder(s *agent.Session, call agent.ToolCall) (agent.ToolCall, error) {
	grounded, err := eeg.GroundPreprocessOrder(s.CurrentUserPrompt(), s.Manifests, s.Messages, call.Args)
	if err != nil {
		return call, err
	}
	call.Args = grounded
	return call, nil
}

func explicitFilterOrders(text string) []int {
	return eeg.ExplicitFilterOrders(text)
}

func hasPositiveOperationEvidence(request string, op string) bool {
	return eeg.HasPositiveOperationEvidence(request, op, nil)
}

func groundOperations(request string, fields map[string]json.RawMessage, operations []string) error {
	return eeg.GroundOperations(request, nil, fields, operations)
}
