package hooks

import (
	"eegagent/gateway/internal/agent"
	"eegagent/gateway/internal/contracts"
	"eegagent/gateway/internal/domain/eeg"
)

func fillRecordID(defs map[string]contracts.ToolDefinition, s *agent.Session, call agent.ToolCall) (agent.ToolCall, error) {
	updated, err := eeg.FillRecordIDAndSanitize(defs, s.Manifests, s.CurrentUserPrompt(), call.Name, call.Args)
	if err != nil {
		return call, err
	}
	call.Args = updated
	return call, nil
}
