package hooks

import (
	"encoding/json"

	"eegagent/gateway/internal/agent"
)

// ModelTools are recognition-model tools whose long schemas are irrelevant until a usable model or a model skill appears.
// Keep save_emotion_assessment visible because it is specifically used when no neural classifier is compatible.
var ModelTools = []string{"check_model_compat", "list_models", "route_model", "run_model", "recognize_emotion"}

var modelSkills = map[string]bool{"emotion_recognition": true, "sleep_analysis": true}

// StaticHiddenModelTools returns the session-invariant hidden set based only on uploaded manifests,
// keeping the system prompt byte-identical across turns (insert-don't-modify prefix cache policy)
// while HiddenModelTools dynamically unlocks function specs in the tail/tools array after read_skill.
func StaticHiddenModelTools(s *agent.Session) map[string]bool {
	for _, m := range s.Manifests {
		for _, c := range m.Compat {
			if c.Status == "compatible" || c.Status == "mappable" {
				return nil
			}
		}
	}
	model := map[string]bool{}
	for _, name := range ModelTools {
		model[name] = true
	}
	return model
}

// HiddenModelTools discloses model tools once any file has a compatible/mappable model, a model skill was read,
// or a model tool was already used. Disclosure is monotonic within a session so the tool prefix changes at most once.
func HiddenModelTools(s *agent.Session) map[string]bool {
	model := StaticHiddenModelTools(s)
	if model == nil {
		return nil
	}
	for _, m := range s.Messages {
		for _, call := range m.ToolCalls {
			if model[call.Function.Name] {
				return nil
			}
			var args struct{ Name string }
			if call.Function.Name == "read_skill" && json.Unmarshal([]byte(call.Function.Arguments), &args) == nil && modelSkills[args.Name] {
				return nil
			}
		}
		if m.Role == "tool" && m.Name == "read_skill" {
			var result struct{ Skill string }
			if json.Unmarshal([]byte(m.Content), &result) == nil && modelSkills[result.Skill] {
				return nil
			}
		}
	}
	return model
}
