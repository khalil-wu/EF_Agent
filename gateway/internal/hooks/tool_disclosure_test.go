package hooks

import (
	"testing"

	"eegagent/gateway/internal/agent"
	"eegagent/gateway/internal/contracts"
	"eegagent/gateway/internal/llm"
)

func TestModelToolsStayHiddenOnlyWhileNoModelIsRelevant(t *testing.T) {
	incompatible := &contracts.Manifest{Compat: []contracts.CompatResult{{ModelID: "m", Status: "incompatible"}}}
	if hidden := HiddenModelTools(&agent.Session{Manifests: []*contracts.Manifest{incompatible}}); !hidden["recognize_emotion"] || hidden["preprocess"] {
		t.Fatalf("model tools should be withheld for incompatible-only files without hiding analysis tools: %v", hidden)
	}
	usable := &contracts.Manifest{Compat: []contracts.CompatResult{{ModelID: "m", Status: "mappable"}}}
	if hidden := HiddenModelTools(&agent.Session{Manifests: []*contracts.Manifest{incompatible, usable}}); hidden != nil {
		t.Fatalf("a mappable model must disclose model tools: %v", hidden)
	}
	skill := &agent.Session{Messages: []llm.Message{{Role: "tool", Name: "read_skill", Content: `{"skill":"emotion_recognition","instructions":"..."}`}}}
	if HiddenModelTools(skill) != nil {
		t.Fatal("reading the emotion skill must disclose model tools")
	}
	call := llm.ToolCall{}
	call.Function.Name = "list_models"
	resumed := &agent.Session{Messages: []llm.Message{{Role: "assistant", ToolCalls: []llm.ToolCall{call}}}}
	if HiddenModelTools(resumed) != nil {
		t.Fatal("disclosure must persist once a model tool was used")
	}
	read := llm.ToolCall{}
	read.Function.Name, read.Function.Arguments = "read_skill", `{"name":"sleep_analysis"}`
	if HiddenModelTools(&agent.Session{Messages: []llm.Message{{Role: "assistant", ToolCalls: []llm.ToolCall{read}}}}) != nil {
		t.Fatal("a model-skill read must disclose tools even if its result was summarized")
	}
	other := &agent.Session{Messages: []llm.Message{{Role: "tool", Name: "read_skill", Content: `{"skill":"preprocess"}`}}}
	if HiddenModelTools(other) == nil {
		t.Fatal("unrelated skills must not disclose model tools")
	}
}
