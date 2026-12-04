package hooks

import (
	"encoding/json"
	"strings"
	"testing"

	"eegagent/gateway/internal/agent"
	"eegagent/gateway/internal/contracts"
)

func TestRecordToolsDefaultToTheOnlyEEGRecord(t *testing.T) {
	defs := map[string]contracts.ToolDefinition{
		"analyze_signal": {Name: "analyze_signal", InputSchema: json.RawMessage(`{"properties":{"manifest_id":{},"path":{},"end_s":{}}}`)},
		"plot":           {Name: "plot", InputSchema: json.RawMessage(`{"properties":{"source_id":{}}}`)},
	}
	one := &agent.Session{Manifests: []*contracts.Manifest{
		{ManifestID: "sig_aaaaaa", Modality: "eeg", OriginalName: "a.npy"},
		{ManifestID: "vid_bbbbbb", Modality: "video"},
	}}
	call, err := fillRecordID(defs, one, agent.ToolCall{Name: "analyze_signal", Args: json.RawMessage(`{"end_s":10}`)})
	if err != nil || !strings.Contains(string(call.Args), `"manifest_id":"sig_aaaaaa"`) {
		t.Fatalf("the unambiguous EEG record was not filled in: %s %v", call.Args, err)
	}
	explicit, _ := fillRecordID(defs, one, agent.ToolCall{Name: "analyze_signal", Args: json.RawMessage(`{"path":"x.edf"}`)})
	if strings.Contains(string(explicit.Args), "manifest_id") {
		t.Fatal("an explicit path was overridden")
	}
	other, _ := fillRecordID(defs, one, agent.ToolCall{Name: "plot", Args: json.RawMessage(`{}`)})
	if strings.Contains(string(other.Args), "manifest_id") {
		t.Fatal("a tool without manifest_id/path inputs was modified")
	}
	two := &agent.Session{Manifests: []*contracts.Manifest{
		{ManifestID: "sig_aaaaaa", Modality: "eeg", OriginalName: "a.npy"},
		{ManifestID: "sig_cccccc", Modality: "eeg", OriginalName: "c.npy"},
	}}
	if _, err := fillRecordID(defs, two, agent.ToolCall{Name: "analyze_signal", Args: json.RawMessage(`{}`)}); err == nil ||
		!strings.Contains(err.Error(), "sig_aaaaaa（a.npy）") || !strings.Contains(err.Error(), "sig_cccccc（c.npy）") {
		t.Fatalf("an ambiguous call did not list the real candidates: %v", err)
	}
}
