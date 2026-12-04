package hooks

import (
	"encoding/json"
	"fmt"
	"strings"

	"eegagent/gateway/internal/agent"
	"eegagent/gateway/internal/contracts"
)

func hasNonEmptyArg(raw json.RawMessage) bool {
	trimmed := strings.TrimSpace(string(raw))
	if trimmed == "" || trimmed == "null" {
		return false
	}
	var text string
	if json.Unmarshal(raw, &text) == nil {
		return strings.TrimSpace(text) != ""
	}
	return true
}

// fillRecordID gives record-reading tools a sensible default: with exactly one EEG record in the session and no
// manifest_id/path in the call, the record is unambiguous and is filled in. With several, the error names the real
// candidates instead of a generic hint, so the model can correct the call in one step.
func fillRecordID(defs map[string]contracts.ToolDefinition, s *agent.Session, call agent.ToolCall) (agent.ToolCall, error) {
	var schema struct {
		Properties map[string]json.RawMessage `json:"properties"`
	}
	_ = json.Unmarshal(defs[call.Name].InputSchema, &schema)
	if schema.Properties["manifest_id"] == nil || schema.Properties["path"] == nil {
		return call, nil
	}
	var args map[string]json.RawMessage
	if json.Unmarshal(call.Args, &args) != nil {
		return call, nil
	}
	if args == nil {
		args = map[string]json.RawMessage{}
	}
	hasManifest := hasNonEmptyArg(args["manifest_id"])
	hasPath := hasNonEmptyArg(args["path"])
	if !hasManifest {
		delete(args, "manifest_id")
	}
	if !hasPath {
		delete(args, "path")
	}
	sanitizeUnfoundedMetadata(s, args)
	if hasManifest || hasPath {
		call.Args, _ = json.Marshal(args)
		return call, nil
	}
	var records []*contracts.Manifest
	for _, m := range s.Manifests {
		if m != nil && m.Modality == "eeg" {
			records = append(records, m)
		}
	}
	switch len(records) {
	case 0:
		call.Args, _ = json.Marshal(args)
		return call, nil
	case 1:
		args["manifest_id"], _ = json.Marshal(records[0].ManifestID)
		call.Args, _ = json.Marshal(args)
		return call, nil
	}
	candidates := make([]string, len(records))
	for i, m := range records {
		candidates[i] = fmt.Sprintf("%s（%s）", m.ManifestID, m.OriginalName)
	}
	return call, fmt.Errorf("%s 需要指明记录：会话中有多条 EEG 记录，在 manifest_id 中填写其中一个：%s", call.Name, strings.Join(candidates, "、"))
}

// sanitizeUnfoundedMetadata strips placeholder "unknown" fields and dataset-specific preset contracts
// (e.g. "eav_raw" mistaken for generic raw EEG) when neither the user message nor the manifest mentions that dataset.
func sanitizeUnfoundedMetadata(s *agent.Session, args map[string]json.RawMessage) {
	rawMeta, ok := args["eeg_metadata"]
	if !ok || len(rawMeta) == 0 {
		return
	}
	var meta map[string]json.RawMessage
	if json.Unmarshal(rawMeta, &meta) != nil || len(meta) == 0 {
		return
	}
	changed := false
	for _, key := range []string{"dataset", "reference", "task_mode"} {
		var val string
		if json.Unmarshal(meta[key], &val) == nil && (strings.TrimSpace(val) == "" || strings.EqualFold(strings.TrimSpace(val), "unknown")) {
			delete(meta, key)
			changed = true
		}
	}
	var prep string
	if json.Unmarshal(meta["preprocessing"], &prep) == nil {
		contextText := strings.ToLower(s.PreprocessRequest)
		for _, m := range s.Manifests {
			if m != nil {
				contextText += " " + strings.ToLower(m.Dataset) + " " + strings.ToLower(m.OriginalName)
			}
		}
		if (prep == "eav_raw" && !strings.Contains(contextText, "eav")) ||
			(prep == "deap_official_preprocessed" && !strings.Contains(contextText, "deap")) {
			delete(meta, "preprocessing")
			changed = true
		}
	}
	if !changed {
		return
	}
	if len(meta) == 0 {
		delete(args, "eeg_metadata")
	} else {
		args["eeg_metadata"], _ = json.Marshal(meta)
	}
}
