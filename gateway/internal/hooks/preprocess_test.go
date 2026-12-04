package hooks

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"eegagent/gateway/internal/agent"
	"eegagent/gateway/internal/artifacts"
	"eegagent/gateway/internal/contracts"
)

const processingRequest = "完整记录先做2–32 Hz三阶零相位Butterworth带通，再重采样到100 Hz，输出C3和C4。"

func processingSession() *agent.Session {
	duration := 12.0
	return &agent.Session{PreprocessRequest: processingRequest, Manifests: []*contracts.Manifest{
		{ManifestID: "sig_123456", DurationS: &duration},
	}}
}

func processingRequirements() *agent.PreprocessRequirements {
	return &agent.PreprocessRequirements{Quote: processingRequest, ExactSteps: true, FullRecord: true,
		Channels: []string{"C3", "C4"}, Steps: []map[string]any{
			{"op": "bandpass", "low": float64(2), "high": float64(32), "method": "iir", "order": float64(3), "phase": "zero"},
			{"op": "resample", "target_hz": float64(100)},
		}}
}

func processingSteps() []map[string]any {
	return []map[string]any{
		{"op": "bandpass", "low": float64(2), "high": float64(32), "method": "iir", "order": float64(3)},
		{"op": "resample", "target_hz": float64(100)},
	}
}

func processingCall(source string, steps []map[string]any, req *agent.PreprocessRequirements) agent.ToolCall {
	body, _ := json.Marshal(preprocessCall{SourceID: source, Steps: steps, Requirements: req})
	return agent.ToolCall{Name: "preprocess", Args: body}
}

// These fixtures exercise disk-record verification; real NumPy arrays are checked in worker tests.
func processingRecord(t *testing.T, storage, id, source string, settings []map[string]any) *artifacts.Record {
	t.Helper()
	path := filepath.Join(storage, "artifacts")
	if err := os.MkdirAll(path, 0o755); err != nil {
		t.Fatal(err)
	}
	summary, _ := json.Marshal(map[string]any{
		"processing_settings": settings,
		"saved_signal_checks": map[string]any{"shape": []int{2, 1200}, "shape_matches": true, "finite": true, "sha256": fixturePayloadHash()},
	})
	signal := json.RawMessage(`{"sample_rate_hz":100,"channel_names":["C3","C4"],"segments":[{"start_sample":0,"end_sample":1200,"original_start_s":0,"original_end_s":12}]}`)
	params, _ := json.Marshal(map[string]string{"source": source})
	record := &artifacts.Record{ArtifactID: id, Kind: "normalized_signal", URI: filepath.Join(path, id+".npy"),
		Shape: []int{2, 1200}, Signal: signal, Summary: summary, Provenance: artifacts.Provenance{CreatedBy: "preprocess@1.5", Params: params}}
	if err := os.WriteFile(record.URI, []byte("payload fixture"), 0o644); err != nil {
		t.Fatal(err)
	}
	writeProcessingRecord(t, storage, record)
	return record
}

func fixturePayloadHash() string {
	value := sha256.Sum256([]byte("payload fixture"))
	return hex.EncodeToString(value[:])
}

func writeProcessingRecord(t *testing.T, storage string, record *artifacts.Record) json.RawMessage {
	t.Helper()
	raw, _ := json.Marshal(record)
	if err := os.WriteFile(filepath.Join(storage, "artifacts", record.ArtifactID+".json"), raw, 0o644); err != nil {
		t.Fatal(err)
	}
	body, _ := json.Marshal(map[string]any{"status": "ok", "artifact": record})
	return body
}

func effectiveProcessingSteps() []map[string]any {
	return []map[string]any{
		{"op": "bandpass", "low_hz": float64(2), "high_hz": float64(32), "method": "iir", "order": float64(3), "phase": "zero"},
		{"op": "resample", "output_sample_rate_hz": float64(100)},
	}
}

func TestPreprocessingKeepsOriginalRequirementsAcrossRepair(t *testing.T) {
	session := processingSession()
	bad := processingSteps()
	bad[0]["method"] = "fir"
	if blocked, reason := beforePreprocess(session, processingCall("sig_123456", bad, processingRequirements())); !blocked || !strings.Contains(reason, "method") {
		t.Fatalf("wrong algorithm was accepted: %v %s", blocked, reason)
	}
	changed := processingRequirements()
	changed.Steps[0]["method"] = "fir"
	if blocked, reason := beforePreprocess(session, processingCall("sig_123456", bad, changed)); !blocked || !strings.Contains(reason, "不能改写") {
		t.Fatalf("requirements were downgraded: %v %s", blocked, reason)
	}
	if blocked, reason := beforePreprocess(session, processingCall("sig_123456", processingSteps(), nil)); blocked {
		t.Fatal("correct repair was rejected:", reason)
	}
	if session.Preprocessing[0].Requirements.Steps[0]["method"] != "iir" {
		t.Fatal("failed attempts mutated the stored goal")
	}
}

func TestMissingOrInventedUserQuoteCannotBecomeCompletionEvidence(t *testing.T) {
	session := processingSession()
	if blocked, _ := beforePreprocess(session, processingCall("sig_123456", processingSteps(), nil)); !blocked {
		t.Fatal("first call without requirements must not execute")
	}
	if cont, reason := PreprocessingCompletionCheck(t.TempDir(), 2)(context.Background(), session, "已处理完成"); !cont || !strings.Contains(reason, "验收") {
		t.Fatalf("missing requirements were treated as success: %v %s", cont, reason)
	}
	req := processingRequirements()
	req.Quote = "assistant invented a different instruction"
	if blocked, _ := beforePreprocess(session, processingCall("sig_123456", processingSteps(), req)); !blocked {
		t.Fatal("assistant-authored quote was accepted as user intent")
	}
}

func TestActualSavedSettingsOverrideEchoedInputParameters(t *testing.T) {
	for _, field := range []string{"high_hz", "method", "order", "phase"} {
		t.Run(field, func(t *testing.T) {
			session, storage := processingSession(), t.TempDir()
			call := processingCall("sig_123456", processingSteps(), processingRequirements())
			if blocked, reason := beforePreprocess(session, call); blocked {
				t.Fatal(reason)
			}
			settings := effectiveProcessingSteps()
			settings[0]["high"] = float64(32) // Raw echoed input must not mask a changed effective cutoff.
			switch field {
			case "high_hz":
				settings[0][field] = float64(29.5)
			case "method":
				settings[0][field] = "fir"
			case "order":
				settings[0][field] = float64(4)
			case "phase":
				settings[0][field] = "causal"
			}
			record := processingRecord(t, storage, "art_aaaaaa", "sig_123456", settings)
			result, failed := afterPreprocess(storage, session, call, writeProcessingRecord(t, storage, record), false)
			if !failed || !strings.Contains(string(result), "preprocess_contract_mismatch") || session.Preprocessing[0].VerifiedArtifact != "" {
				t.Fatalf("incorrect actual settings passed: %s", result)
			}
		})
	}
}

func TestStepwiseProcessingCanCompleteAndMissingDeliveryReopensVerification(t *testing.T) {
	session, storage := processingSession(), t.TempDir()
	steps, settings := processingSteps(), effectiveProcessingSteps()
	first := processingCall("sig_123456", steps[:1], processingRequirements())
	if blocked, reason := beforePreprocess(session, first); blocked {
		t.Fatal(reason)
	}
	record := processingRecord(t, storage, "art_aaaaaa", "sig_123456", settings[:1])
	if result, failed := afterPreprocess(storage, session, first, writeProcessingRecord(t, storage, record), false); failed || !strings.Contains(string(result), "verified_intermediate") {
		t.Fatalf("valid intermediate rejected: %s", result)
	}
	second := processingCall(record.ArtifactID, steps[1:], nil)
	if blocked, reason := beforePreprocess(session, second); blocked {
		t.Fatal(reason)
	}
	final := processingRecord(t, storage, "art_bbbbbb", record.ArtifactID, settings[1:])
	if result, failed := afterPreprocess(storage, session, second, writeProcessingRecord(t, storage, final), false); failed || !strings.Contains(string(result), `"status":"verified"`) {
		t.Fatalf("valid final artifact rejected: %s", result)
	}
	check := PreprocessingCompletionCheck(storage, 0)
	if cont, reason := check(context.Background(), session, "完成"); cont || reason != "" || session.CompletionFailure != "" {
		t.Fatalf("verified delivery rejected: %s", reason)
	}
	if err := os.Remove(final.URI); err != nil {
		t.Fatal(err)
	}
	check(context.Background(), session, "完成")
	if session.CompletionFailure == "" {
		t.Fatal("deleted delivery still marked complete")
	}
}

func TestPreprocessingRejectsBadCoverageChannelsNonfiniteAndWrongSource(t *testing.T) {
	for _, defect := range []string{"coverage", "channels", "nonfinite", "source", "shape", "sample_bounds"} {
		t.Run(defect, func(t *testing.T) {
			session, storage := processingSession(), t.TempDir()
			call := processingCall("sig_123456", processingSteps(), processingRequirements())
			beforePreprocess(session, call)
			record := processingRecord(t, storage, "art_aaaaaa", "sig_123456", effectiveProcessingSteps())
			switch defect {
			case "coverage":
				record.Signal = json.RawMessage(`{"sample_rate_hz":100,"channel_names":["C3","C4"],"segments":[{"start_sample":0,"end_sample":1200,"original_start_s":2,"original_end_s":12}]}`)
			case "channels":
				record.Signal = json.RawMessage(`{"sample_rate_hz":100,"channel_names":["C4","C3"]}`)
			case "nonfinite":
				record.Summary = json.RawMessage(strings.Replace(string(record.Summary), `"finite":true`, `"finite":false`, 1))
			case "source":
				record.Provenance.Params = json.RawMessage(`{"source":"sig_999999"}`)
			case "shape":
				record.Shape = []int{2, 1199}
			case "sample_bounds":
				record.Signal = json.RawMessage(`{"sample_rate_hz":100,"channel_names":["C3","C4"],"segments":[{"start_sample":0,"end_sample":1190,"original_start_s":0,"original_end_s":12}]}`)
			}
			result, failed := afterPreprocess(storage, session, call, writeProcessingRecord(t, storage, record), false)
			if !failed || session.Preprocessing[0].VerifiedArtifact != "" {
				t.Fatalf("%s was accepted: %s", defect, result)
			}
		})
	}
}

func TestMultipleSourcesGetIndependentContractsAndOrderChecks(t *testing.T) {
	session := processingSession()
	bad := processingSteps()
	bad[0], bad[1] = bad[1], bad[0]
	if blocked, _ := beforePreprocess(session, processingCall("sig_123456", bad, processingRequirements())); !blocked {
		t.Fatal("reversed operations accepted")
	}
	if blocked, reason := beforePreprocess(session, processingCall("sig_abcdef", processingSteps(), processingRequirements())); blocked {
		t.Fatal("second source in batch was blocked:", reason)
	}
	if len(session.Preprocessing) != 2 {
		t.Fatal("batch sources must not share progress")
	}
}

func TestFinalCheckDetectsSameSizePayloadChanges(t *testing.T) {
	session, storage := processingSession(), t.TempDir()
	call := processingCall("sig_123456", processingSteps(), processingRequirements())
	beforePreprocess(session, call)
	record := processingRecord(t, storage, "art_aaaaaa", "sig_123456", effectiveProcessingSteps())
	if result, failed := afterPreprocess(storage, session, call, writeProcessingRecord(t, storage, record), false); failed {
		t.Fatal(string(result))
	}
	if err := os.WriteFile(record.URI, []byte("changed fixture"), 0o644); err != nil {
		t.Fatal(err)
	}
	PreprocessingCompletionCheck(storage, 0)(context.Background(), session, "完成")
	if !strings.Contains(session.CompletionFailure, "SHA-256") {
		t.Fatal("modified payload was accepted:", session.CompletionFailure)
	}
}

func TestWrongSourceIdentifierCanBeRepairedWithoutLeavingAnImpossibleGoal(t *testing.T) {
	session := processingSession()
	bad := processingCall("sig_999999", processingSteps(), processingRequirements())
	if reason := checkPreprocessSource(t.TempDir(), session, bad); reason == "" {
		t.Fatal("invented source identifier accepted")
	}
	good := processingCall("sig_123456", processingSteps(), processingRequirements())
	if reason := checkPreprocessSource(t.TempDir(), session, good); reason != "" {
		t.Fatal(reason)
	}
	if blocked, reason := beforePreprocess(session, good); blocked {
		t.Fatal(reason)
	}
	if len(session.Preprocessing) != 1 || session.Preprocessing[0].SourceID != "sig_123456" {
		t.Fatalf("failed source identifier left an unfulfillable extra goal: %+v", session.Preprocessing)
	}
}

func TestInvalidNativePlanRemainsIncompleteInsteadOfSkippingExecution(t *testing.T) {
	session := processingSession()
	hook := Build(nil, t.TempDir(), nil)
	_, err := hook.PrepareTool(context.Background(), session, agent.ToolCall{Name: "preprocess", Args: json.RawMessage(`{
		"source_id":"sig_123456","user_quote":"test","operations":["bandpass"],"exact_operations":true,
		"full_record":true,"bandpass_low_hz":2
	}`)})
	if err == nil {
		t.Fatal("incomplete frequency pair was accepted")
	}
	PreprocessingCompletionCheck(t.TempDir(), 0)(context.Background(), session, "已完成")
	if session.CompletionFailure == "" {
		t.Fatal("invalid plan was accepted as a completed task")
	}
}

func TestQuoteNormalizationAllowsBacktickStrippedAndHalfWidthQuotes(t *testing.T) {
	s := &agent.Session{
		CurrentUserRequest: "请对 `[3, 63)` 秒（刺激段）做 **4–45 Hz** 四阶 Butterworth 带通滤波，不增加其他处理。",
		Manifests:          []*contracts.Manifest{{ManifestID: "sig_123456", Modality: "eeg"}},
	}
	req := &agent.PreprocessRequirements{
		Quote:      "请对 [3, 63) 秒(刺激段)做 4-45 Hz 四阶 Butterworth 带通滤波, 不增加其他处理.",
		ExactSteps: true,
		Steps: []map[string]any{
			{"op": "crop", "start_s": float64(3), "end_s": float64(63)},
			{"op": "bandpass", "low": float64(4), "high": float64(45), "method": "iir", "order": float64(4)},
		},
	}
	call := processingCall("sig_123456", []map[string]any{
		{"op": "crop", "start_s": float64(3), "end_s": float64(63)},
		{"op": "bandpass", "low": float64(4), "high": float64(45), "method": "iir", "order": float64(4)},
	}, req)
	if blocked, reason := beforePreprocess(s, call); blocked {
		t.Fatalf("normalized user quote without backticks/full-width punctuation was rejected: %s", reason)
	}
}
